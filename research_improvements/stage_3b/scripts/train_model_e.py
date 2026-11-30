#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3B Controlled Multi-Step PGD-Based Training (Model E, Seed 42)
=================================================================================
Trains Model E (Partially Unfrozen DenseNet-121 + 5-step PGD Mixed-Loss):
- Unfrozen: 4 DenseBlock 4 Conv2D layers (`conv5_block15_{1,2}_conv`,
  `conv5_block16_{1,2}_conv`) + `linear_head` (328,709 trainable parameters).
- Frozen: All 116 earlier Conv2D layers and all 121 BatchNormalization layers.
- Initialization: Original B2-B Seed 42 head + B0 backbone weights.
- Objective: 0.5 * L_clean + 0.5 * L_adv (true linear logits, BCE-with-logits),
  where x_adv is generated via 5-step L_inf PGD (eps=4/255, alpha=2/255, uniform
  random init in [-eps, +eps], pixel clip [0, 1]).
- Optimization: RMSprop (head_lr=1e-4, backbone_lr=1e-5), batch size 16, 2 epochs
  (400 updates), Seed 42.
- Checkpointing & Predeclared Dev-Only Selection:
  Saves intermediate checkpoints at steps 100, 200, 300, 400 and selects
  `model_E_seed42_selected.weights.h5` strictly by dev-slice rule.
"""

import os
import sys
import time
import json
import shutil
import resource
import argparse
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras
from sklearn.metrics import roc_auc_score

STAGE_3A_CORR_SCRIPTS = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_3a_corrected/scripts"
if STAGE_3A_CORR_SCRIPTS not in sys.path:
    sys.path.insert(0, STAGE_3A_CORR_SCRIPTS)

from model_utils import (
    CKPT_A,
    TRAIN_COHORT_CSV,
    DEV_CALIB_CSV,
    CLASSES,
    LABEL_COLS,
    EPS_VAL,
    PGD_ALPHA,
    load_image_batch,
    build_corrected_model,
    build_gap_and_logit_model,
    validated_bce_with_logits,
    validated_logits_to_probs,
    compute_sha256
)

STAGE_3B_DIR = "research_improvements/stage_3b"
PGD5_ALPHA = 2.0 / 255.0
PGD5_STEPS = 5


def get_peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 2)


def run_dev_diagnostics(
    model: keras.Model,
    diag_model: keras.Model,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    dev_noise: np.ndarray,
    pgd_iter_fn,
    step: int,
    run_pgd: bool = True,
    pgd_samples: int = 64
) -> Dict[str, Any]:
    n = len(x_dev)
    bs = 32
    gaps_list, clean_logits_list = [], []
    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(PGD_ALPHA, dtype=tf.float32)

    for s in range(0, n, bs):
        e = min(s + bs, n)
        xb = tf.constant(x_dev[s:e], dtype=tf.float32)
        gap_b, lg_b = diag_model(xb, training=False)
        gaps_list.append(gap_b.numpy())
        clean_logits_list.append(lg_b.numpy())

    gaps = np.concatenate(gaps_list, axis=0)
    clean_logits = np.concatenate(clean_logits_list, axis=0)
    clean_probs = validated_logits_to_probs(clean_logits, model=model)

    clean_loss = float(tf.reduce_mean(
        validated_bce_with_logits(labels=y_dev, logits=clean_logits, model=model)
    ).numpy())
    clean_auc = float(np.mean([roc_auc_score(y_dev[:, c], clean_probs[:, c]) for c in range(len(CLASSES))]))

    pgd_loss = None
    pgd_auc = None
    if run_pgd:
        n_pgd = min(pgd_samples, n)
        pgd_logits_list = []
        for s in range(0, n_pgd, bs):
            e = min(s + bs, n_pgd)
            xb = tf.constant(x_dev[s:e], dtype=tf.float32)
            yb = tf.constant(y_dev[s:e], dtype=tf.float32)
            nb = tf.constant(dev_noise[s:e], dtype=tf.float32)
            x_pgd = tf.clip_by_value(xb + nb, 0.0, 1.0)
            for _ in range(10):
                x_pgd = pgd_iter_fn(x_pgd, xb, yb, eps_tf, alpha_tf)
            pgd_logits_list.append(model(x_pgd, training=False).numpy())
        pgd_logits = np.concatenate(pgd_logits_list, axis=0)
        pgd_probs = validated_logits_to_probs(pgd_logits, model=model)
        pgd_loss = float(tf.reduce_mean(
            validated_bce_with_logits(labels=y_dev[:n_pgd], logits=pgd_logits, model=model)
        ).numpy())
        pgd_auc = float(np.mean([roc_auc_score(y_dev[:n_pgd, c], pgd_probs[:, c]) for c in range(len(CLASSES))]))

    sat_low = float(np.mean(clean_probs < 0.01))
    sat_high = float(np.mean(clean_probs > 0.99))

    return {
        "model_id": "ModelE_PGD5",
        "global_step": step,
        "dev_clean_loss": clean_loss,
        "dev_pgd10_loss": pgd_loss,
        "dev_clean_roc_auc": clean_auc,
        "dev_pgd10_roc_auc": pgd_auc,
        "dev_pgd_samples": min(pgd_samples, n) if run_pgd else 0,
        "dev_gap_feat_mean": float(np.mean(gaps)),
        "dev_gap_feat_var": float(np.mean(np.var(gaps, axis=0))),
        "dev_logit_mean": float(np.mean(clean_logits)),
        "dev_logit_std": float(np.std(clean_logits)),
        "dev_logit_min": float(np.min(clean_logits)),
        "dev_logit_max": float(np.max(clean_logits)),
        "dev_prob_mean": float(np.mean(clean_probs)),
        "dev_prob_std": float(np.std(clean_probs)),
        "dev_prob_min": float(np.min(clean_probs)),
        "dev_prob_max": float(np.max(clean_probs)),
        "dev_sat_low_frac": sat_low,
        "dev_sat_high_frac": sat_high
    }


def select_checkpoint_by_dev_rule(dev_diags: List[Dict[str, Any]], ckpt_map: Dict[int, str]) -> Dict[str, Any]:
    """
    Predeclared Dev-Only Rule:
    Candidates: steps 100, 200, 300, 400.
    Eligibility: dev_clean_roc_auc >= 0.65 AND dev_logit_std >= 0.20 AND dev_prob_std >= 0.05.
    Primary selector: max dev_pgd10_roc_auc (ties broken by max dev_clean_roc_auc).
    """
    candidates = [d for d in dev_diags if d["global_step"] in ckpt_map and d["dev_pgd10_roc_auc"] is not None]
    eligible = [
        d for d in candidates
        if (d["dev_clean_roc_auc"] >= 0.65) and (d["dev_logit_std"] >= 0.20) and (d["dev_prob_std"] >= 0.05)
    ]
    if eligible:
        chosen = max(eligible, key=lambda d: (d["dev_pgd10_roc_auc"], d["dev_clean_roc_auc"]))
        reason = "Passed dev eligibility gate; selected max dev_pgd10_roc_auc among steps {100,200,300,400}."
    else:
        chosen = candidates[-1]
        reason = "Fallback: no candidate met eligibility gate; selected final step 400 checkpoint."
    return {
        "selected_step": int(chosen["global_step"]),
        "selected_ckpt_source": ckpt_map[int(chosen["global_step"])],
        "eligible_steps": [int(d["global_step"]) for d in eligible],
        "dev_clean_roc_auc": float(chosen["dev_clean_roc_auc"]),
        "dev_pgd10_roc_auc": float(chosen["dev_pgd10_roc_auc"]),
        "selection_reason": reason
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 3B Model E PGD-5 Mixed-Loss Training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--dev-pgd-every", type=int, default=100)
    parser.add_argument("--dev-pgd-samples", type=int, default=64)
    args = parser.parse_args()

    print("=" * 80)
    print(f"FARMUR-CXR: STAGE 3B CONTROLLED TRAINING — Model E (Seed {args.seed})")
    print(f"Objective: 0.5*Clean + 0.5*PGD-5 BCE (eps=4/255, alpha=2/255, 5 steps, rand init)")
    print(f"Epochs: {args.epochs} | Batch size: {args.batch_size} | Head LR: {args.head_lr} | Backbone LR: {args.backbone_lr}")
    print("=" * 80)

    ckpt_dir = os.path.join(STAGE_3B_DIR, "checkpoints")
    manifests_dir = os.path.join(STAGE_3B_DIR, "manifests")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(manifests_dir, exist_ok=True)

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    model, conv_vars, head_vars = build_corrected_model(
        unfreeze_backbone=True,
        init_head_ckpt=CKPT_A,
        model_name=f"ModelE_PGD5_Seed{args.seed}"
    )
    diag_model = build_gap_and_logit_model(model)
    all_trainable_vars = conv_vars + head_vars
    n_conv = len(conv_vars)

    # Frozen & BN snapshots for post-training invariance proof
    c1_init = model.get_layer("conv1/conv").kernel.numpy().copy()
    c14_init = model.get_layer("conv5_block14_2_conv").kernel.numpy().copy()
    bn_final = model.get_layer("bn")
    bn_m_init = bn_final.moving_mean.numpy().copy()
    bn_v_init = bn_final.moving_variance.numpy().copy()
    bn16_1 = model.get_layer("conv5_block16_1_bn")
    bn16_m_init = bn16_1.moving_mean.numpy().copy()
    bn16_v_init = bn16_1.moving_variance.numpy().copy()
    trainable_init = {v.name: v.numpy().copy() for v in all_trainable_vars}

    opt_head = keras.optimizers.legacy.RMSprop(learning_rate=args.head_lr, rho=0.9, epsilon=1e-7)
    opt_backbone = keras.optimizers.legacy.RMSprop(learning_rate=args.backbone_lr, rho=0.9, epsilon=1e-7)

    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_pgd5_tf = tf.constant(PGD5_ALPHA, dtype=tf.float32)

    @tf.function
    def train_step_pgd5(x, y):
        delta0 = tf.random.uniform(tf.shape(x), -eps_tf, eps_tf, dtype=tf.float32)
        x_adv = tf.clip_by_value(x + delta0, 0.0, 1.0)
        init_delta_linf = tf.reduce_max(tf.abs(x_adv - x))

        for _ in range(PGD5_STEPS):
            with tf.GradientTape(watch_accessed_variables=False) as tx:
                tx.watch(x_adv)
                lg_in = model(x_adv, training=False)
                loss_in = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg_in, model=model))
            gx = tx.gradient(loss_in, x_adv)
            x_adv = x_adv + alpha_pgd5_tf * tf.sign(gx)
            x_adv = tf.clip_by_value(x_adv, x - eps_tf, x + eps_tf)
            x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)

        adv_delta_linf = tf.reduce_max(tf.abs(x_adv - x))

        with tf.GradientTape() as tw:
            gap_b, logits_clean = diag_model(x, training=False)
            logits_adv = model(x_adv, training=False)
            loss_clean = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=logits_clean, model=model))
            loss_adv = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=logits_adv, model=model))
            total_loss = 0.5 * loss_clean + 0.5 * loss_adv

        grads = tw.gradient(total_loss, all_trainable_vars)
        grads_conv = grads[:n_conv]
        grads_head = grads[n_conv:]
        opt_backbone.apply_gradients(zip(grads_conv, conv_vars))
        opt_head.apply_gradients(zip(grads_head, head_vars))

        backbone_gn = tf.linalg.global_norm(grads_conv)
        head_gn = tf.linalg.global_norm(grads_head)
        probs = validated_logits_to_probs(logits_clean, model=model, as_numpy=False)
        gap_mean = tf.reduce_mean(gap_b)
        gap_var = tf.reduce_mean(tf.math.reduce_variance(gap_b, axis=0))
        sat_low = tf.reduce_mean(tf.cast(probs < 0.01, tf.float32))
        sat_high = tf.reduce_mean(tf.cast(probs > 0.99, tf.float32))

        return (
            total_loss, loss_clean, loss_adv,
            head_gn, backbone_gn,
            tf.reduce_mean(logits_clean), tf.math.reduce_std(logits_clean), tf.reduce_min(logits_clean), tf.reduce_max(logits_clean),
            tf.reduce_mean(probs), tf.math.reduce_std(probs), tf.reduce_min(probs), tf.reduce_max(probs),
            sat_low, sat_high,
            gap_mean, gap_var,
            init_delta_linf, adv_delta_linf
        )

    @tf.function
    def dev_pgd_iter(x_adv, x_orig, y, eps, alpha):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            lg = model(x_adv, training=False)
            loss = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        g = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha * tf.sign(g)
        x_next = tf.clip_by_value(x_next, x_orig - eps, x_orig + eps)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    df_train = pd.read_csv(TRAIN_COHORT_CSV)
    n_samples = len(df_train)
    n_batches = int(np.ceil(n_samples / args.batch_size))

    df_dev_slice = pd.read_csv(DEV_CALIB_CSV).iloc[:128]
    x_dev = load_image_batch(df_dev_slice["Path"].tolist())
    y_dev = df_dev_slice[LABEL_COLS].values.astype(np.float32)
    for c_idx, c_name in enumerate(CLASSES):
        pos_128 = int(np.sum(y_dev[:, c_idx] == 1))
        neg_128 = int(np.sum(y_dev[:, c_idx] == 0))
        pos_pgd = int(np.sum(y_dev[:args.dev_pgd_samples, c_idx] == 1))
        neg_pgd = int(np.sum(y_dev[:args.dev_pgd_samples, c_idx] == 0))
        assert pos_128 > 0 and neg_128 > 0, f"Clean dev slice lacks pos/neg for {c_name}"
        assert pos_pgd > 0 and neg_pgd > 0, f"PGD dev slice lacks pos/neg for {c_name}"
    print(f"[DevBalance] Verified pos>0 & neg>0 for all 5 pathologies in dev[:128] and dev[:{args.dev_pgd_samples}].")
    dev_noise = np.zeros_like(x_dev, dtype=np.float32)
    for i in range(len(x_dev)):
        dev_noise[i] = np.random.RandomState(42000 + i).uniform(-EPS_VAL, EPS_VAL, size=(224, 224, 3)).astype(np.float32)

    print(f"[Data] Train cohort: {n_samples} images ({n_batches} batches/epoch). Dev diag slice: {len(x_dev)} images.")

    batch_logs: List[Dict[str, Any]] = []
    dev_diags: List[Dict[str, Any]] = []
    ckpt_map: Dict[int, str] = {}

    d0 = run_dev_diagnostics(
        model, diag_model, x_dev, y_dev, dev_noise, dev_pgd_iter,
        step=0, run_pgd=True, pgd_samples=args.dev_pgd_samples
    )
    dev_diags.append(d0)
    print(f"[DevDiag step=  0] clean_auc={d0['dev_clean_roc_auc']:.4f}, pgd10_auc={d0['dev_pgd10_roc_auc']:.4f}, logit_std={d0['dev_logit_std']:.4f}, gap_var={d0['dev_gap_feat_var']:.4f}")

    global_step = 0
    t_start_all = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        print(f"\n>>> Starting Epoch {epoch}/{args.epochs} (Seed {args.seed}, Model E PGD-5)")
        epoch_rng = np.random.RandomState(args.seed + epoch * 1000)
        shuffled_indices = epoch_rng.permutation(n_samples)
        epoch_df = df_train.iloc[shuffled_indices].reset_index(drop=True)
        t_ep0 = time.perf_counter()

        for b in range(n_batches):
            b_start = b * args.batch_size
            b_end = min((b + 1) * args.batch_size, n_samples)
            sub_b = epoch_df.iloc[b_start:b_end]
            xb = tf.constant(load_image_batch(sub_b["Path"].tolist()), dtype=tf.float32)
            yb = tf.constant(sub_b[LABEL_COLS].values.astype(np.float32), dtype=tf.float32)

            ts0 = time.perf_counter()
            outs = train_step_pgd5(xb, yb)
            ts1 = time.perf_counter()

            (
                tot_l, cln_l, adv_l,
                head_gn, bbone_gn,
                l_mean, l_std, l_min, l_max,
                p_mean, p_std, p_min, p_max,
                sat_lo, sat_hi,
                g_mean, g_var,
                init_linf, adv_linf
            ) = [float(v.numpy()) for v in outs]

            assert np.isfinite(tot_l) and np.isfinite(l_mean), f"Non-finite loss/logits at step {global_step + 1}"
            assert np.isfinite(head_gn) and np.isfinite(bbone_gn) and head_gn > 0.0 and bbone_gn > 0.0, (
                f"Technical failure: invalid gradient norm at step {global_step + 1} (head={head_gn}, backbone={bbone_gn})"
            )
            assert adv_linf <= EPS_VAL + 1e-6, f"PGD-5 L_inf budget exceeded: {adv_linf}"
            rss_now = get_peak_rss_mb()
            assert rss_now <= 7400.0, f"Technical failure: memory threshold exceeded ({rss_now} MB > 7400 MB)"

            global_step += 1
            batch_logs.append({
                "global_step": global_step,
                "epoch": epoch,
                "batch": b + 1,
                "batch_samples": len(sub_b),
                "total_loss": tot_l,
                "clean_loss": cln_l,
                "adv_loss": adv_l,
                "head_grad_norm": head_gn,
                "backbone_grad_norm": bbone_gn,
                "logit_mean": l_mean,
                "logit_std": l_std,
                "logit_min": l_min,
                "logit_max": l_max,
                "prob_mean": p_mean,
                "prob_std": p_std,
                "prob_min": p_min,
                "prob_max": p_max,
                "sat_low_frac": sat_lo,
                "sat_high_frac": sat_hi,
                "gap_feat_mean": g_mean,
                "gap_feat_var": g_var,
                "init_delta_linf": init_linf,
                "adv_delta_linf": adv_linf,
                "step_time_sec": round(ts1 - ts0, 4),
                "peak_rss_mb": rss_now
            })

            if (b + 1) % 25 == 0 or (b + 1) == n_batches:
                print(
                    f"  Epoch {epoch} | Step {global_step:3d}/400 | tot={tot_l:.4f} cln={cln_l:.4f} adv={adv_l:.4f} | "
                    f"gH={head_gn:.3f} gB={bbone_gn:.3f} | lg_std={l_std:.3f} gap_var={g_var:.4f} | dt={ts1 - ts0:.2f}s"
                )

            if global_step % 50 == 0:
                run_pgd_now = (global_step % args.dev_pgd_every == 0)
                d_step = run_dev_diagnostics(
                    model, diag_model, x_dev, y_dev, dev_noise, dev_pgd_iter,
                    step=global_step, run_pgd=run_pgd_now, pgd_samples=args.dev_pgd_samples
                )
                assert np.isfinite(d_step["dev_clean_roc_auc"]) and d_step["dev_logit_std"] >= 1e-4, (
                    f"Technical failure: dev numerical collapse at step {global_step} (logit_std={d_step['dev_logit_std']})"
                )
                dev_diags.append(d_step)
                pgd_auc_str = f"{d_step['dev_pgd10_roc_auc']:.4f}" if d_step["dev_pgd10_roc_auc"] is not None else "N/A"
                pgd_loss_str = f"{d_step['dev_pgd10_loss']:.4f}" if d_step["dev_pgd10_loss"] is not None else "N/A"
                print(
                    f"[DevDiag step={global_step:3d}] clean_auc={d_step['dev_clean_roc_auc']:.4f}, pgd10_auc={pgd_auc_str}, "
                    f"clean_loss={d_step['dev_clean_loss']:.4f}, pgd_loss={pgd_loss_str}, "
                    f"logit_std={d_step['dev_logit_std']:.4f}, gap_var={d_step['dev_gap_feat_var']:.4f}, "
                    f"prob=[{d_step['dev_prob_min']:.4f}, {d_step['dev_prob_max']:.4f}]"
                )

            if global_step in [100, 200, 300, 400]:
                step_ckpt = os.path.join(ckpt_dir, f"model_E_seed{args.seed}_step{global_step}.weights.h5")
                model.save_weights(step_ckpt)
                ckpt_map[global_step] = step_ckpt
                print(f"[Checkpoint] Saved step {global_step} weights -> {step_ckpt}")

        print(f"--- Epoch {epoch} Complete in {time.perf_counter() - t_ep0:.1f}s ---")

    total_time = time.perf_counter() - t_start_all
    train_steps_sec = float(sum(r["step_time_sec"] for r in batch_logs))

    # Predeclared Dev-Only Selection
    selection = select_checkpoint_by_dev_rule(dev_diags, ckpt_map)
    selected_ckpt = os.path.join(ckpt_dir, f"model_E_seed{args.seed}_selected.weights.h5")
    shutil.copy2(selection["selected_ckpt_source"], selected_ckpt)
    selected_sha = compute_sha256(selected_ckpt)
    print(f"\n[DevSelection] Selected step {selection['selected_step']} -> {selected_ckpt}")
    print(f"  Reason: {selection['selection_reason']}")

    # Post-training invariance checks
    assert np.array_equal(c1_init, model.get_layer("conv1/conv").kernel.numpy()), "conv1/conv modified!"
    assert np.array_equal(c14_init, model.get_layer("conv5_block14_2_conv").kernel.numpy()), "conv5_block14_2_conv modified!"
    assert np.array_equal(bn_m_init, bn_final.moving_mean.numpy()) and np.array_equal(bn_v_init, bn_final.moving_variance.numpy()), "bn modified!"
    assert np.array_equal(bn16_m_init, bn16_1.moving_mean.numpy()) and np.array_equal(bn16_v_init, bn16_1.moving_variance.numpy()), "bn16 modified!"

    param_deltas = {v.name: float(np.linalg.norm(v.numpy() - trainable_init[v.name])) for v in all_trainable_vars}
    for pname, pdelta in param_deltas.items():
        assert pdelta > 0.0, f"Trainable tensor {pname} failed to update!"
    print("[Verification] Earlier convs & all 121 BN stats strictly invariant (0.0); all 6 trainable tensors updated (> 0).")

    df_logs = pd.DataFrame(batch_logs)
    log_csv = os.path.join(manifests_dir, f"model_E_seed{args.seed}_training_log.csv")
    df_logs.to_csv(log_csv, index=False)

    # Merge 50-step training window stats into DEVELOPMENT_DIAGNOSTICS.csv
    diag_rows = []
    for d in dev_diags:
        st = int(d["global_step"])
        row = dict(d)
        if st == 0:
            row.update({
                "window_clean_loss": None, "window_adv_loss": None, "window_total_loss": None,
                "window_head_grad_norm": None, "window_backbone_grad_norm": None, "window_adv_delta_linf_max": None
            })
        else:
            w = df_logs[(df_logs["global_step"] > st - 50) & (df_logs["global_step"] <= st)]
            row.update({
                "window_clean_loss": float(w["clean_loss"].mean()),
                "window_adv_loss": float(w["adv_loss"].mean()),
                "window_total_loss": float(w["total_loss"].mean()),
                "window_head_grad_norm": float(w["head_grad_norm"].mean()),
                "window_backbone_grad_norm": float(w["backbone_grad_norm"].mean()),
                "window_adv_delta_linf_max": float(w["adv_delta_linf"].max())
            })
        diag_rows.append(row)

    dev_diag_csv = os.path.join(STAGE_3B_DIR, "DEVELOPMENT_DIAGNOSTICS.csv")
    pd.DataFrame(diag_rows).to_csv(dev_diag_csv, index=False)

    # Write TRAINING_RESULTS.csv combining Stage 3A-P0 Models C & D with Model E
    ep1 = df_logs[df_logs["epoch"] == 1]
    ep2 = df_logs[df_logs["epoch"] == 2]
    row_e = {
        "model_id": "ModelE_PGD5",
        "model_name": "Unfrozen DenseNet-121 + PGD-5 Mixed BCE (Stage 3B)",
        "seed": args.seed,
        "objective": "0.5*Clean + 0.5*PGD-5 BCE (eps=4/255, alpha=2/255, 5 steps, rand init)",
        "optimizer": "legacy.RMSprop",
        "head_lr": args.head_lr,
        "backbone_lr": args.backbone_lr,
        "trainable_params": sum(int(np.prod(v.shape)) for v in all_trainable_vars),
        "epochs": args.epochs,
        "total_steps": global_step,
        "training_steps_runtime_sec": round(train_steps_sec, 2),
        "training_steps_runtime_min": round(train_steps_sec / 60.0, 2),
        "total_wall_runtime_sec": round(total_time, 2),
        "total_wall_runtime_min": round(total_time / 60.0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "epoch1_mean_clean_loss": float(ep1["clean_loss"].mean()),
        "epoch1_mean_adv_loss": float(ep1["adv_loss"].mean()),
        "epoch1_mean_total_loss": float(ep1["total_loss"].mean()),
        "epoch2_mean_clean_loss": float(ep2["clean_loss"].mean()),
        "epoch2_mean_adv_loss": float(ep2["adv_loss"].mean()),
        "epoch2_mean_total_loss": float(ep2["total_loss"].mean()),
        "mean_head_grad_norm": float(df_logs["head_grad_norm"].mean()),
        "mean_backbone_grad_norm": float(df_logs["backbone_grad_norm"].mean()),
        "max_adv_delta_linf": float(df_logs["adv_delta_linf"].max()),
        "final_dev_clean_roc_auc": float(dev_diags[-1]["dev_clean_roc_auc"]),
        "final_dev_pgd10_roc_auc": float(dev_diags[-1]["dev_pgd10_roc_auc"]),
        "final_dev_logit_std": float(dev_diags[-1]["dev_logit_std"]),
        "final_dev_gap_feat_var": float(dev_diags[-1]["dev_gap_feat_var"]),
        "selected_step": selection["selected_step"],
        "final_checkpoint_sha256": selected_sha
    }

    cd_csv = "research_improvements/stage_3a_corrected/CORRECTED_TRAINING_RESULTS.csv"
    if os.path.exists(cd_csv):
        df_cd = pd.read_csv(cd_csv)
        df_cd["selected_step"] = 400
        df_train_res = pd.concat([df_cd, pd.DataFrame([row_e])], ignore_index=True)
    else:
        df_train_res = pd.DataFrame([row_e])
    df_train_res.to_csv(os.path.join(STAGE_3B_DIR, "TRAINING_RESULTS.csv"), index=False)

    summary_json = os.path.join(manifests_dir, f"model_E_seed{args.seed}_summary.json")
    with open(summary_json, "w") as f:
        json.dump({
            "training_summary": row_e,
            "selection": selection,
            "param_deltas": param_deltas
        }, f, indent=2)

    print(f"[Saved] {log_csv}")
    print(f"[Saved] {dev_diag_csv}")
    print(f"[Saved] {os.path.join(STAGE_3B_DIR, 'TRAINING_RESULTS.csv')}")
    print(f"[Complete] Training steps: {train_steps_sec/60:.2f} min | Total wall: {total_time/60:.2f} min")


if __name__ == "__main__":
    main()
