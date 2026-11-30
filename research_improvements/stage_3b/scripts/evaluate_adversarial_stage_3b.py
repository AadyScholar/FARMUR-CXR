#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3B Full-Precision Five-Model Adversarial Evaluation
=====================================================================
Evaluates all five Seed 42 models at full float precision across the 500-image,
166-patient adversarial evaluation subset (`data/splits/b3_core_subset_500.csv`):
- Model A: Frozen BCE
- Model B: Frozen Fast-AT
- Model C: Unfrozen BCE
- Model D: Unfrozen Fast-AT (1-step)
- Model E: Unfrozen PGD-5 Mixed BCE (Stage 3B Selected)

Supports split execution (`--models ... --run-attacks`, `--aggregate`) via
temporary `.npz` caches (deleted prior to packaging). Strictly computes all
metrics on unrounded float64 predictions and saves full-precision manifests.
Uses Phipson-Smyth +1-corrected bootstrap p-values (never p = 0.000).
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

STAGE_3A_CORR_SCRIPTS = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_3a_corrected/scripts"
if STAGE_3A_CORR_SCRIPTS not in sys.path:
    sys.path.insert(0, STAGE_3A_CORR_SCRIPTS)

from model_utils import (
    CKPT_A,
    CKPT_B,
    SUBSET_500_CSV,
    CLASSES,
    LABEL_COLS,
    UNIV_05_THRESHOLDS,
    EPS_VAL,
    PGD_ALPHA,
    load_image_batch,
    build_corrected_model,
    validated_bce_with_logits,
    validated_logits_to_probs,
    evaluate_predictions
)

STAGE_3A_CORR_DIR = "research_improvements/stage_3a_corrected"
STAGE_3B_DIR = "research_improvements/stage_3b"
MANIFESTS_DIR = os.path.join(STAGE_3B_DIR, "manifests")
CKPT_C = os.path.join(STAGE_3A_CORR_DIR, "checkpoints", "model_C_corrected_seed42_final.weights.h5")
CKPT_D = os.path.join(STAGE_3A_CORR_DIR, "checkpoints", "model_D_corrected_seed42_final.weights.h5")
CKPT_E = os.path.join(STAGE_3B_DIR, "checkpoints", "model_E_seed42_selected.weights.h5")


def full_precision_sigmoid(logits: np.ndarray) -> np.ndarray:
    lg64 = logits.astype(np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(lg64, -60.0, 60.0)))


def compute_class_ece(p_c: np.ndarray, y_c: np.ndarray, n_bins: int = 10) -> float:
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece_c = 0.0
    for b in range(n_bins):
        lo, hi = bin_boundaries[b], bin_boundaries[b + 1]
        in_bin = (p_c >= lo) & (p_c <= hi) if b == n_bins - 1 else (p_c >= lo) & (p_c < hi)
        prop = float(np.mean(in_bin))
        if prop > 0.0:
            ece_c += abs(float(np.mean(y_c[in_bin])) - float(np.mean(p_c[in_bin]))) * prop
    return float(ece_c)


def phipson_smyth_p(d: np.ndarray) -> Tuple[float, int, int, str]:
    n_valid = int(len(d))
    mean_d = float(np.mean(d))
    k = int(np.sum(d <= 0.0)) if mean_d >= 0.0 else int(np.sum(d >= 0.0))
    p_corr = min(1.0, 2.0 * (k + 1.0) / (n_valid + 1.0))
    res_bound = 2.0 / (n_valid + 1.0)
    if k == 0:
        fmt = f"< {res_bound:.4f} (0/{n_valid} crossed 0; Phipson-Smyth p={p_corr:.4f})"
    else:
        fmt = f"{p_corr:.4f} ({k}/{n_valid} crossed 0; Phipson-Smyth)"
    return p_corr, k, n_valid, fmt


def evaluate_model_adversarial(model, df_subset: pd.DataFrame, batch_size: int = 16) -> Dict[str, Any]:
    n_samples = len(df_subset)
    y_true = df_subset[LABEL_COLS].values.astype(np.float32)
    paths = df_subset["Path"].tolist()

    noise_all = np.zeros((n_samples, 224, 224, 3), dtype=np.float32)
    for i in range(n_samples):
        noise_all[i] = np.random.RandomState(42000 + i).uniform(-EPS_VAL, EPS_VAL, size=(224, 224, 3)).astype(np.float32)

    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(PGD_ALPHA, dtype=tf.float32)

    @tf.function
    def fgsm_step(x, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            lg = model(x, training=False)
            loss_c = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        grad = tape.gradient(loss_c, x)
        x_adv = tf.clip_by_value(x + eps_tf * tf.sign(grad), x - eps_tf, x + eps_tf)
        x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)
        lg_adv = model(x_adv, training=False)
        linf = tf.reduce_max(tf.abs(x_adv - x))
        return lg, lg_adv, linf, tf.reduce_min(x_adv), tf.reduce_max(x_adv)

    @tf.function
    def pgd_iter(x_adv, x_orig, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            lg = model(x_adv, training=False)
            loss = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha_tf * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - eps_tf, x_orig + eps_tf)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    clean_logits, fgsm_logits, pgd_logits = [], [], []
    max_fgsm_linf, max_pgd_linf = 0.0, 0.0
    min_pix, max_pix = 1.0, 0.0

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = tf.constant(load_image_batch(paths[start:end]), dtype=tf.float32)
        yb = tf.constant(y_true[start:end], dtype=tf.float32)
        nb = tf.constant(noise_all[start:end], dtype=tf.float32)

        lg_c, lg_f, f_linf, f_min, f_max = fgsm_step(xb, yb)
        clean_logits.append(lg_c.numpy().astype(np.float64))
        fgsm_logits.append(lg_f.numpy().astype(np.float64))
        max_fgsm_linf = max(max_fgsm_linf, float(f_linf.numpy()))
        min_pix = min(min_pix, float(f_min.numpy()))
        max_pix = max(max_pix, float(f_max.numpy()))

        x_pgd = tf.clip_by_value(xb + nb, 0.0, 1.0)
        for _ in range(10):
            x_pgd = pgd_iter(x_pgd, xb, yb)
        lg_p = model(x_pgd, training=False).numpy().astype(np.float64)
        pgd_logits.append(lg_p)

        p_linf = float(tf.reduce_max(tf.abs(x_pgd - xb)).numpy())
        max_pgd_linf = max(max_pgd_linf, p_linf)
        min_pix = min(min_pix, float(tf.reduce_min(x_pgd).numpy()))
        max_pix = max(max_pix, float(tf.reduce_max(x_pgd).numpy()))

    assert max_fgsm_linf <= EPS_VAL + 1e-6, f"FGSM L_inf exceeded: {max_fgsm_linf}"
    assert max_pgd_linf <= EPS_VAL + 1e-6, f"PGD-10 L_inf exceeded: {max_pgd_linf}"
    assert min_pix >= 0.0 and max_pix <= 1.0, f"Pixel range violation: [{min_pix}, {max_pix}]"

    c_lg = np.concatenate(clean_logits, axis=0)
    f_lg = np.concatenate(fgsm_logits, axis=0)
    p_lg = np.concatenate(pgd_logits, axis=0)

    c_loss = float(tf.reduce_mean(validated_bce_with_logits(labels=y_true, logits=c_lg.astype(np.float32), model=model)).numpy())
    f_loss = float(tf.reduce_mean(validated_bce_with_logits(labels=y_true, logits=f_lg.astype(np.float32), model=model)).numpy())
    p_loss = float(tf.reduce_mean(validated_bce_with_logits(labels=y_true, logits=p_lg.astype(np.float32), model=model)).numpy())

    assert p_loss > c_loss, f"Expected PGD-10 gradient ascent (pgd_loss={p_loss} <= clean_loss={c_loss})"

    return {
        "clean_logits": c_lg,
        "fgsm_logits": f_lg,
        "pgd_logits": p_lg,
        "clean_loss": c_loss,
        "fgsm_loss": f_loss,
        "pgd_loss": p_loss,
        "max_fgsm_linf": max_fgsm_linf,
        "max_pgd_linf": max_pgd_linf
    }


def run_pgd20_3restart(model, df_sub: pd.DataFrame, batch_size: int = 16) -> Dict[str, Any]:
    n_samples = len(df_sub)
    y_true = df_sub[LABEL_COLS].values.astype(np.float32)
    paths = df_sub["Path"].tolist()
    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(PGD_ALPHA, dtype=tf.float32)

    @tf.function
    def pgd_iter(x_adv, x_orig, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            lg = model(x_adv, training=False)
            loss = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha_tf * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - eps_tf, x_orig + eps_tf)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    worst_logits = np.zeros((n_samples, len(CLASSES)), dtype=np.float64)
    worst_losses = np.full(n_samples, -1e9, dtype=np.float64)

    for r in range(3):
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            xb = tf.constant(load_image_batch(paths[start:end]), dtype=tf.float32)
            yb = tf.constant(y_true[start:end], dtype=tf.float32)
            noise = np.stack([
                np.random.RandomState(50000 + r * 1000 + i).uniform(-EPS_VAL, EPS_VAL, size=(224, 224, 3)).astype(np.float32)
                for i in range(start, end)
            ], axis=0)
            x_pgd = tf.clip_by_value(xb + tf.constant(noise), 0.0, 1.0)
            for _ in range(20):
                x_pgd = pgd_iter(x_pgd, xb, yb)
            lg_r = model(x_pgd, training=False).numpy().astype(np.float64)
            sample_losses = tf.reduce_mean(
                validated_bce_with_logits(labels=yb, logits=lg_r.astype(np.float32), model=model), axis=1
            ).numpy().astype(np.float64)
            mask = sample_losses > worst_losses[start:end]
            worst_losses[start:end][mask] = sample_losses[mask]
            worst_logits[start:end][mask] = lg_r[mask]

    return {
        "pgd20_logits": worst_logits,
        "pgd20_loss": float(np.mean(worst_losses))
    }


def compute_adv_paired_bootstrap(
    patients: np.ndarray,
    y_true: np.ndarray,
    probs_by_cond: Dict[str, Dict[str, np.ndarray]],
    thresholds: Dict[str, List[float]],
    n_resamples: int = 1000,
    seed: int = 42
) -> List[Dict[str, Any]]:
    unique_pts = np.unique(patients)
    n_pts = len(unique_pts)
    pt_map = {p: np.where(patients == p)[0] for p in unique_pts}

    pairs = [
        ("ModelE", "ModelD", "E_minus_D (PGD-5 vs Fast-AT, both unfrozen)"),
        ("ModelE", "ModelC", "E_minus_C (PGD-5 vs Standard BCE, both unfrozen)"),
        ("ModelE", "ModelB", "E_minus_B (Unfrozen PGD-5 vs Frozen Fast-AT)"),
        ("ModelE", "ModelA", "E_minus_A (Unfrozen PGD-5 vs Frozen BCE)"),
        ("ModelD", "ModelC", "D_minus_C (Unfrozen Fast-AT vs Unfrozen BCE)"),
        ("ModelC", "ModelA", "C_minus_A (Unfrozen BCE vs Frozen BCE)"),
        ("ModelB", "ModelA", "B_minus_A (Frozen Fast-AT vs Frozen BCE)")
    ]

    model_ids = ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"]
    rows = []
    for cond in ["CLEAN", "FGSM", "PGD10"]:
        store_auc = {m: [] for m in model_ids}
        store_pr = {m: [] for m in model_ids}
        store_f1 = {m: [] for m in model_ids}

        rng_cond = np.random.RandomState(seed)
        for _ in range(n_resamples):
            pts_b = rng_cond.choice(unique_pts, size=n_pts, replace=True)
            idx = np.concatenate([pt_map[p] for p in pts_b])
            yb = y_true[idx]
            if any(len(np.unique(yb[:, c])) < 2 for c in range(len(CLASSES))):
                continue
            for m in model_ids:
                pb = probs_by_cond[cond][m][idx]
                th = thresholds[m]
                store_auc[m].append(float(np.mean([roc_auc_score(yb[:, c], pb[:, c]) for c in range(len(CLASSES))])))
                store_pr[m].append(float(np.mean([average_precision_score(yb[:, c], pb[:, c]) for c in range(len(CLASSES))])))
                store_f1[m].append(float(np.mean([
                    f1_score(yb[:, c], (pb[:, c] >= th[c]).astype(int), zero_division=0) for c in range(len(CLASSES))
                ])))

        for m1, m0, label in pairs:
            for metric_name, st in [("Macro ROC-AUC", store_auc), ("Macro PR-AUC", store_pr), ("Macro F1 (Dev-Opt)", store_f1)]:
                d = np.array(st[m1]) - np.array(st[m0])
                md = float(np.mean(d))
                sd = float(np.std(d, ddof=1))
                cl = float(np.percentile(d, 2.5))
                cu = float(np.percentile(d, 97.5))
                p_corr, k_cross, n_val, p_fmt = phipson_smyth_p(d)
                rows.append({
                    "cohort": "Adversarial Subset (N=500)",
                    "condition": cond,
                    "comparison": label,
                    "metric": metric_name,
                    "mean_m1": float(np.mean(st[m1])),
                    "mean_m0": float(np.mean(st[m0])),
                    "mean_difference": md,
                    "bootstrap_sd": sd,
                    "ci_95_lower": cl,
                    "ci_95_upper": cu,
                    "n_crossing_zero": k_cross,
                    "n_valid_resamples": n_val,
                    "phipson_smyth_p_value": p_corr,
                    "bootstrap_p_description": p_fmt,
                    "ci_excludes_zero": bool(cl > 0.0 or cu < 0.0)
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Stage 3B Full-Precision Adversarial Evaluation")
    parser.add_argument("--models", nargs="+", default=["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"],
                        choices=["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"])
    parser.add_argument("--run-attacks", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--pgd20-samples", type=int, default=200)
    args = parser.parse_args()

    if not args.run_attacks and not args.aggregate:
        args.run_attacks = True
        args.aggregate = True

    os.makedirs(STAGE_3B_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)

    df_subset = pd.read_csv(SUBSET_500_CSV)
    y_true = df_subset[LABEL_COLS].values.astype(np.float32)
    patients = df_subset["patient_id"].values

    thresh_json = os.path.join(MANIFESTS_DIR, "dev_thresholds_stage3b.json")
    with open(thresh_json, "r") as f:
        thresholds_dev = json.load(f)["primary_thresholds"]

    models_cfg_map = {
        "ModelA": ("Frozen DenseNet-121 + BCE (B2-B Baseline)", False, CKPT_A, None),
        "ModelB": ("Frozen DenseNet-121 + Fast-AT (Stage 2B/2C)", False, CKPT_B, None),
        "ModelC": ("Unfrozen DenseNet-121 + BCE (Stage 3A-P0)", True, None, CKPT_C),
        "ModelD": ("Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)", True, None, CKPT_D),
        "ModelE": ("Unfrozen DenseNet-121 + PGD-5 Mixed BCE (Stage 3B)", True, None, CKPT_E),
    }

    if args.run_attacks:
        print("=" * 80)
        print(f"RUNNING FULL-PRECISION WHITE-BOX ATTACKS FOR: {args.models}")
        print("=" * 80)
        for m_id in args.models:
            m_name, unfreeze, init_h, full_ckpt = models_cfg_map[m_id]
            print(f"\n--- Evaluating {m_id}: {m_name} ---")
            t0 = time.perf_counter()
            model, _, _ = build_corrected_model(
                unfreeze_backbone=unfreeze,
                init_head_ckpt=init_h,
                full_weights_ckpt=full_ckpt,
                model_name=f"{m_id}_Stage3B_Adv",
                stage_label=f"Stage3B_Adv:{m_id}",
                reference_model_id=m_id if m_id in ("ModelA", "ModelB") else None,
            )
            res = evaluate_model_adversarial(model, df_subset, batch_size=16)
            clean_probs = validated_logits_to_probs(res["clean_logits"], model=model)
            pgd_probs = validated_logits_to_probs(res["pgd_logits"], model=model)
            clean_auc = float(np.mean([roc_auc_score(y_true[:, c], clean_probs[:, c]) for c in range(5)]))
            pgd_auc = float(np.mean([roc_auc_score(y_true[:, c], pgd_probs[:, c]) for c in range(5)]))

            cache_payload = {
                "clean_logits": res["clean_logits"],
                "fgsm_logits": res["fgsm_logits"],
                "pgd_logits": res["pgd_logits"],
                "clean_loss": np.array([res["clean_loss"]], dtype=np.float64),
                "fgsm_loss": np.array([res["fgsm_loss"]], dtype=np.float64),
                "pgd_loss": np.array([res["pgd_loss"]], dtype=np.float64),
                "max_fgsm_linf": np.array([res["max_fgsm_linf"]], dtype=np.float64),
                "max_pgd_linf": np.array([res["max_pgd_linf"]], dtype=np.float64),
                "has_pgd20": np.array([0], dtype=np.int32),
            }

            # Conditional Stronger Attack Gate for Model E
            if m_id == "ModelE" and (pgd_auc > 0.10 or (pgd_auc > 0.08 and clean_auc > 0.60)) and clean_auc > 0.60:
                print(
                    f"  [StrongerAttackCheck] Triggered PGD-20 (3 restarts, N={args.pgd20_samples}) for ModelE "
                    f"(clean_auc={clean_auc:.4f}, pgd10_auc={pgd_auc:.4f})"
                )
                sub_p20 = df_subset.iloc[:args.pgd20_samples].copy()
                r20 = run_pgd20_3restart(model, sub_p20, batch_size=16)
                cache_payload["has_pgd20"] = np.array([1], dtype=np.int32)
                cache_payload["pgd20_logits"] = r20["pgd20_logits"]
                cache_payload["pgd20_loss"] = np.array([r20["pgd20_loss"]], dtype=np.float64)
                cache_payload["pgd20_n"] = np.array([args.pgd20_samples], dtype=np.int32)

            cache_path = os.path.join(MANIFESTS_DIR, f"adv_cache_{m_id}.npz")
            np.savez_compressed(cache_path, **cache_payload)
            print(
                f"  Saved {cache_path} in {time.perf_counter() - t0:.1f}s | "
                f"Clean={res['clean_loss']:.4f} (AUC={clean_auc:.4f}), FGSM={res['fgsm_loss']:.4f}, PGD10={res['pgd_loss']:.4f} (AUC={pgd_auc:.4f})"
            )

    if args.aggregate:
        print("\n" + "=" * 80)
        print("AGGREGATING ALL 5 MODELS AT FULL FLOAT PRECISION")
        print("=" * 80)

        adv_rows, adv_per_class_rows, subgroup_rows = [], [], []
        probs_by_cond = {"CLEAN": {}, "FGSM": {}, "PGD10": {}}
        new_cols = {}
        model_ids = ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"]

        for m_id in model_ids:
            cache_path = os.path.join(MANIFESTS_DIR, f"adv_cache_{m_id}.npz")
            if not os.path.exists(cache_path):
                raise FileNotFoundError(f"Missing cache {cache_path}")
            c_data = np.load(cache_path)
            m_name = models_cfg_map[m_id][0]
            th_dev = thresholds_dev[m_id]

            l_clean = c_data["clean_logits"].astype(np.float64)
            l_fgsm = c_data["fgsm_logits"].astype(np.float64)
            l_pgd = c_data["pgd_logits"].astype(np.float64)
            p_clean = validated_logits_to_probs(l_clean)
            p_fgsm = validated_logits_to_probs(l_fgsm)
            p_pgd = validated_logits_to_probs(l_pgd)
            clean_loss = float(c_data["clean_loss"][0])
            fgsm_loss = float(c_data["fgsm_loss"][0])
            pgd_loss = float(c_data["pgd_loss"][0])

            probs_by_cond["CLEAN"][m_id] = p_clean
            probs_by_cond["FGSM"][m_id] = p_fgsm
            probs_by_cond["PGD10"][m_id] = p_pgd

            pred_c = (p_clean >= th_dev).astype(int)
            pred_f = (p_fgsm >= th_dev).astype(int)
            pred_p = (p_pgd >= th_dev).astype(int)
            fgsm_tp_fn = int(np.sum((pred_c == 1) & (pred_f == 0) & (y_true == 1)))
            fgsm_tn_fp = int(np.sum((pred_c == 0) & (pred_f == 1) & (y_true == 0)))
            pgd_tp_fn = int(np.sum((pred_c == 1) & (pred_p == 0) & (y_true == 1)))
            pgd_tn_fp = int(np.sum((pred_c == 0) & (pred_p == 1) & (y_true == 0)))

            cond_map = [
                ("CLEAN", l_clean, p_clean, clean_loss, 0.0, 0, 0),
                ("FGSM", l_fgsm, p_fgsm, fgsm_loss, fgsm_loss - clean_loss, fgsm_tp_fn, fgsm_tn_fp),
                ("PGD10", l_pgd, p_pgd, pgd_loss, pgd_loss - clean_loss, pgd_tp_fn, pgd_tn_fp),
            ]
            for cond, lg_c, pr_c, loss_val, d_loss, tp_fn, tn_fp in cond_map:
                ev_dev = evaluate_predictions(pr_c, y_true, th_dev)
                ev_u05 = evaluate_predictions(pr_c, y_true, UNIV_05_THRESHOLDS)
                adv_rows.append({
                    "model_id": m_id,
                    "model_name": m_name,
                    "condition": cond,
                    "bce_loss": loss_val,
                    "delta_loss_vs_clean": d_loss,
                    "macro_roc_auc": ev_dev["macro_roc_auc"],
                    "macro_pr_auc": ev_dev["macro_pr_auc"],
                    "macro_f1_univ05": ev_u05["macro_f1"],
                    "macro_sensitivity_univ05": ev_u05["macro_sensitivity"],
                    "macro_specificity_univ05": ev_u05["macro_specificity"],
                    "macro_f1_devopt": ev_dev["macro_f1"],
                    "macro_sensitivity_devopt": ev_dev["macro_sensitivity"],
                    "macro_specificity_devopt": ev_dev["macro_specificity"],
                    "macro_brier": ev_dev["macro_brier"],
                    "macro_ece": ev_dev["macro_ece"],
                    "tp_to_fn_flips_devopt": tp_fn,
                    "tn_to_fp_flips_devopt": tn_fp,
                    "logit_std": float(np.std(lg_c)),
                    "prob_min": float(np.min(pr_c)),
                    "prob_max": float(np.max(pr_c))
                })

                for c_idx, c_name in enumerate(CLASSES):
                    cd = ev_dev["per_class"][c_name]
                    cu = ev_u05["per_class"][c_name]
                    adv_per_class_rows.append({
                        "model_id": m_id,
                        "model_name": m_name,
                        "cohort": "Adversarial Subset (N=500)",
                        "condition": cond,
                        "pathology": c_name,
                        "roc_auc": cd["roc_auc"],
                        "pr_auc": cd["pr_auc"],
                        "f1_univ05": cu["f1"],
                        "sensitivity_univ05": cu["sensitivity"],
                        "specificity_univ05": cu["specificity"],
                        "f1_devopt": cd["f1"],
                        "sensitivity_devopt": cd["sensitivity"],
                        "specificity_devopt": cd["specificity"],
                        "brier": cd["brier"],
                        "ece": compute_class_ece(pr_c[:, c_idx], y_true[:, c_idx]),
                        "threshold_devopt": cd["threshold"]
                    })

            if int(c_data["has_pgd20"][0]) == 1:
                n20 = int(c_data["pgd20_n"][0])
                l20 = c_data["pgd20_logits"].astype(np.float64)
                p20 = validated_logits_to_probs(l20)
                y20 = y_true[:n20]
                loss20 = float(c_data["pgd20_loss"][0])
                ev20_dev = evaluate_predictions(p20, y20, th_dev)
                ev20_u05 = evaluate_predictions(p20, y20, UNIV_05_THRESHOLDS)
                adv_rows.append({
                    "model_id": m_id,
                    "model_name": m_name,
                    "condition": f"PGD20_3RESTART_N{n20}",
                    "bce_loss": loss20,
                    "delta_loss_vs_clean": loss20 - clean_loss,
                    "macro_roc_auc": ev20_dev["macro_roc_auc"],
                    "macro_pr_auc": ev20_dev["macro_pr_auc"],
                    "macro_f1_univ05": ev20_u05["macro_f1"],
                    "macro_sensitivity_univ05": ev20_u05["macro_sensitivity"],
                    "macro_specificity_univ05": ev20_u05["macro_specificity"],
                    "macro_f1_devopt": ev20_dev["macro_f1"],
                    "macro_sensitivity_devopt": ev20_dev["macro_sensitivity"],
                    "macro_specificity_devopt": ev20_dev["macro_specificity"],
                    "macro_brier": ev20_dev["macro_brier"],
                    "macro_ece": ev20_dev["macro_ece"],
                    "tp_to_fn_flips_devopt": -1,
                    "tn_to_fp_flips_devopt": -1,
                    "logit_std": float(np.std(l20)),
                    "prob_min": float(np.min(p20)),
                    "prob_max": float(np.max(p20))
                })

            for stype, col, vals in [
                ("Sex", "Sex", ["Male", "Female"]),
                ("Age", "age_bin", ["<40", "41-60", "61-75", ">75"])
            ]:
                for sval in vals:
                    mask = (df_subset[col] == sval).values
                    if np.sum(mask) >= 10:
                        sy = y_true[mask]
                        sc_auc = np.mean([roc_auc_score(sy[:, c], p_clean[mask, c]) for c in range(5) if len(np.unique(sy[:, c])) > 1])
                        sf_auc = np.mean([roc_auc_score(sy[:, c], p_fgsm[mask, c]) for c in range(5) if len(np.unique(sy[:, c])) > 1])
                        sp_auc = np.mean([roc_auc_score(sy[:, c], p_pgd[mask, c]) for c in range(5) if len(np.unique(sy[:, c])) > 1])
                        subgroup_rows.append({
                            "model_id": m_id,
                            "subgroup_type": stype,
                            "subgroup_value": sval,
                            "n_samples": int(np.sum(mask)),
                            "clean_roc_auc": float(sc_auc),
                            "fgsm_roc_auc": float(sf_auc),
                            "pgd10_roc_auc": float(sp_auc)
                        })

            for c_idx, c_name in enumerate(CLASSES):
                new_cols[f"{m_id}_clean_logit_{c_name}"] = l_clean[:, c_idx]
                new_cols[f"{m_id}_clean_prob_{c_name}"] = p_clean[:, c_idx]
                new_cols[f"{m_id}_fgsm_logit_{c_name}"] = l_fgsm[:, c_idx]
                new_cols[f"{m_id}_fgsm_prob_{c_name}"] = p_fgsm[:, c_idx]
                new_cols[f"{m_id}_pgd10_logit_{c_name}"] = l_pgd[:, c_idx]
                new_cols[f"{m_id}_pgd10_prob_{c_name}"] = p_pgd[:, c_idx]

        df_adv = pd.DataFrame(adv_rows)
        df_adv.to_csv(os.path.join(STAGE_3B_DIR, "ADVERSARIAL_EVALUATION.csv"), index=False)
        pd.DataFrame(subgroup_rows).to_csv(os.path.join(STAGE_3B_DIR, "SUBGROUP_RESULTS.csv"), index=False)

        manifest_df = pd.concat([df_subset.reset_index(drop=True), pd.DataFrame(new_cols)], axis=1)
        manifest_df.to_csv(os.path.join(MANIFESTS_DIR, "adversarial_subset_predictions_stage3b.csv"), index=False)

        per_class_path = os.path.join(STAGE_3B_DIR, "PER_CLASS_RESULTS.csv")
        if os.path.exists(per_class_path):
            df_pc_existing = pd.read_csv(per_class_path)
            df_pc_clean = df_pc_existing[df_pc_existing["cohort"] != "Adversarial Subset (N=500)"]
            df_pc_all = pd.concat([df_pc_clean, pd.DataFrame(adv_per_class_rows)], ignore_index=True)
        else:
            df_pc_all = pd.DataFrame(adv_per_class_rows)
        df_pc_all.to_csv(per_class_path, index=False)

        adv_paired = compute_adv_paired_bootstrap(patients, y_true, probs_by_cond, thresholds_dev, n_resamples=1000, seed=42)
        clean_paired_path = os.path.join(MANIFESTS_DIR, "clean_paired_bootstrap_stats_stage3b.csv")
        if os.path.exists(clean_paired_path):
            df_stats = pd.concat([pd.read_csv(clean_paired_path), pd.DataFrame(adv_paired)], ignore_index=True)
        else:
            df_stats = pd.DataFrame(adv_paired)
        df_stats.to_csv(os.path.join(STAGE_3B_DIR, "PAIRED_STATISTICAL_RESULTS.csv"), index=False)

        print(df_adv[["model_id", "condition", "bce_loss", "delta_loss_vs_clean", "macro_roc_auc", "macro_pr_auc", "macro_f1_devopt", "macro_ece"]].to_string(index=False))
        print("\nSaved ADVERSARIAL_EVALUATION.csv, SUBGROUP_RESULTS.csv, PAIRED_STATISTICAL_RESULTS.csv, and full-precision manifest.")


if __name__ == "__main__":
    main()
