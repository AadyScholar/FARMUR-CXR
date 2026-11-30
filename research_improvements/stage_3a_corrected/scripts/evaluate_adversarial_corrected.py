#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A-P0 Matched Adversarial Evaluation Pipeline
===============================================================
Evaluates all four corrected linear-logit arms on Seed 42 across the
500-image, 166-patient adversarial evaluation subset (`b3_core_subset_500.csv`):
- Model A: Frozen DenseNet-121 + BCE (B2-B Baseline)
- Model B: Frozen DenseNet-121 + Fast-AT (Stage 2B/2C)
- Model C: Unfrozen DenseNet-121 + BCE (Stage 3A-P0)
- Model D: Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)

Supports split execution (`--models ModelA ModelB`, `--models ModelC ModelD`,
and `--aggregate`) via intermediate `.npz` caches so every invocation runs
well under 30 minutes on M1 CPU.

Attacks:
- White-Box FGSM: eps = 4/255, 1 step, true linear logits
- White-Box PGD-10: eps = 4/255, alpha = 1/255, 10 steps, deterministic noise seed = 42000 + i
- Conditional Stronger Check: If Model C or Model D achieves PGD-10 ROC-AUC > 0.30 AND
  Clean ROC-AUC > 0.60, runs PGD-20 with 3 random restarts (worst-case per sample).

Outputs:
- ADVERSARIAL_EVALUATION.csv
- PER_CLASS_RESULTS.csv (clean + adversarial per-class rows)
- SUBGROUP_RESULTS.csv
- STATISTICAL_RESULTS.csv (merged Clean Core Test, Expert Val, and Adv Subset paired bootstrap)
- manifests/adversarial_subset_predictions_corrected.csv
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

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
MANIFESTS_DIR = os.path.join(STAGE_3A_CORR_DIR, "manifests")
CKPT_C = os.path.join(STAGE_3A_CORR_DIR, "checkpoints", "model_C_corrected_seed42_final.weights.h5")
CKPT_D = os.path.join(STAGE_3A_CORR_DIR, "checkpoints", "model_D_corrected_seed42_final.weights.h5")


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
        clean_logits.append(lg_c.numpy())
        fgsm_logits.append(lg_f.numpy())
        max_fgsm_linf = max(max_fgsm_linf, float(f_linf.numpy()))
        min_pix = min(min_pix, float(f_min.numpy()))
        max_pix = max(max_pix, float(f_max.numpy()))

        x_pgd = tf.clip_by_value(xb + nb, 0.0, 1.0)
        for _ in range(10):
            x_pgd = pgd_iter(x_pgd, xb, yb)
        lg_p = model(x_pgd, training=False).numpy()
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

    c_loss = float(tf.reduce_mean(validated_bce_with_logits(labels=y_true, logits=c_lg, model=model)).numpy())
    f_loss = float(tf.reduce_mean(validated_bce_with_logits(labels=y_true, logits=f_lg, model=model)).numpy())
    p_loss = float(tf.reduce_mean(validated_bce_with_logits(labels=y_true, logits=p_lg, model=model)).numpy())

    return {
        "clean_logits": c_lg,
        "fgsm_logits": f_lg,
        "pgd_logits": p_lg,
        "clean_loss": c_loss,
        "fgsm_loss": f_loss,
        "pgd_loss": p_loss,
        "max_fgsm_linf": max_fgsm_linf,
        "max_pgd_linf": max_pgd_linf,
        "pixel_min": min_pix,
        "pixel_max": max_pix
    }


def run_pgd20_3restart(model, df_sub: pd.DataFrame, batch_size: int = 16) -> Dict[str, Any]:
    """Stronger verification check: PGD-20 with 3 random restarts (worst-case loss per image)."""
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

    worst_logits = np.zeros((n_samples, len(CLASSES)), dtype=np.float32)
    worst_losses = np.full(n_samples, -1e9, dtype=np.float32)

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
            lg_r = model(x_pgd, training=False).numpy()
            sample_losses = validated_bce_with_logits(labels=yb, logits=lg_r, model=model)
            sample_losses = tf.reduce_mean(sample_losses, axis=1).numpy()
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
        ("ModelD", "ModelC", "D_minus_C (Unfrozen Fast-AT vs Unfrozen BCE)"),
        ("ModelD", "ModelB", "D_minus_B (Unfrozen Fast-AT vs Frozen Fast-AT)"),
        ("ModelC", "ModelA", "C_minus_A (Unfrozen BCE vs Frozen BCE)"),
        ("ModelB", "ModelA", "B_minus_A (Frozen Fast-AT vs Frozen BCE)")
    ]

    rows = []
    for cond in ["CLEAN", "FGSM", "PGD10"]:
        store_auc = {m: [] for m in ["ModelA", "ModelB", "ModelC", "ModelD"]}
        store_pr = {m: [] for m in ["ModelA", "ModelB", "ModelC", "ModelD"]}
        store_f1 = {m: [] for m in ["ModelA", "ModelB", "ModelC", "ModelD"]}

        rng_cond = np.random.RandomState(seed)
        for _ in range(n_resamples):
            pts_b = rng_cond.choice(unique_pts, size=n_pts, replace=True)
            idx = np.concatenate([pt_map[p] for p in pts_b])
            yb = y_true[idx]
            if any(len(np.unique(yb[:, c])) < 2 for c in range(len(CLASSES))):
                continue
            for m in ["ModelA", "ModelB", "ModelC", "ModelD"]:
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
                pv = 2.0 * float(np.mean(d <= 0)) if md >= 0 else 2.0 * float(np.mean(d >= 0))
                pv = min(pv, 1.0)
                rows.append({
                    "cohort": "Adversarial Subset (N=500)",
                    "condition": cond,
                    "comparison": label,
                    "metric": metric_name,
                    "mean_m1": round(float(np.mean(st[m1])), 6),
                    "mean_m0": round(float(np.mean(st[m0])), 6),
                    "mean_difference": round(md, 6),
                    "bootstrap_sd": round(sd, 6),
                    "ci_95_lower": round(cl, 6),
                    "ci_95_upper": round(cu, 6),
                    "bootstrap_p_value": round(pv, 5),
                    "significant_at_005": bool(cl > 0.0 or cu < 0.0),
                    "n_valid_resamples": len(d)
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Stage 3A-P0 Matched Adversarial Evaluation")
    parser.add_argument("--models", nargs="+", default=["ModelA", "ModelB", "ModelC", "ModelD"],
                        choices=["ModelA", "ModelB", "ModelC", "ModelD"])
    parser.add_argument("--run-attacks", action="store_true", help="Run attacks for selected --models and cache .npz")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate all 4 caches into final CSVs and manifests")
    parser.add_argument("--pgd20-samples", type=int, default=200, help="Stratified subset size if conditional PGD-20 3-restart triggers")
    args = parser.parse_args()

    if not args.run_attacks and not args.aggregate:
        args.run_attacks = True
        args.aggregate = True

    os.makedirs(STAGE_3A_CORR_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)

    df_subset = pd.read_csv(SUBSET_500_CSV)
    y_true = df_subset[LABEL_COLS].values.astype(np.float32)
    patients = df_subset["patient_id"].values

    thresh_json = os.path.join(MANIFESTS_DIR, "dev_thresholds_corrected.json")
    with open(thresh_json, "r") as f:
        thresholds_dev = json.load(f)["primary_thresholds"]

    models_cfg_map = {
        "ModelA": ("Frozen DenseNet-121 + BCE (B2-B Baseline)", False, CKPT_A, None),
        "ModelB": ("Frozen DenseNet-121 + Fast-AT (Stage 2B/2C)", False, CKPT_B, None),
        "ModelC": ("Unfrozen DenseNet-121 + BCE (Stage 3A-P0)", True, None, CKPT_C),
        "ModelD": ("Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)", True, None, CKPT_D),
    }

    if args.run_attacks:
        print("=" * 80)
        print(f"RUNNING WHITE-BOX ATTACKS FOR: {args.models}")
        print("=" * 80)
        for m_id in args.models:
            m_name, unfreeze, init_h, full_ckpt = models_cfg_map[m_id]
            print(f"\n--- Evaluating {m_id}: {m_name} ---")
            t0 = time.perf_counter()
            model, _, _ = build_corrected_model(
                unfreeze_backbone=unfreeze,
                init_head_ckpt=init_h,
                full_weights_ckpt=full_ckpt,
                model_name=f"{m_id}_AdvEval",
                stage_label=f"Stage3A-P0_AdvEval:{m_id}",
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

            if m_id in ["ModelC", "ModelD"] and pgd_auc > 0.30 and clean_auc > 0.60:
                print(f"  [StrongerAttackCheck] Triggered PGD-20 (3 restarts) on {args.pgd20_samples} images for {m_id} (clean={clean_auc:.4f}, pgd10={pgd_auc:.4f})")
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
        print("AGGREGATING ALL 4 MODELS INTO FINAL ADVERSARIAL & STATISTICAL TABLES")
        print("=" * 80)

        adv_rows, adv_per_class_rows, subgroup_rows = [], [], []
        probs_by_cond = {"CLEAN": {}, "FGSM": {}, "PGD10": {}}
        manifest_df = df_subset.copy()

        for m_id in ["ModelA", "ModelB", "ModelC", "ModelD"]:
            cache_path = os.path.join(MANIFESTS_DIR, f"adv_cache_{m_id}.npz")
            if not os.path.exists(cache_path):
                raise FileNotFoundError(f"Missing cache file {cache_path}; run --models {m_id} --run-attacks first.")
            c_data = np.load(cache_path)
            m_name = models_cfg_map[m_id][0]
            th_dev = thresholds_dev[m_id]

            l_clean = c_data["clean_logits"]
            l_fgsm = c_data["fgsm_logits"]
            l_pgd = c_data["pgd_logits"]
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
                    "bce_loss": round(loss_val, 6),
                    "delta_loss_vs_clean": round(d_loss, 6),
                    "macro_roc_auc": round(ev_dev["macro_roc_auc"], 6),
                    "macro_pr_auc": round(ev_dev["macro_pr_auc"], 6),
                    "macro_f1_univ05": round(ev_u05["macro_f1"], 6),
                    "macro_sensitivity_univ05": round(ev_u05["macro_sensitivity"], 6),
                    "macro_specificity_univ05": round(ev_u05["macro_specificity"], 6),
                    "macro_f1_devopt": round(ev_dev["macro_f1"], 6),
                    "macro_sensitivity_devopt": round(ev_dev["macro_sensitivity"], 6),
                    "macro_specificity_devopt": round(ev_dev["macro_specificity"], 6),
                    "macro_brier": round(ev_dev["macro_brier"], 6),
                    "macro_ece": round(ev_dev["macro_ece"], 6),
                    "tp_to_fn_flips_devopt": tp_fn,
                    "tn_to_fp_flips_devopt": tn_fp,
                    "logit_std": round(float(np.std(lg_c)), 6),
                    "prob_min": round(float(np.min(pr_c)), 6),
                    "prob_max": round(float(np.max(pr_c)), 6)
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
                        "roc_auc": round(cd["roc_auc"], 6),
                        "pr_auc": round(cd["pr_auc"], 6),
                        "f1_univ05": round(cu["f1"], 6),
                        "sensitivity_univ05": round(cu["sensitivity"], 6),
                        "specificity_univ05": round(cu["specificity"], 6),
                        "f1_devopt": round(cd["f1"], 6),
                        "sensitivity_devopt": round(cd["sensitivity"], 6),
                        "specificity_devopt": round(cd["specificity"], 6),
                        "brier": round(cd["brier"], 6),
                        "ece": round(compute_class_ece(pr_c[:, c_idx], y_true[:, c_idx]), 6),
                        "threshold_devopt": cd["threshold"]
                    })

            if int(c_data["has_pgd20"][0]) == 1:
                n20 = int(c_data["pgd20_n"][0])
                l20 = c_data["pgd20_logits"]
                p20 = validated_logits_to_probs(l20)
                y20 = y_true[:n20]
                loss20 = float(c_data["pgd20_loss"][0])
                ev20_dev = evaluate_predictions(p20, y20, th_dev)
                ev20_u05 = evaluate_predictions(p20, y20, UNIV_05_THRESHOLDS)
                adv_rows.append({
                    "model_id": m_id,
                    "model_name": m_name,
                    "condition": f"PGD20_3RESTART_N{n20}",
                    "bce_loss": round(loss20, 6),
                    "delta_loss_vs_clean": round(loss20 - clean_loss, 6),
                    "macro_roc_auc": round(ev20_dev["macro_roc_auc"], 6),
                    "macro_pr_auc": round(ev20_dev["macro_pr_auc"], 6),
                    "macro_f1_univ05": round(ev20_u05["macro_f1"], 6),
                    "macro_sensitivity_univ05": round(ev20_u05["macro_sensitivity"], 6),
                    "macro_specificity_univ05": round(ev20_u05["macro_specificity"], 6),
                    "macro_f1_devopt": round(ev20_dev["macro_f1"], 6),
                    "macro_sensitivity_devopt": round(ev20_dev["macro_sensitivity"], 6),
                    "macro_specificity_devopt": round(ev20_dev["macro_specificity"], 6),
                    "macro_brier": round(ev20_dev["macro_brier"], 6),
                    "macro_ece": round(ev20_dev["macro_ece"], 6),
                    "tp_to_fn_flips_devopt": -1,
                    "tn_to_fp_flips_devopt": -1,
                    "logit_std": round(float(np.std(l20)), 6),
                    "prob_min": round(float(np.min(p20)), 6),
                    "prob_max": round(float(np.max(p20)), 6)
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
                            "clean_roc_auc": round(float(sc_auc), 6),
                            "fgsm_roc_auc": round(float(sf_auc), 6),
                            "pgd10_roc_auc": round(float(sp_auc), 6)
                        })

            for c_idx, c_name in enumerate(CLASSES):
                manifest_df[f"{m_id}_clean_logit_{c_name}"] = np.round(l_clean[:, c_idx], 6)
                manifest_df[f"{m_id}_clean_prob_{c_name}"] = np.round(p_clean[:, c_idx], 6)
                manifest_df[f"{m_id}_fgsm_logit_{c_name}"] = np.round(l_fgsm[:, c_idx], 6)
                manifest_df[f"{m_id}_fgsm_prob_{c_name}"] = np.round(p_fgsm[:, c_idx], 6)
                manifest_df[f"{m_id}_pgd10_logit_{c_name}"] = np.round(l_pgd[:, c_idx], 6)
                manifest_df[f"{m_id}_pgd10_prob_{c_name}"] = np.round(p_pgd[:, c_idx], 6)

        df_adv = pd.DataFrame(adv_rows)
        df_adv.to_csv(os.path.join(STAGE_3A_CORR_DIR, "ADVERSARIAL_EVALUATION.csv"), index=False)
        pd.DataFrame(subgroup_rows).to_csv(os.path.join(STAGE_3A_CORR_DIR, "SUBGROUP_RESULTS.csv"), index=False)
        manifest_df.to_csv(os.path.join(MANIFESTS_DIR, "adversarial_subset_predictions_corrected.csv"), index=False)

        per_class_path = os.path.join(STAGE_3A_CORR_DIR, "PER_CLASS_RESULTS.csv")
        if os.path.exists(per_class_path):
            df_pc_existing = pd.read_csv(per_class_path)
            df_pc_clean = df_pc_existing[df_pc_existing["cohort"] != "Adversarial Subset (N=500)"]
            df_pc_all = pd.concat([df_pc_clean, pd.DataFrame(adv_per_class_rows)], ignore_index=True)
        else:
            df_pc_all = pd.DataFrame(adv_per_class_rows)
        df_pc_all.to_csv(per_class_path, index=False)

        adv_paired = compute_adv_paired_bootstrap(patients, y_true, probs_by_cond, thresholds_dev, n_resamples=1000, seed=42)
        clean_paired_path = os.path.join(MANIFESTS_DIR, "clean_paired_bootstrap_stats.csv")
        if os.path.exists(clean_paired_path):
            df_stats = pd.concat([pd.read_csv(clean_paired_path), pd.DataFrame(adv_paired)], ignore_index=True)
        else:
            df_stats = pd.DataFrame(adv_paired)
        df_stats.to_csv(os.path.join(STAGE_3A_CORR_DIR, "STATISTICAL_RESULTS.csv"), index=False)

        print(df_adv[["model_id", "condition", "bce_loss", "delta_loss_vs_clean", "macro_roc_auc", "macro_pr_auc", "macro_f1_devopt", "macro_ece"]].to_string(index=False))
        print("\nSaved ADVERSARIAL_EVALUATION.csv, SUBGROUP_RESULTS.csv, STATISTICAL_RESULTS.csv, and updated PER_CLASS_RESULTS.csv.")


if __name__ == "__main__":
    main()
