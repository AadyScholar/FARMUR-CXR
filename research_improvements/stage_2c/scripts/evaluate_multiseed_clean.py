#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2C Five-Seed Clean Evaluation Suite
=====================================================
Academic B.Tech Project: Fairness-Aware and Robust Multi-label CXR Classification

Objective:
----------
Evaluates all five Baseline BCE models (Seeds 42-46) and all five Corrected
Fast-AT models (Seeds 42-46) on the full 2,002-image core evaluation cohort.

Computes:
- Macro & per-class ROC-AUC, Average Precision (PR-AUC)
- F1 at Universal 0.50, Common B5 thresholds, and Seed-Specific Dev-Optimized thresholds
- Sensitivity, Specificity, ECE (10 bins), Brier score
- 5-seed Mean, Sample SD (ddof=1), Paired Differences
- Paired Student's t-test and exact Wilcoxon signed-rank test

Outputs:
- FIVE_SEED_CLEAN_RESULTS.csv
- FIVE_SEED_STATISTICS.csv
- PER_CLASS_RESULTS.csv
"""

import os
import sys
import json
import time
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit as sigmoid
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    brier_score_loss
)

FEATURES_H5 = "data/features/b2_densenet121_features.h5"
B3_COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
OUTPUT_DIR = "research_improvements/stage_2c"

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
SEEDS = [42, 43, 44, 45, 46]
COMMON_B5_THRESHOLDS = [0.24, 0.12, 0.075, 0.21, 0.345]
UNIV_05_THRESHOLDS = [0.5, 0.5, 0.5, 0.5, 0.5]

def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    ece_per_class = []
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    for c in range(targets.shape[1]):
        p_c = probs[:, c]
        y_c = targets[:, c]
        ece_c = 0.0
        n_samples = len(p_c)
        for b in range(n_bins):
            bin_lower = bin_boundaries[b]
            bin_upper = bin_boundaries[b + 1]
            if b == n_bins - 1:
                in_bin = (p_c >= bin_lower) & (p_c <= bin_upper)
            else:
                in_bin = (p_c >= bin_lower) & (p_c < bin_upper)
            prop = np.mean(in_bin)
            if prop > 0:
                acc = np.mean(y_c[in_bin])
                conf = np.mean(p_c[in_bin])
                ece_c += abs(acc - conf) * prop
        ece_per_class.append(ece_c)
    return float(np.mean(ece_per_class))

def tune_dev_thresholds(dev_probs: np.ndarray, dev_labels: np.ndarray) -> list:
    grid = np.linspace(0.01, 0.99, 197)
    opt_thresh = []
    for c in range(5):
        yc = dev_labels[:, c]
        pc = dev_probs[:, c]
        best_f1, best_t = -1.0, 0.50
        for t in grid:
            f1 = f1_score(yc, (pc >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        opt_thresh.append(round(float(best_t), 4))
    return opt_thresh

def evaluate_metrics(probs: np.ndarray, labels: np.ndarray, thresholds: list) -> dict:
    per_auc, per_ap, per_f1, per_sens, per_spec, per_brier = [], [], [], [], [], []
    for c in range(5):
        yc = labels[:, c]
        pc = probs[:, c]
        th = thresholds[c]
        pred = (pc >= th).astype(int)

        tn, fp, fn, tp = confusion_matrix(yc, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = f1_score(yc, pred, zero_division=0)
        brier = brier_score_loss(yc, pc)
        auc = roc_auc_score(yc, pc) if len(np.unique(yc)) > 1 else np.nan
        ap = average_precision_score(yc, pc) if len(np.unique(yc)) > 1 else np.nan

        per_auc.append(float(auc))
        per_ap.append(float(ap))
        per_f1.append(float(f1))
        per_sens.append(float(sens))
        per_spec.append(float(spec))
        per_brier.append(float(brier))

    ece = compute_ece(probs, labels)
    return {
        "macro_roc_auc": float(np.mean(per_auc)),
        "macro_pr_auc": float(np.mean(per_ap)),
        "macro_f1": float(np.mean(per_f1)),
        "macro_sensitivity": float(np.mean(per_sens)),
        "macro_specificity": float(np.mean(per_spec)),
        "macro_brier": float(np.mean(per_brier)),
        "macro_ece": float(ece),
        "per_auc": per_auc,
        "per_ap": per_ap,
        "per_f1": per_f1,
        "per_sens": per_sens,
        "per_spec": per_spec,
        "per_brier": per_brier
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 78)
    print("FARMUR-CXR: STAGE 2C FIVE-SEED CLEAN EVALUATION")
    print("=" * 78)

    # 1. Load Partitioned Features
    b3_df = pd.read_csv(B3_COHORT_CSV)
    b3_paths = set(b3_df["Path"].tolist())

    with h5py.File(FEATURES_H5, "r") as f:
        split = f["split"][:]
        val_idx = np.where(split == b"val")[0]
        val_feats = f["features"][val_idx]
        val_labels = f["labels"][val_idx].astype(np.float32)
        val_paths = [p.decode("utf-8") if isinstance(p, bytes) else p for p in f["image_paths"][val_idx]]
        val_patients = [p.decode("utf-8") if isinstance(p, bytes) else p for p in f["patient_ids"][val_idx]]

    is_eval = np.array([p in b3_paths for p in val_paths])
    is_dev = ~is_eval

    dev_feats = val_feats[is_dev]
    dev_labels = val_labels[is_dev]
    eval_feats = val_feats[is_eval]
    eval_labels = val_labels[is_eval]

    print(f"[Data] Dev Set: {len(dev_feats)} samples | Core Eval Set: {len(eval_feats)} samples")

    clean_records = []
    per_class_records = []

    for seed in SEEDS:
        print(f"\n--- Evaluating Seed {seed} ---")
        base_ckpt = f"checkpoints/b2/b2_b_seed{seed}_step23880.weights.h5"
        fastat_ckpt = f"checkpoints/b4_corrected/b4_corrected_seed{seed}_final.weights.h5"

        assert os.path.exists(base_ckpt), f"Baseline ckpt not found: {base_ckpt}"
        assert os.path.exists(fastat_ckpt), f"Fast-AT ckpt not found: {fastat_ckpt}"

        # Load weights
        with h5py.File(base_ckpt, "r") as f:
            W_A = f["layers/dense/vars/0"][:]
            b_A = f["layers/dense/vars/1"][:]

        with h5py.File(fastat_ckpt, "r") as f:
            W_B = f["layers/dense/vars/0"][:]
            b_B = f["layers/dense/vars/1"][:]

        # Probabilities
        dev_p_A = sigmoid(dev_feats @ W_A + b_A)
        dev_p_B = sigmoid(dev_feats @ W_B + b_B)
        eval_p_A = sigmoid(eval_feats @ W_A + b_A)
        eval_p_B = sigmoid(eval_feats @ W_B + b_B)

        # Development threshold tuning (patient-disjoint)
        opt_thresh_A = tune_dev_thresholds(dev_p_A, dev_labels)
        opt_thresh_B = tune_dev_thresholds(dev_p_B, dev_labels)
        print(f"  Seed {seed} Model A Dev Thresholds: {opt_thresh_A}")
        print(f"  Seed {seed} Model B Dev Thresholds: {opt_thresh_B}")

        # Evaluate Model A
        res_A_univ = evaluate_metrics(eval_p_A, eval_labels, UNIV_05_THRESHOLDS)
        res_A_b5 = evaluate_metrics(eval_p_A, eval_labels, COMMON_B5_THRESHOLDS)
        res_A_opt = evaluate_metrics(eval_p_A, eval_labels, opt_thresh_A)

        # Evaluate Model B
        res_B_univ = evaluate_metrics(eval_p_B, eval_labels, UNIV_05_THRESHOLDS)
        res_B_b5 = evaluate_metrics(eval_p_B, eval_labels, COMMON_B5_THRESHOLDS)
        res_B_opt = evaluate_metrics(eval_p_B, eval_labels, opt_thresh_B)

        for model_id, model_name, res_u, res_b, res_o, thresh_o in [
            ("ModelA", "B2-B Baseline", res_A_univ, res_A_b5, res_A_opt, opt_thresh_A),
            ("ModelB", "Corrected Fast-AT", res_B_univ, res_B_b5, res_B_opt, opt_thresh_B)
        ]:
            clean_records.append({
                "seed": seed,
                "model_id": model_id,
                "model_name": model_name,
                "macro_roc_auc": round(res_u["macro_roc_auc"], 4),
                "macro_pr_auc": round(res_u["macro_pr_auc"], 4),
                "macro_f1_univ05": round(res_u["macro_f1"], 4),
                "macro_f1_b5": round(res_b["macro_f1"], 4),
                "macro_f1_devopt": round(res_o["macro_f1"], 4),
                "macro_sensitivity_devopt": round(res_o["macro_sensitivity"], 4),
                "macro_specificity_devopt": round(res_o["macro_specificity"], 4),
                "macro_ece": round(res_u["macro_ece"], 4),
                "macro_brier": round(res_u["macro_brier"], 4),
                "devopt_thresholds": str(thresh_o)
            })

            for c_idx, c_name in enumerate(TARGET_CLASSES):
                per_class_records.append({
                    "seed": seed,
                    "model_id": model_id,
                    "model_name": model_name,
                    "class_name": c_name,
                    "roc_auc": round(res_o["per_auc"][c_idx], 4),
                    "pr_auc": round(res_o["per_ap"][c_idx], 4),
                    "f1_devopt": round(res_o["per_f1"][c_idx], 4),
                    "devopt_threshold": thresh_o[c_idx],
                    "sensitivity_devopt": round(res_o["per_sens"][c_idx], 4),
                    "specificity_devopt": round(res_o["per_spec"][c_idx], 4),
                    "brier_score": round(res_o["per_brier"][c_idx], 4)
                })

    df_clean = pd.DataFrame(clean_records)
    clean_csv = os.path.join(OUTPUT_DIR, "FIVE_SEED_CLEAN_RESULTS.csv")
    df_clean.to_csv(clean_csv, index=False)
    print(f"\n[Saved] Clean 5-seed results to: {clean_csv}")

    df_per_class = pd.DataFrame(per_class_records)
    per_class_csv = os.path.join(OUTPUT_DIR, "PER_CLASS_RESULTS.csv")
    df_per_class.to_csv(per_class_csv, index=False)
    print(f"[Saved] Per-class results to: {per_class_csv}")

    # Compute Statistical Comparisons
    print("\n" + "=" * 78)
    print("FIVE-SEED STATISTICAL SUMMARY & PAIRED HYPOTHESIS TESTS")
    print("=" * 78)

    stat_rows = []
    metrics_to_compare = [
        ("Macro ROC-AUC", "macro_roc_auc"),
        ("Macro PR-AUC", "macro_pr_auc"),
        ("Macro F1 (Universal 0.50)", "macro_f1_univ05"),
        ("Macro F1 (Common B5 Thresholds)", "macro_f1_b5"),
        ("Macro F1 (Model-Specific Dev-Opt)", "macro_f1_devopt"),
        ("Macro Sensitivity (Dev-Opt)", "macro_sensitivity_devopt"),
        ("Macro Specificity (Dev-Opt)", "macro_specificity_devopt"),
        ("Macro ECE", "macro_ece"),
        ("Macro Brier Score", "macro_brier")
    ]

    for label, col in metrics_to_compare:
        vals_A = df_clean[df_clean["model_id"] == "ModelA"].sort_values("seed")[col].values
        vals_B = df_clean[df_clean["model_id"] == "ModelB"].sort_values("seed")[col].values

        mean_A = float(np.mean(vals_A))
        std_A = float(np.std(vals_A, ddof=1))
        mean_B = float(np.mean(vals_B))
        std_B = float(np.std(vals_B, ddof=1))

        diffs = vals_B - vals_A
        mean_diff = float(np.mean(diffs))
        std_diff = float(np.std(diffs, ddof=1))

        t_stat, p_val_t = stats.ttest_rel(vals_B, vals_A)
        # Wilcoxon test
        try:
            w_stat, p_val_w = stats.wilcoxon(vals_B, vals_A)
        except Exception:
            w_stat, p_val_w = np.nan, np.nan

        stat_rows.append({
            "metric": label,
            "baseline_mean": round(mean_A, 4),
            "baseline_sd": round(std_A, 4),
            "fastat_mean": round(mean_B, 4),
            "fastat_sd": round(std_B, 4),
            "mean_difference": round(mean_diff, 4),
            "sd_difference": round(std_diff, 4),
            "paired_t_stat": round(float(t_stat), 4),
            "paired_t_pvalue": round(float(p_val_t), 5),
            "wilcoxon_stat": round(float(w_stat), 4) if not np.isnan(w_stat) else "N/A",
            "wilcoxon_pvalue": round(float(p_val_w), 4) if not np.isnan(p_val_w) else "N/A",
            "statistically_significant_005": bool(p_val_t < 0.05)
        })

    df_stats = pd.DataFrame(stat_rows)
    stats_csv = os.path.join(OUTPUT_DIR, "FIVE_SEED_STATISTICS.csv")
    df_stats.to_csv(stats_csv, index=False)
    print(df_stats[["metric", "baseline_mean", "fastat_mean", "mean_difference", "paired_t_pvalue", "wilcoxon_pvalue", "statistically_significant_005"]].to_string())
    print(f"\n[Saved] Five-seed statistics to: {stats_csv}")

if __name__ == "__main__":
    main()
