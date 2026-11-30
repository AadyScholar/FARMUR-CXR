#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2C Model-Specific Threshold Optimization & Calibration
========================================================================
Academic B.Tech Project: Fairness-Aware and Robust Multi-label CXR Classification

Objective:
----------
Performs patient-disjoint threshold optimization and calibration for:
  Model A: B2-B Baseline (Seed 42)
  Model B: Corrected B4 Fast-AT (Seed 42)
using the 26,870-image development cohort (data/features/b2_densenet121_features.h5).
Strictly verifies 0 patient overlap with the 2,002-image core evaluation cohort.

Evaluates:
1. Universal threshold 0.50
2. Common B5 thresholds ([0.24, 0.12, 0.075, 0.21, 0.345])
3. Model-specific development-optimized thresholds (F1-optimal and Sensitivity >= 0.80)
4. Calibration metrics (ECE, Brier score)
"""

import os
import sys
import json
import time
import h5py
import numpy as np
import pandas as pd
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
B2_CKPT = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
B4_CKPT = "checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5"
OUTPUT_DIR = "research_improvements/stage_2c"

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]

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

def find_thresholds(y_true: np.ndarray, probs: np.ndarray):
    grid = np.linspace(0.01, 0.99, 197)
    n_classes = y_true.shape[1]

    f1_thresh = []
    sens80_thresh = []
    youden_thresh = []

    sweep_records = []

    for c, cname in enumerate(TARGET_CLASSES):
        yc = y_true[:, c]
        pc = probs[:, c]

        best_f1, best_t_f1 = -1.0, 0.50
        best_youden, best_t_youden = -2.0, 0.50
        best_spec_at_sens80, best_t_sens80 = -1.0, 0.50

        for t in grid:
            pred = (pc >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(yc, pred, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            f1 = f1_score(yc, pred, zero_division=0)
            youden = sens + spec - 1.0

            sweep_records.append({
                "class_name": cname,
                "threshold": round(float(t), 4),
                "f1": round(float(f1), 4),
                "sensitivity": round(float(sens), 4),
                "specificity": round(float(spec), 4),
                "youden_j": round(float(youden), 4)
            })

            if f1 > best_f1:
                best_f1 = f1
                best_t_f1 = t

            if youden > best_youden:
                best_youden = youden
                best_t_youden = t

            if sens >= 0.80 and spec > best_spec_at_sens80:
                best_spec_at_sens80 = spec
                best_t_sens80 = t

        if best_spec_at_sens80 == -1.0:
            best_t_sens80 = float(np.min(pc))

        f1_thresh.append(round(float(best_t_f1), 4))
        sens80_thresh.append(round(float(best_t_sens80), 4))
        youden_thresh.append(round(float(best_t_youden), 4))

    return {
        "f1_optimized": f1_thresh,
        "sensitivity_80": sens80_thresh,
        "youden_j": youden_thresh,
        "sweep_records": sweep_records
    }

def evaluate_cohort(y_true: np.ndarray, probs: np.ndarray, thresholds: list):
    n_classes = y_true.shape[1]
    per_class = {}
    macro = {"auc": [], "ap": [], "f1": [], "prec": [], "sens": [], "spec": [], "brier": []}

    for c, cname in enumerate(TARGET_CLASSES):
        yc = y_true[:, c]
        pc = probs[:, c]
        t = thresholds[c]
        pred = (pc >= t).astype(int)

        tn, fp, fn, tp = confusion_matrix(yc, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = precision_score(yc, pred, zero_division=0)
        f1 = f1_score(yc, pred, zero_division=0)
        brier = brier_score_loss(yc, pc)
        auc = roc_auc_score(yc, pc) if len(np.unique(yc)) > 1 else np.nan
        ap = average_precision_score(yc, pc) if len(np.unique(yc)) > 1 else np.nan

        macro["auc"].append(auc)
        macro["ap"].append(ap)
        macro["f1"].append(f1)
        macro["prec"].append(prec)
        macro["sens"].append(sens)
        macro["spec"].append(spec)
        macro["brier"].append(brier)

        per_class[cname] = {
            "threshold": t,
            "roc_auc": round(float(auc), 4),
            "pr_auc": round(float(ap), 4),
            "f1": round(float(f1), 4),
            "sensitivity": round(float(sens), 4),
            "specificity": round(float(spec), 4),
            "brier": round(float(brier), 4)
        }

    ece = compute_ece(probs, y_true)

    return {
        "macro_roc_auc": round(float(np.mean(macro["auc"])), 4),
        "macro_pr_auc": round(float(np.mean(macro["ap"])), 4),
        "macro_f1": round(float(np.mean(macro["f1"])), 4),
        "macro_precision": round(float(np.mean(macro["prec"])), 4),
        "macro_sensitivity": round(float(np.mean(macro["sens"])), 4),
        "macro_specificity": round(float(np.mean(macro["spec"])), 4),
        "macro_brier": round(float(np.mean(macro["brier"])), 4),
        "macro_ece": round(float(ece), 4),
        "per_class": per_class
    }

def run_threshold_optimization():
    print("=" * 78)
    print("FARMUR-CXR: B4-SPECIFIC DECISION THRESHOLD OPTIMIZATION")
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

    dev_patients = set(np.array(val_patients)[is_dev])
    eval_patients = set(np.array(val_patients)[is_eval])
    assert len(dev_patients.intersection(eval_patients)) == 0, "FATAL: Patient leakage detected!"
    print(f"[Split] Development Set: {len(dev_feats)} images ({len(dev_patients)} patients)")
    print(f"[Split] Core Evaluation Set: {len(eval_feats)} images ({len(eval_patients)} patients)")
    print(f"[Integrity] Zero patient overlap verified.")

    # 2. Compute Probabilities
    with h5py.File(B2_CKPT, "r") as f:
        W_A = f["layers/dense/vars/0"][:]
        b_A = f["layers/dense/vars/1"][:]

    with h5py.File(B4_CKPT, "r") as f:
        W_B = f["layers/dense/vars/0"][:]
        b_B = f["layers/dense/vars/1"][:]

    dev_p_A = sigmoid(dev_feats @ W_A + b_A)
    dev_p_B = sigmoid(dev_feats @ W_B + b_B)
    eval_p_A = sigmoid(eval_feats @ W_A + b_A)
    eval_p_B = sigmoid(eval_feats @ W_B + b_B)

    # 3. Development Threshold Tuning
    print("\n[Tuning] Optimizing thresholds on patient-disjoint development set...")
    tuning_A = find_thresholds(dev_labels, dev_p_A)
    tuning_B = find_thresholds(dev_labels, dev_p_B)

    thresh_A_f1 = tuning_A["f1_optimized"]
    thresh_B_f1 = tuning_B["f1_optimized"]
    thresh_B_sens80 = tuning_B["sensitivity_80"]
    thresh_B_youden = tuning_B["youden_j"]

    print(f"  Model A F1-Optimal Thresholds: {thresh_A_f1}")
    print(f"  Model B F1-Optimal Thresholds: {thresh_B_f1}")
    print(f"  Model B Sens80 Thresholds:     {thresh_B_sens80}")
    print(f"  Model B Youden J Thresholds:   {thresh_B_youden}")

    # 4. Mandatory 3-Way Core Evaluation
    common_b5 = [0.24, 0.12, 0.075, 0.21, 0.345]
    univ_05 = [0.5, 0.5, 0.5, 0.5, 0.5]

    eval_A_univ = evaluate_cohort(eval_labels, eval_p_A, univ_05)
    eval_B_univ = evaluate_cohort(eval_labels, eval_p_B, univ_05)

    eval_A_b5 = evaluate_cohort(eval_labels, eval_p_A, common_b5)
    eval_B_b5 = evaluate_cohort(eval_labels, eval_p_B, common_b5)

    eval_A_opt = evaluate_cohort(eval_labels, eval_p_A, thresh_A_f1)
    eval_B_opt = evaluate_cohort(eval_labels, eval_p_B, thresh_B_f1)
    eval_B_sens80 = evaluate_cohort(eval_labels, eval_p_B, thresh_B_sens80)

    # 5. Build Summary Comparison Table
    comparison_rows = [
        {"comparison": "1. Universal Threshold (0.50)", "model": "Model A (Baseline)", "macro_roc_auc": eval_A_univ["macro_roc_auc"], "macro_pr_auc": eval_A_univ["macro_pr_auc"], "macro_f1": eval_A_univ["macro_f1"], "macro_sensitivity": eval_A_univ["macro_sensitivity"], "macro_specificity": eval_A_univ["macro_specificity"], "macro_ece": eval_A_univ["macro_ece"], "macro_brier": eval_A_univ["macro_brier"], "thresholds": str(univ_05)},
        {"comparison": "1. Universal Threshold (0.50)", "model": "Model B (Fast-AT)", "macro_roc_auc": eval_B_univ["macro_roc_auc"], "macro_pr_auc": eval_B_univ["macro_pr_auc"], "macro_f1": eval_B_univ["macro_f1"], "macro_sensitivity": eval_B_univ["macro_sensitivity"], "macro_specificity": eval_B_univ["macro_specificity"], "macro_ece": eval_B_univ["macro_ece"], "macro_brier": eval_B_univ["macro_brier"], "thresholds": str(univ_05)},
        {"comparison": "2. Common B5 Thresholds", "model": "Model A (Baseline)", "macro_roc_auc": eval_A_b5["macro_roc_auc"], "macro_pr_auc": eval_A_b5["macro_pr_auc"], "macro_f1": eval_A_b5["macro_f1"], "macro_sensitivity": eval_A_b5["macro_sensitivity"], "macro_specificity": eval_A_b5["macro_specificity"], "macro_ece": eval_A_b5["macro_ece"], "macro_brier": eval_A_b5["macro_brier"], "thresholds": str(common_b5)},
        {"comparison": "2. Common B5 Thresholds", "model": "Model B (Fast-AT)", "macro_roc_auc": eval_B_b5["macro_roc_auc"], "macro_pr_auc": eval_B_b5["macro_pr_auc"], "macro_f1": eval_B_b5["macro_f1"], "macro_sensitivity": eval_B_b5["macro_sensitivity"], "macro_specificity": eval_B_b5["macro_specificity"], "macro_ece": eval_B_b5["macro_ece"], "macro_brier": eval_B_b5["macro_brier"], "thresholds": str(common_b5)},
        {"comparison": "3. Model-Specific Dev-Optimized", "model": "Model A (Baseline)", "macro_roc_auc": eval_A_opt["macro_roc_auc"], "macro_pr_auc": eval_A_opt["macro_pr_auc"], "macro_f1": eval_A_opt["macro_f1"], "macro_sensitivity": eval_A_opt["macro_sensitivity"], "macro_specificity": eval_A_opt["macro_specificity"], "macro_ece": eval_A_opt["macro_ece"], "macro_brier": eval_A_opt["macro_brier"], "thresholds": str(thresh_A_f1)},
        {"comparison": "3. Model-Specific Dev-Optimized", "model": "Model B (Fast-AT)", "macro_roc_auc": eval_B_opt["macro_roc_auc"], "macro_pr_auc": eval_B_opt["macro_pr_auc"], "macro_f1": eval_B_opt["macro_f1"], "macro_sensitivity": eval_B_opt["macro_sensitivity"], "macro_specificity": eval_B_opt["macro_specificity"], "macro_ece": eval_B_opt["macro_ece"], "macro_brier": eval_B_opt["macro_brier"], "thresholds": str(thresh_B_f1)},
        {"comparison": "3b. Model B Sensitivity >= 0.80", "model": "Model B (Fast-AT)", "macro_roc_auc": eval_B_sens80["macro_roc_auc"], "macro_pr_auc": eval_B_sens80["macro_pr_auc"], "macro_f1": eval_B_sens80["macro_f1"], "macro_sensitivity": eval_B_sens80["macro_sensitivity"], "macro_specificity": eval_B_sens80["macro_specificity"], "macro_ece": eval_B_sens80["macro_ece"], "macro_brier": eval_B_sens80["macro_brier"], "thresholds": str(thresh_B_sens80)}
    ]
    df_comp = pd.DataFrame(comparison_rows)
    print("\n[Results] Three-Way Threshold Comparison on Core Evaluation Cohort:")
    print(df_comp[["comparison", "model", "macro_roc_auc", "macro_f1", "macro_sensitivity", "macro_specificity", "macro_ece"]].to_string())

    # Save CSV
    comp_csv = os.path.join(OUTPUT_DIR, "B4_THRESHOLD_COMPARISON.csv")
    df_comp.to_csv(comp_csv, index=False)

    # Save full sweep records
    pd.DataFrame(tuning_B["sweep_records"]).to_csv(os.path.join(OUTPUT_DIR, "B4_DEV_THRESHOLD_SWEEP.csv"), index=False)

    return df_comp, eval_A_opt, eval_B_opt

if __name__ == "__main__":
    run_threshold_optimization()
