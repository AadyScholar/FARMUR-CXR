#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3B Full-Precision Five-Model Matched Clean Evaluation
=======================================================================
Evaluates all five Seed 42 models at full float precision from saved checkpoints:
- Model A: Frozen DenseNet-121 + BCE (B2-B Baseline)
- Model B: Frozen DenseNet-121 + Fast-AT (Stage 2B/2C)
- Model C: Unfrozen DenseNet-121 + BCE (Stage 3A-P0)
- Model D: Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)
- Model E: Unfrozen DenseNet-121 + PGD-5 Mixed BCE (Stage 3B Selected)

Strictly computes all ROC-AUC, PR-AUC, F1, ECE, Brier, and bootstrap statistics
on unrounded float arrays and stores unrounded float predictions in manifests.
Never reports p = 0.000 (uses Phipson-Smyth +1-corrected two-sided bootstrap p).
"""

import os
import sys
import time
import json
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
    DEV_CALIB_CSV,
    CORE_TEST_CSV,
    EXPERT_VALID_CSV,
    CLASSES,
    LABEL_COLS,
    STAGE2C_THRESHOLDS,
    UNIV_05_THRESHOLDS,
    load_image_batch,
    build_corrected_model,
    validated_logits_to_probs,
    evaluate_predictions,
    find_f1_thresholds
)

STAGE_3A_CORR_DIR = "research_improvements/stage_3a_corrected"
STAGE_3B_DIR = "research_improvements/stage_3b"
MANIFESTS_DIR = os.path.join(STAGE_3B_DIR, "manifests")
CKPT_C = os.path.join(STAGE_3A_CORR_DIR, "checkpoints", "model_C_corrected_seed42_final.weights.h5")
CKPT_D = os.path.join(STAGE_3A_CORR_DIR, "checkpoints", "model_D_corrected_seed42_final.weights.h5")
CKPT_E = os.path.join(STAGE_3B_DIR, "checkpoints", "model_E_seed42_selected.weights.h5")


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


def predict_cohort_full_precision(model, paths: List[str], batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    logits_list = []
    n = len(paths)
    for start in range(0, n, batch_size):
        sub = paths[start : min(start + batch_size, n)]
        xb = tf.constant(load_image_batch(sub), dtype=tf.float32)
        lg = model(xb, training=False).numpy().astype(np.float64)
        logits_list.append(lg)
    logits = np.concatenate(logits_list, axis=0)
    probs = validated_logits_to_probs(logits, model=model)
    return logits, probs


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


def run_patient_bootstrap_and_paired(
    patients: np.ndarray,
    labels: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    thresholds_dict: Dict[str, List[float]],
    cohort_name: str,
    n_resamples: int = 1000,
    seed: int = 42
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    unique_pts = np.unique(patients)
    n_pts = len(unique_pts)
    pt_idx_map = {p: np.where(patients == p)[0] for p in unique_pts}
    rng = np.random.RandomState(seed)

    model_ids = list(probs_dict.keys())
    boot_auc = {m: [] for m in model_ids}
    boot_pr = {m: [] for m in model_ids}
    boot_f1_dev = {m: [] for m in model_ids}

    for _ in range(n_resamples):
        sampled_pts = rng.choice(unique_pts, size=n_pts, replace=True)
        idx = np.concatenate([pt_idx_map[p] for p in sampled_pts])
        y_b = labels[idx]
        if any(len(np.unique(y_b[:, c])) < 2 for c in range(len(CLASSES))):
            continue
        for m in model_ids:
            p_b = probs_dict[m][idx]
            th_m = thresholds_dict[m]
            auc_m = np.mean([roc_auc_score(y_b[:, c], p_b[:, c]) for c in range(len(CLASSES))])
            pr_m = np.mean([average_precision_score(y_b[:, c], p_b[:, c]) for c in range(len(CLASSES))])
            f1_m = np.mean([
                f1_score(y_b[:, c], (p_b[:, c] >= th_m[c]).astype(int), zero_division=0)
                for c in range(len(CLASSES))
            ])
            boot_auc[m].append(float(auc_m))
            boot_pr[m].append(float(pr_m))
            boot_f1_dev[m].append(float(f1_m))

    single_cis = {}
    for m in model_ids:
        arr = np.array(boot_auc[m])
        single_cis[m] = {
            "boot_mean": float(np.mean(arr)),
            "boot_sd": float(np.std(arr, ddof=1)),
            "ci_95_lower": float(np.percentile(arr, 2.5)),
            "ci_95_upper": float(np.percentile(arr, 97.5))
        }

    pairs = [
        ("ModelE", "ModelD", "E_minus_D (PGD-5 vs Fast-AT, both unfrozen)"),
        ("ModelE", "ModelC", "E_minus_C (PGD-5 vs Standard BCE, both unfrozen)"),
        ("ModelE", "ModelB", "E_minus_B (Unfrozen PGD-5 vs Frozen Fast-AT)"),
        ("ModelE", "ModelA", "E_minus_A (Unfrozen PGD-5 vs Frozen BCE)"),
        ("ModelD", "ModelC", "D_minus_C (Unfrozen Fast-AT vs Unfrozen BCE)"),
        ("ModelC", "ModelA", "C_minus_A (Unfrozen BCE vs Frozen BCE)"),
        ("ModelB", "ModelA", "B_minus_A (Frozen Fast-AT vs Frozen BCE)")
    ]
    paired_rows = []
    for m1, m0, label in pairs:
        for metric_name, store in [
            ("Macro ROC-AUC", boot_auc),
            ("Macro PR-AUC", boot_pr),
            ("Macro F1 (Dev-Opt)", boot_f1_dev)
        ]:
            d = np.array(store[m1]) - np.array(store[m0])
            mean_d = float(np.mean(d))
            sd_d = float(np.std(d, ddof=1))
            ci_l = float(np.percentile(d, 2.5))
            ci_u = float(np.percentile(d, 97.5))
            p_corr, k_cross, n_val, p_fmt = phipson_smyth_p(d)
            paired_rows.append({
                "cohort": cohort_name,
                "condition": "CLEAN",
                "comparison": label,
                "metric": metric_name,
                "mean_m1": float(np.mean(store[m1])),
                "mean_m0": float(np.mean(store[m0])),
                "mean_difference": mean_d,
                "bootstrap_sd": sd_d,
                "ci_95_lower": ci_l,
                "ci_95_upper": ci_u,
                "n_crossing_zero": k_cross,
                "n_valid_resamples": n_val,
                "phipson_smyth_p_value": p_corr,
                "bootstrap_p_description": p_fmt,
                "ci_excludes_zero": bool(ci_l > 0.0 or ci_u < 0.0)
            })

    return single_cis, paired_rows


def main():
    print("=" * 80)
    print("FARMUR-CXR: STAGE 3B FULL-PRECISION FIVE-MODEL CLEAN EVALUATION")
    print("=" * 80)
    os.makedirs(STAGE_3B_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)

    df_dev = pd.read_csv(DEV_CALIB_CSV)
    dev_paths = df_dev["Path"].tolist()
    dev_labels = df_dev[LABEL_COLS].values.astype(np.float32)

    df_test = pd.read_csv(CORE_TEST_CSV)
    test_paths = df_test["Path"].tolist()
    test_labels = df_test[LABEL_COLS].values.astype(np.float32)
    test_patients = df_test["patient_id"].values

    df_valid_raw = pd.read_csv(EXPERT_VALID_CSV)
    df_valid = df_valid_raw[df_valid_raw["Frontal/Lateral"] == "Frontal"].copy().reset_index(drop=True)
    df_valid["patient_id"] = df_valid["Path"].apply(lambda p: p.split("/")[2])
    valid_paths = df_valid["Path"].tolist()
    valid_labels = df_valid[CLASSES].values.astype(np.float32)
    valid_patients = df_valid["patient_id"].values

    print(f"Dev Calibration:   {len(df_dev)} images, {df_dev['patient_id'].nunique()} patients")
    print(f"Internal Core Test:{len(df_test)} images, {len(np.unique(test_patients))} patients")
    print(f"Expert Validation: {len(df_valid)} images, {len(np.unique(valid_patients))} patients")

    models_cfg = [
        ("ModelA", "Frozen DenseNet-121 + BCE (B2-B Baseline)", False, CKPT_A, None),
        ("ModelB", "Frozen DenseNet-121 + Fast-AT (Stage 2B/2C)", False, CKPT_B, None),
        ("ModelC", "Unfrozen DenseNet-121 + BCE (Stage 3A-P0)", True, None, CKPT_C),
        ("ModelD", "Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)", True, None, CKPT_D),
        ("ModelE", "Unfrozen DenseNet-121 + PGD-5 Mixed BCE (Stage 3B)", True, None, CKPT_E),
    ]

    dev_probs, test_logits, test_probs, valid_logits, valid_probs = {}, {}, {}, {}, {}

    for m_id, m_name, unfreeze, init_h, full_ckpt in models_cfg:
        print(f"\n--- Loading & Evaluating {m_id}: {m_name} ---")
        t0 = time.perf_counter()
        model, _, _ = build_corrected_model(
            unfreeze_backbone=unfreeze,
            init_head_ckpt=init_h,
            full_weights_ckpt=full_ckpt,
            model_name=f"{m_id}_Stage3B_Clean",
            stage_label=f"Stage3B_Clean:{m_id}",
            reference_model_id=m_id if m_id in ("ModelA", "ModelB") else None,
        )
        _, dp = predict_cohort_full_precision(model, dev_paths)
        tl, tp = predict_cohort_full_precision(model, test_paths)
        vl, vp = predict_cohort_full_precision(model, valid_paths)

        dev_probs[m_id] = dp
        test_logits[m_id] = tl
        test_probs[m_id] = tp
        valid_logits[m_id] = vl
        valid_probs[m_id] = vp
        print(
            f"  Done in {time.perf_counter() - t0:.1f}s | "
            f"Test logits=[{tl.min():.3f}, {tl.max():.3f}] std={tl.std():.3f} | "
            f"probs=[{tp.min():.4f}, {tp.max():.4f}]"
        )

    thresholds_dev = {
        "ModelA": STAGE2C_THRESHOLDS["ModelA"],
        "ModelB": STAGE2C_THRESHOLDS["ModelB"],
        "ModelC": find_f1_thresholds(dev_labels, dev_probs["ModelC"]),
        "ModelD": find_f1_thresholds(dev_labels, dev_probs["ModelD"]),
        "ModelE": find_f1_thresholds(dev_labels, dev_probs["ModelE"]),
    }
    thresh_json = os.path.join(MANIFESTS_DIR, "dev_thresholds_stage3b.json")
    with open(thresh_json, "w") as f:
        json.dump({
            "primary_thresholds": thresholds_dev,
            "dev1000_crosscheck_ModelA": find_f1_thresholds(dev_labels, dev_probs["ModelA"]),
            "dev1000_crosscheck_ModelB": find_f1_thresholds(dev_labels, dev_probs["ModelB"]),
            "classes": CLASSES
        }, f, indent=2)
    print(f"\n[Saved] Dev-calibrated thresholds -> {thresh_json}")
    for m_id in ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"]:
        print(f"  {m_id}: {thresholds_dev[m_id]}")

    clean_rows = []
    per_class_rows = []
    all_paired_rows = []

    cohort_specs = [
        ("Internal Core Test (N=2,002)", df_test, test_patients, test_labels, test_logits, test_probs, "clean_test_predictions_stage3b.csv"),
        ("CheXpert Expert Validation (N=202)", df_valid, valid_patients, valid_labels, valid_logits, valid_probs, "clean_expert_predictions_stage3b.csv"),
    ]

    for cohort_name, src_df, pt_ids, y_true, lg_dict, pr_dict, manifest_fn in cohort_specs:
        print(f"\n>>> Summarizing {cohort_name} <<<")
        cis, paired = run_patient_bootstrap_and_paired(
            pt_ids, y_true, pr_dict, thresholds_dev, cohort_name, n_resamples=1000, seed=42
        )
        all_paired_rows.extend(paired)

        new_cols = {}
        for m_id, m_name, _, _, _ in models_cfg:
            lg = lg_dict[m_id]
            pr = pr_dict[m_id]
            th = thresholds_dev[m_id]

            res_u05 = evaluate_predictions(pr, y_true, UNIV_05_THRESHOLDS)
            res_dev = evaluate_predictions(pr, y_true, th)
            ci = cis[m_id]

            clean_rows.append({
                "model_id": m_id,
                "model_name": m_name,
                "cohort": cohort_name,
                "macro_roc_auc": res_dev["macro_roc_auc"],
                "auc_ci_95_lower": ci["ci_95_lower"],
                "auc_ci_95_upper": ci["ci_95_upper"],
                "macro_pr_auc": res_dev["macro_pr_auc"],
                "macro_f1_univ05": res_u05["macro_f1"],
                "macro_sensitivity_univ05": res_u05["macro_sensitivity"],
                "macro_specificity_univ05": res_u05["macro_specificity"],
                "macro_f1_devopt": res_dev["macro_f1"],
                "macro_sensitivity_devopt": res_dev["macro_sensitivity"],
                "macro_specificity_devopt": res_dev["macro_specificity"],
                "macro_brier": res_dev["macro_brier"],
                "macro_ece": res_dev["macro_ece"],
                "logit_mean": float(np.mean(lg)),
                "logit_std": float(np.std(lg)),
                "logit_min": float(np.min(lg)),
                "logit_max": float(np.max(lg)),
                "prob_mean": float(np.mean(pr)),
                "prob_std": float(np.std(pr)),
                "prob_min": float(np.min(pr)),
                "prob_max": float(np.max(pr)),
                "devopt_thresholds": json.dumps(th)
            })

            for c_idx, c_name in enumerate(CLASSES):
                cd = res_dev["per_class"][c_name]
                cu = res_u05["per_class"][c_name]
                per_class_rows.append({
                    "model_id": m_id,
                    "model_name": m_name,
                    "cohort": cohort_name,
                    "condition": "CLEAN",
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
                    "ece": compute_class_ece(pr[:, c_idx], y_true[:, c_idx]),
                    "threshold_devopt": cd["threshold"]
                })
                # Store full-precision unrounded floats in prediction manifest
                new_cols[f"{m_id}_logit_{c_name}"] = lg[:, c_idx]
                new_cols[f"{m_id}_prob_{c_name}"] = pr[:, c_idx]
                new_cols[f"{m_id}_pred_devopt_{c_name}"] = (pr[:, c_idx] >= th[c_idx]).astype(int)
                new_cols[f"{m_id}_pred_u05_{c_name}"] = (pr[:, c_idx] >= 0.50).astype(int)

        manifest_df = pd.concat([src_df.reset_index(drop=True), pd.DataFrame(new_cols)], axis=1)
        man_path = os.path.join(MANIFESTS_DIR, manifest_fn)
        manifest_df.to_csv(man_path, index=False)
        print(f"  Saved full-precision manifest -> {man_path}")

    df_clean = pd.DataFrame(clean_rows)
    df_clean.to_csv(os.path.join(STAGE_3B_DIR, "CLEAN_EVALUATION.csv"), index=False)
    print("\n[Clean Evaluation Summary]")
    print(df_clean[["model_id", "cohort", "macro_roc_auc", "macro_pr_auc", "macro_f1_univ05", "macro_f1_devopt", "macro_ece", "macro_brier"]].to_string(index=False))

    pd.DataFrame(per_class_rows).to_csv(os.path.join(STAGE_3B_DIR, "PER_CLASS_RESULTS.csv"), index=False)
    pd.DataFrame(all_paired_rows).to_csv(os.path.join(MANIFESTS_DIR, "clean_paired_bootstrap_stats_stage3b.csv"), index=False)
    print("\nSaved CLEAN_EVALUATION.csv, PER_CLASS_RESULTS.csv, and clean_paired_bootstrap_stats_stage3b.csv.")


if __name__ == "__main__":
    main()
