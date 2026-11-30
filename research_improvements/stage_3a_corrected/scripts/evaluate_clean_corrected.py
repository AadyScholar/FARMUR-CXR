#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A-P0 Matched Clean Evaluation Pipeline
=========================================================
Evaluates all four corrected linear-logit experimental arms on Seed 42:
- Model A: Frozen DenseNet-121 + BCE (B2-B Baseline)
- Model B: Frozen DenseNet-121 + Fast-AT (Stage 2B/2C)
- Model C: Unfrozen DenseNet-121 + BCE (Stage 3A-P0)
- Model D: Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)

Cohorts:
1. Dev Calibration Set (N=1,000, 265 patients) -> F1-optimal thresholds for C & D.
2. Internal Core Test (N=2,002, 660 patients) -> Zero overlap with train/dev.
3. CheXpert Expert Validation (N=202 frontal, 200 patients) -> Radiologist consensus.

Outputs (under research_improvements/stage_3a_corrected/):
- CLEAN_EVALUATION.csv
- PER_CLASS_RESULTS.csv (clean Core Test & Expert Validation rows)
- manifests/clean_test_predictions_corrected.csv
- manifests/clean_expert_predictions_corrected.csv
- manifests/dev_thresholds_corrected.json
- manifests/clean_paired_bootstrap_stats.csv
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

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
MANIFESTS_DIR = os.path.join(STAGE_3A_CORR_DIR, "manifests")
CKPT_C = os.path.join(STAGE_3A_CORR_DIR, "checkpoints", "model_C_corrected_seed42_final.weights.h5")
CKPT_D = os.path.join(STAGE_3A_CORR_DIR, "checkpoints", "model_D_corrected_seed42_final.weights.h5")


def predict_cohort(model, paths: List[str], batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    logits_list = []
    n = len(paths)
    for start in range(0, n, batch_size):
        sub = paths[start : min(start + batch_size, n)]
        xb = tf.constant(load_image_batch(sub), dtype=tf.float32)
        lg = model(xb, training=False).numpy()
        logits_list.append(lg)
    logits = np.concatenate(logits_list, axis=0)
    probs = validated_logits_to_probs(logits, model=model)
    return logits, probs


def run_patient_bootstrap_and_paired(
    patients: np.ndarray,
    labels: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    thresholds_dict: Dict[str, List[float]],
    cohort_name: str,
    n_resamples: int = 1000,
    seed: int = 42
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, Any]]]:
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
            auc_m = np.mean([roc_auc_score(y_b[:, c], p_b[:, c]) for c in range(len(CLASSES))])
            pr_m = np.mean([average_precision_score(y_b[:, c], p_b[:, c]) for c in range(len(CLASSES))])
            th_m = thresholds_dict[m]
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
            "boot_mean": round(float(np.mean(arr)), 6),
            "boot_sd": round(float(np.std(arr, ddof=1)), 6),
            "ci_95_lower": round(float(np.percentile(arr, 2.5)), 6),
            "ci_95_upper": round(float(np.percentile(arr, 97.5)), 6)
        }

    pairs = [
        ("ModelD", "ModelC", "D_minus_C (Unfrozen Fast-AT vs Unfrozen BCE)"),
        ("ModelD", "ModelB", "D_minus_B (Unfrozen Fast-AT vs Frozen Fast-AT)"),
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
            p_val = 2.0 * float(np.mean(d <= 0)) if mean_d >= 0 else 2.0 * float(np.mean(d >= 0))
            p_val = min(p_val, 1.0)
            paired_rows.append({
                "cohort": cohort_name,
                "condition": "CLEAN",
                "comparison": label,
                "metric": metric_name,
                "mean_m1": round(float(np.mean(store[m1])), 6),
                "mean_m0": round(float(np.mean(store[m0])), 6),
                "mean_difference": round(mean_d, 6),
                "bootstrap_sd": round(sd_d, 6),
                "ci_95_lower": round(ci_l, 6),
                "ci_95_upper": round(ci_u, 6),
                "bootstrap_p_value": round(p_val, 5),
                "significant_at_005": bool(ci_l > 0.0 or ci_u < 0.0),
                "n_valid_resamples": len(d)
            })

    return single_cis, paired_rows


def main():
    print("=" * 80)
    print("FARMUR-CXR: STAGE 3A-P0 MATCHED CLEAN EVALUATION PIPELINE")
    print("=" * 80)
    os.makedirs(STAGE_3A_CORR_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)

    # 1. Load Cohorts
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

    # 2. Inference across all 4 models
    models_cfg = [
        ("ModelA", "Frozen DenseNet-121 + BCE (B2-B Baseline)", False, CKPT_A, None),
        ("ModelB", "Frozen DenseNet-121 + Fast-AT (Stage 2B/2C)", False, CKPT_B, None),
        ("ModelC", "Unfrozen DenseNet-121 + BCE (Stage 3A-P0)", True, None, CKPT_C),
        ("ModelD", "Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)", True, None, CKPT_D),
    ]

    dev_probs, test_logits, test_probs, valid_logits, valid_probs = {}, {}, {}, {}, {}

    for m_id, m_name, unfreeze, init_h, full_ckpt in models_cfg:
        print(f"\n--- Loading & Evaluating {m_id}: {m_name} ---")
        t0 = time.perf_counter()
        model, _, _ = build_corrected_model(
            unfreeze_backbone=unfreeze,
            init_head_ckpt=init_h,
            full_weights_ckpt=full_ckpt,
            model_name=f"{m_id}_CleanEval",
            stage_label=f"Stage3A-P0_CleanEval:{m_id}",
            reference_model_id=m_id if m_id in ("ModelA", "ModelB") else None,
        )
        _, dp = predict_cohort(model, dev_paths)
        tl, tp = predict_cohort(model, test_paths)
        vl, vp = predict_cohort(model, valid_paths)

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

    # 3. Threshold Selection (Stage 2C fixed for A/B; Dev-Calibrated F1-optimal for C/D)
    thresholds_dev = {
        "ModelA": STAGE2C_THRESHOLDS["ModelA"],
        "ModelB": STAGE2C_THRESHOLDS["ModelB"],
        "ModelC": find_f1_thresholds(dev_labels, dev_probs["ModelC"]),
        "ModelD": find_f1_thresholds(dev_labels, dev_probs["ModelD"]),
    }
    thresholds_audit = {
        "primary_thresholds": thresholds_dev,
        "dev1000_crosscheck_ModelA": find_f1_thresholds(dev_labels, dev_probs["ModelA"]),
        "dev1000_crosscheck_ModelB": find_f1_thresholds(dev_labels, dev_probs["ModelB"]),
        "classes": CLASSES
    }
    thresh_json = os.path.join(MANIFESTS_DIR, "dev_thresholds_corrected.json")
    with open(thresh_json, "w") as f:
        json.dump(thresholds_audit, f, indent=2)
    print(f"\n[Saved] Dev-calibrated thresholds -> {thresh_json}")
    for m_id in ["ModelA", "ModelB", "ModelC", "ModelD"]:
        print(f"  {m_id}: {thresholds_dev[m_id]}")

    # 4. Evaluate Cohorts & Bootstrap CIs
    clean_rows = []
    per_class_rows = []
    all_paired_rows = []

    cohort_specs = [
        ("Internal Core Test (N=2,002)", df_test, test_patients, test_labels, test_logits, test_probs, "clean_test_predictions_corrected.csv"),
        ("CheXpert Expert Validation (N=202)", df_valid, valid_patients, valid_labels, valid_logits, valid_probs, "clean_expert_predictions_corrected.csv"),
    ]

    for cohort_name, src_df, pt_ids, y_true, lg_dict, pr_dict, manifest_fn in cohort_specs:
        print(f"\n>>> Summarizing {cohort_name} <<<")
        cis, paired = run_patient_bootstrap_and_paired(
            pt_ids, y_true, pr_dict, thresholds_dev, cohort_name, n_resamples=1000, seed=42
        )
        all_paired_rows.extend(paired)

        manifest_df = src_df.copy()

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
                "macro_roc_auc": round(res_dev["macro_roc_auc"], 6),
                "auc_ci_95_lower": ci["ci_95_lower"],
                "auc_ci_95_upper": ci["ci_95_upper"],
                "macro_pr_auc": round(res_dev["macro_pr_auc"], 6),
                "macro_f1_univ05": round(res_u05["macro_f1"], 6),
                "macro_sensitivity_univ05": round(res_u05["macro_sensitivity"], 6),
                "macro_specificity_univ05": round(res_u05["macro_specificity"], 6),
                "macro_f1_devopt": round(res_dev["macro_f1"], 6),
                "macro_sensitivity_devopt": round(res_dev["macro_sensitivity"], 6),
                "macro_specificity_devopt": round(res_dev["macro_specificity"], 6),
                "macro_brier": round(res_dev["macro_brier"], 6),
                "macro_ece": round(res_dev["macro_ece"], 6),
                "logit_mean": round(float(np.mean(lg)), 6),
                "logit_std": round(float(np.std(lg)), 6),
                "logit_min": round(float(np.min(lg)), 6),
                "logit_max": round(float(np.max(lg)), 6),
                "prob_mean": round(float(np.mean(pr)), 6),
                "prob_std": round(float(np.std(pr)), 6),
                "prob_min": round(float(np.min(pr)), 6),
                "prob_max": round(float(np.max(pr)), 6),
                "devopt_thresholds": json.dumps(th)
            })

            for c_name in CLASSES:
                cd = res_dev["per_class"][c_name]
                cu = res_u05["per_class"][c_name]
                per_class_rows.append({
                    "model_id": m_id,
                    "model_name": m_name,
                    "cohort": cohort_name,
                    "condition": "CLEAN",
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
                    "ece": round(compute_class_ece(pr[:, CLASSES.index(c_name)], y_true[:, CLASSES.index(c_name)]), 6),
                    "threshold_devopt": cd["threshold"]
                })

            for c_idx, c_name in enumerate(CLASSES):
                manifest_df[f"{m_id}_logit_{c_name}"] = np.round(lg[:, c_idx], 6)
                manifest_df[f"{m_id}_prob_{c_name}"] = np.round(pr[:, c_idx], 6)
                manifest_df[f"{m_id}_pred_devopt_{c_name}"] = (pr[:, c_idx] >= th[c_idx]).astype(int)
                manifest_df[f"{m_id}_pred_u05_{c_name}"] = (pr[:, c_idx] >= 0.50).astype(int)

        man_path = os.path.join(MANIFESTS_DIR, manifest_fn)
        manifest_df.to_csv(man_path, index=False)
        print(f"  Saved manifest -> {man_path}")

    df_clean = pd.DataFrame(clean_rows)
    df_clean.to_csv(os.path.join(STAGE_3A_CORR_DIR, "CLEAN_EVALUATION.csv"), index=False)
    print("\n[Clean Evaluation Summary]")
    print(df_clean[["model_id", "cohort", "macro_roc_auc", "macro_pr_auc", "macro_f1_univ05", "macro_f1_devopt", "macro_ece", "macro_brier"]].to_string(index=False))

    pd.DataFrame(per_class_rows).to_csv(os.path.join(STAGE_3A_CORR_DIR, "PER_CLASS_RESULTS.csv"), index=False)
    pd.DataFrame(all_paired_rows).to_csv(os.path.join(MANIFESTS_DIR, "clean_paired_bootstrap_stats.csv"), index=False)
    print("\nSaved CLEAN_EVALUATION.csv, PER_CLASS_RESULTS.csv, and clean_paired_bootstrap_stats.csv.")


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


if __name__ == "__main__":
    main()
