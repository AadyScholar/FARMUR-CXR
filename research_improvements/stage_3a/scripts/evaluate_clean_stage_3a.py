#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A Matched Clean Evaluation Pipeline
======================================================
Evaluates all four matched experimental arms on Seed 42:
- Model A: Frozen DenseNet-121 + standard BCE (B2-B Baseline)
- Model B: Frozen DenseNet-121 + corrected Fast-AT (Stage 2C Model B)
- Model C: Partially unfrozen DenseNet-121 + standard BCE (Stage 3A Model C)
- Model D: Partially unfrozen DenseNet-121 + corrected Fast-AT (Stage 3A Model D)

Across two disjoint evaluation cohorts:
1. Internal Core Test Cohort (N=2,002 images across 660 patients)
2. Official CheXpert Expert Validation Cohort (N=202 frontal images across 200 patients)

Outputs:
- CLEAN_EVALUATION.csv
- PER_CLASS_RESULTS.csv
- BOOTSTRAP_RESULTS.csv
- manifests/clean_test_predictions_stage3a.csv
- manifests/clean_expert_predictions_stage3a.csv
"""

import os
import sys
import time
import json
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from PIL import Image
import h5py
from scipy.special import expit as sigmoid
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    confusion_matrix,
    brier_score_loss
)

import tensorflow as tf
import tf_keras as keras

STAGE_3A_DIR = "research_improvements/stage_3a"
SCRIPTS_DIR = os.path.join(STAGE_3A_DIR, "scripts")
MANIFESTS_DIR = os.path.join(STAGE_3A_DIR, "manifests")
os.makedirs(STAGE_3A_DIR, exist_ok=True)
os.makedirs(MANIFESTS_DIR, exist_ok=True)

MODEL_B0_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
CKPT_A = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
CKPT_B = "checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5"
CKPT_C = os.path.join(STAGE_3A_DIR, "checkpoints", "model_C_seed42_final.weights.h5")
CKPT_D = os.path.join(STAGE_3A_DIR, "checkpoints", "model_D_seed42_final.weights.h5")

DATA_DIR = "/Users/aady/Downloads/archive"
TEST_COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
VALID_CSV = "/Users/aady/Downloads/archive/valid.csv"
DEV_CALIB_CSV = "data/splits/dev_calibration_1000.csv"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]

UNFROZEN_CONV_NAMES = [
    "conv5_block15_1_conv",
    "conv5_block15_2_conv",
    "conv5_block16_1_conv",
    "conv5_block16_2_conv"
]

THRESHOLDS_DEV_OPT = {
    "ModelA": [0.24, 0.12, 0.075, 0.21, 0.345],
    "ModelB": [0.23, 0.22, 0.09, 0.295, 0.27]
}
UNIV_05_THRESHOLDS = [0.50, 0.50, 0.50, 0.50, 0.50]

def load_image(path: str) -> np.ndarray:
    clean_p = path.replace("CheXpert-v1.0-small/", "")
    full_p = os.path.join(DATA_DIR, clean_p)
    with Image.open(full_p) as img:
        img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
        arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    return arr

def predict_cohort(model: keras.Model, paths: List[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
    n_samples = len(paths)
    n_batches = int(np.ceil(n_samples / batch_size))
    probs_list = []

    for b in range(n_batches):
        sub_paths = paths[b * batch_size : min((b + 1) * batch_size, n_samples)]
        imgs = [load_image(p) for p in sub_paths]
        xb = tf.constant(np.stack(imgs, axis=0), dtype=tf.float32)
        logits = model(xb, training=False)
        p = tf.nn.sigmoid(logits).numpy()
        probs_list.append(p)

    return np.concatenate(probs_list, axis=0)

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_prob, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    ece = 0.0
    n_samples = len(y_true)

    for b in range(n_bins):
        mask = (bin_indices == b)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (count / n_samples) * abs(avg_acc - avg_conf)

    return float(ece)

def evaluate_metrics(probs: np.ndarray, labels: np.ndarray, thresholds: List[float]) -> Dict[str, Any]:
    n_classes = len(CLASSES)
    auc_list, pr_auc_list, f1_list, sens_list, spec_list, brier_list, ece_list = [], [], [], [], [], [], []
    per_class = {}

    for c in range(n_classes):
        yc = labels[:, c]
        pc = probs[:, c]
        th = thresholds[c]

        auc = float(roc_auc_score(yc, pc)) if len(np.unique(yc)) > 1 else np.nan
        pr = float(average_precision_score(yc, pc)) if len(np.unique(yc)) > 1 else np.nan

        pred_c = (pc >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(yc, pred_c, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = float(f1_score(yc, pred_c, zero_division=0))
        brier = float(brier_score_loss(yc, pc))
        ece = compute_ece(yc, pc, n_bins=10)

        if not np.isnan(auc): auc_list.append(auc)
        if not np.isnan(pr): pr_auc_list.append(pr)
        f1_list.append(f1)
        sens_list.append(sens)
        spec_list.append(spec)
        brier_list.append(brier)
        ece_list.append(ece)

        per_class[CLASSES[c]] = {
            "roc_auc": round(auc, 6),
            "pr_auc": round(pr, 6),
            "f1": round(f1, 6),
            "sensitivity": round(sens, 6),
            "specificity": round(spec, 6),
            "brier": round(brier, 6),
            "ece": round(ece, 6),
            "threshold": round(th, 4)
        }

    return {
        "macro_roc_auc": float(np.mean(auc_list)),
        "macro_pr_auc": float(np.mean(pr_auc_list)),
        "macro_f1": float(np.mean(f1_list)),
        "macro_sensitivity": float(np.mean(sens_list)),
        "macro_specificity": float(np.mean(spec_list)),
        "macro_brier": float(np.mean(brier_list)),
        "macro_ece": float(np.mean(ece_list)),
        "per_class": per_class
    }

def find_best_f1_thresholds(labels: np.ndarray, probs: np.ndarray) -> List[float]:
    grid = np.linspace(0.02, 0.98, 193)
    best_thresh = []
    for c in range(len(CLASSES)):
        yc = labels[:, c]
        pc = probs[:, c]
        best_f1 = -1.0
        best_t = 0.50
        for t in grid:
            pred = (pc >= t).astype(int)
            f1 = f1_score(yc, pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        best_thresh.append(round(float(best_t), 4))
    return best_thresh

def run_patient_bootstrap(
    patients: np.ndarray,
    labels: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    n_resamples: int = 1000,
    seed: int = 42
) -> Dict[str, Any]:
    unique_pts = np.unique(patients)
    n_pts = len(unique_pts)
    pt_idx_map = {p: np.where(patients == p)[0] for p in unique_pts}

    rng = np.random.RandomState(seed)
    boot_aucs = {m: [] for m in probs_dict}

    for b in range(n_resamples):
        sampled_pts = rng.choice(unique_pts, size=n_pts, replace=True)
        sample_indices = np.concatenate([pt_idx_map[p] for p in sampled_pts])

        y_sample = labels[sample_indices]
        valid_b = True
        for c in range(len(CLASSES)):
            if len(np.unique(y_sample[:, c])) < 2:
                valid_b = False
                break
        if not valid_b:
            continue

        for m, p_mat in probs_dict.items():
            p_sample = p_mat[sample_indices]
            macro_auc = np.mean([roc_auc_score(y_sample[:, c], p_sample[:, c]) for c in range(len(CLASSES))])
            boot_aucs[m].append(float(macro_auc))

    cis = {}
    for m in probs_dict:
        arr = np.array(boot_aucs[m])
        cis[m] = {
            "mean": round(float(np.mean(arr)), 6),
            "sd": round(float(np.std(arr, ddof=1)), 6),
            "ci_95_lower": round(float(np.percentile(arr, 2.5)), 6),
            "ci_95_upper": round(float(np.percentile(arr, 97.5)), 6)
        }
    return cis

def main():
    print("=" * 80)
    print("FARMUR-CXR: Stage 3A Matched Clean Evaluation Pipeline")
    print("=" * 80)

    # Load Base Model Architecture
    print("[1/5] Loading Base Model Architecture...")
    base_model = keras.models.load_model(MODEL_B0_PATH, compile=False)
    dense_layer = base_model.get_layer("dense")

    # Load Cohorts
    print("[2/5] Loading Evaluation Cohorts...")
    # 1. Dev Calibration Set
    df_dev = pd.read_csv(DEV_CALIB_CSV)
    dev_labels = df_dev[[f"label_{c}" for c in CLASSES]].values.astype(np.float32)
    dev_paths = df_dev["Path"].tolist()

    # 2. Internal Core Test Cohort (N=2,002)
    df_test = pd.read_csv(TEST_COHORT_CSV)
    test_labels = df_test[[f"label_{c}" for c in CLASSES]].values.astype(np.float32)
    test_paths = df_test["Path"].tolist()
    test_patients = df_test["patient_id"].values

    # 3. Official CheXpert Expert Validation Cohort (N=202 frontal)
    df_valid_raw = pd.read_csv(VALID_CSV)
    df_valid = df_valid_raw[df_valid_raw["Frontal/Lateral"] == "Frontal"].copy().reset_index(drop=True)
    valid_labels = df_valid[CLASSES].values.astype(np.float32)
    valid_paths = df_valid["Path"].tolist()
    valid_patients = df_valid["Path"].apply(lambda p: p.split("/")[2]).values

    print(f"  Dev Calibration Set: {len(df_dev)} images, {df_dev['patient_id'].nunique()} patients")
    print(f"  Internal Core Test:  {len(df_test)} images, {len(np.unique(test_patients))} patients")
    print(f"  Expert Validation:   {len(df_valid)} images, {len(np.unique(valid_patients))} patients")

    # Model evaluation containers
    models_config = [
        ("ModelA", "Frozen DenseNet-121 + BCE (B2-B Baseline)", "frozen", CKPT_A),
        ("ModelB", "Frozen DenseNet-121 + Fast-AT (Stage 2C)", "frozen", CKPT_B),
        ("ModelC", "Unfrozen DenseNet-121 + BCE (Stage 3A)", "unfrozen", CKPT_C),
        ("ModelD", "Unfrozen DenseNet-121 + Fast-AT (Stage 3A)", "unfrozen", CKPT_D)
    ]

    all_test_probs = {}
    all_valid_probs = {}
    all_dev_probs = {}

    print("\n[3/5] Running Forward Inference for All 4 Models...")
    for model_id, model_name, m_type, ckpt_path in models_config:
        print(f"\n--- Loading and Evaluating {model_id}: {model_name} ---")
        if m_type == "frozen":
            # Load weights into dense layer only
            with h5py.File(ckpt_path, "r") as f:
                W = f["layers/dense/vars/0"][:]
                b = f["layers/dense/vars/1"][:]
            dense_layer.set_weights([W, b])
            # Reset conv layers to B0
            b0_fresh = keras.models.load_model(MODEL_B0_PATH, compile=False)
            for l_name in UNFROZEN_CONV_NAMES:
                base_model.get_layer(l_name).set_weights(b0_fresh.get_layer(l_name).get_weights())
        else:
            # Full model weights load
            base_model.load_weights(ckpt_path)

        # 1. Dev Calibration inference
        t0 = time.perf_counter()
        probs_dev = predict_cohort(base_model, dev_paths)
        all_dev_probs[model_id] = probs_dev

        # 2. Test inference
        probs_test = predict_cohort(base_model, test_paths)
        all_test_probs[model_id] = probs_test

        # 3. Expert Valid inference
        probs_valid = predict_cohort(base_model, valid_paths)
        all_valid_probs[model_id] = probs_valid
        t1 = time.perf_counter()
        print(f"  Inference completed in {t1 - t0:.2f}s across all cohorts.")

    # Threshold Calibration on Dev Set for Models C and D
    print("\n[4/5] Calibrating Development Decision Thresholds...")
    THRESHOLDS_DEV_OPT["ModelC"] = find_best_f1_thresholds(dev_labels, all_dev_probs["ModelC"])
    THRESHOLDS_DEV_OPT["ModelD"] = find_best_f1_thresholds(dev_labels, all_dev_probs["ModelD"])

    for m_id in ["ModelA", "ModelB", "ModelC", "ModelD"]:
        print(f"  {m_id} Dev-Optimized Thresholds: {THRESHOLDS_DEV_OPT[m_id]}")

    # Compute Metrics on Test and Expert Valid Cohorts
    print("\n[5/5] Computing Classification Metrics and Bootstrap Confidence Intervals...")
    summary_records = []
    per_class_records = []

    cohort_evals = [
        ("Internal Core Test (N=2,002)", test_labels, all_test_probs, test_patients, "clean_test_predictions_stage3a.csv", df_test),
        ("CheXpert Expert Validation (N=202)", valid_labels, all_valid_probs, valid_patients, "clean_expert_predictions_stage3a.csv", df_valid)
    ]

    bootstrap_records = []

    for cohort_name, y_true, probs_dict, pt_ids, pred_filename, source_df in cohort_evals:
        print(f"\n>>> Evaluating on {cohort_name} <<<")
        # Bootstrap CIs for Macro ROC-AUC
        boot_cis = run_patient_bootstrap(pt_ids, y_true, probs_dict, n_resamples=1000, seed=42)

        pred_manifest = source_df.copy()

        for model_id, model_name, m_type, _ in models_config:
            p_mat = probs_dict[model_id]
            th_dev = THRESHOLDS_DEV_OPT[model_id]

            res_dev = evaluate_metrics(p_mat, y_true, th_dev)
            res_u05 = evaluate_metrics(p_mat, y_true, UNIV_05_THRESHOLDS)
            ci_info = boot_cis[model_id]

            summary_records.append({
                "model_id": model_id,
                "model_name": model_name,
                "cohort": cohort_name,
                "macro_roc_auc": round(res_dev["macro_roc_auc"], 6),
                "macro_pr_auc": round(res_dev["macro_pr_auc"], 6),
                "macro_f1_univ05": round(res_u05["macro_f1"], 6),
                "macro_f1_devopt": round(res_dev["macro_f1"], 6),
                "macro_sensitivity_devopt": round(res_dev["macro_sensitivity"], 6),
                "macro_specificity_devopt": round(res_dev["macro_specificity"], 6),
                "macro_brier": round(res_dev["macro_brier"], 6),
                "macro_ece": round(res_dev["macro_ece"], 6),
                "auc_ci_lower": ci_info["ci_95_lower"],
                "auc_ci_upper": ci_info["ci_95_upper"]
            })

            bootstrap_records.append({
                "model_id": model_id,
                "cohort": cohort_name,
                "metric": "Macro ROC-AUC",
                "mean": ci_info["mean"],
                "sd": ci_info["sd"],
                "ci_95_lower": ci_info["ci_95_lower"],
                "ci_95_upper": ci_info["ci_95_upper"]
            })

            # Record per-class metrics
            for c_name, c_dict in res_dev["per_class"].items():
                u05_c = res_u05["per_class"][c_name]
                per_class_records.append({
                    "model_id": model_id,
                    "model_name": model_name,
                    "cohort": cohort_name,
                    "pathology": c_name,
                    "roc_auc": c_dict["roc_auc"],
                    "pr_auc": c_dict["pr_auc"],
                    "f1_devopt": c_dict["f1"],
                    "f1_univ05": u05_c["f1"],
                    "sensitivity_devopt": c_dict["sensitivity"],
                    "specificity_devopt": c_dict["specificity"],
                    "brier": c_dict["brier"],
                    "ece": c_dict["ece"],
                    "threshold_devopt": c_dict["threshold"]
                })

            # Append to sample manifest
            for c_idx, c_name in enumerate(CLASSES):
                pred_manifest[f"{model_id}_prob_{c_name}"] = p_mat[:, c_idx]
                pred_manifest[f"{model_id}_pred_devopt_{c_name}"] = (p_mat[:, c_idx] >= th_dev[c_idx]).astype(int)
                pred_manifest[f"{model_id}_pred_u05_{c_name}"] = (p_mat[:, c_idx] >= 0.50).astype(int)

        manifest_save_p = os.path.join(MANIFESTS_DIR, pred_filename)
        pred_manifest.to_csv(manifest_save_p, index=False)
        print(f"  Saved sample predictions manifest -> {manifest_save_p}")

    # Save CSV outputs
    df_clean = pd.DataFrame(summary_records)
    out_clean_path = os.path.join(STAGE_3A_DIR, "CLEAN_EVALUATION.csv")
    df_clean.to_csv(out_clean_path, index=False)
    print(f"\n[Saved] CLEAN_EVALUATION.csv -> {out_clean_path}")

    df_per_class = pd.DataFrame(per_class_records)
    out_per_class_path = os.path.join(STAGE_3A_DIR, "PER_CLASS_RESULTS.csv")
    df_per_class.to_csv(out_per_class_path, index=False)
    print(f"[Saved] PER_CLASS_RESULTS.csv -> {out_per_class_path}")

    df_boot = pd.DataFrame(bootstrap_records)
    out_boot_path = os.path.join(STAGE_3A_DIR, "BOOTSTRAP_RESULTS.csv")
    df_boot.to_csv(out_boot_path, index=False)
    print(f"[Saved] BOOTSTRAP_RESULTS.csv -> {out_boot_path}")

    print("\nClean evaluation complete!")

if __name__ == "__main__":
    main()
