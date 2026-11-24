#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B1 — Reliable Baseline Evaluation Script
==========================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Purpose:
--------
Execute a scientifically rigorous, deterministic evaluation of the
unmodified B0 DenseNet-121 baseline model across all 202 frontal
validation images from the CheXpert Small dataset.

Core Experimental Principles & Guardrails:
------------------------------------------
1. Model Preservation: Reads B0 weights as strictly read-only.
   No retraining, fine-tuning, or parameter overwriting.
2. Exact B0 Preprocessing:
   - RGB image format (3 channels)
   - Spatial dimensions: 224 x 224 pixels (bilinear interpolation)
   - Pixel rescaling: exactly 1 / 255.0 (NO DenseNet preprocess_input)
3. Exact Target Order & Label Policy:
   Order: 1. Atelectasis, 2. Cardiomegaly, 3. Consolidation,
          4. Edema, 5. Pleural Effusion.
   Policy ('mixed'): Atelectasis & Cardiomegaly (-1 -> 1),
                     Consolidation, Edema, Pleural Effusion (-1 -> 0),
                     Missing/unmentioned -> 0.
4. Validation Cohort: Exactly 202 frontal images (no data augmentation).
5. Explicit Metrics:
   - Experimental threshold: 0.5 (clearly identified as such)
   - Macro-soft-F1 loss (matching B0 training loss)
   - Per-class Precision, Sensitivity (Recall), Specificity, F1-score
   - Per-class ROC-AUC (single-class slices handled as NaN, never fabricated)
   - Macro-F1 and Macro-AUC
6. Demographic Analysis:
   - Stratified by Sex (Male, Female) and Age bins (<=40, 41-60, 61-75, >75)
   - Reporting subgroup sample sizes (n) and prevalence
   - Unknown age subgroup included in reporting if present, but excluded from disparity gap
   - Gaps reported as descriptive observations, acknowledging sample size constraints.
7. Reproducibility:
   - Fixed random seeds set for NumPy and TensorFlow (standard practice; note that
     seed setting alone does not guarantee bit-exact hardware determinism across all platforms).
"""

import os
import sys
import re
import json
import argparse
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

# Use tf_keras for legacy Keras 2 / HDF5 compatibility
import tf_keras as keras
import tensorflow as tf

# ---------------------------------------------------------------------------
# Constants and Configurations
# ---------------------------------------------------------------------------
TARGET_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]

UNCERTAIN_AS_ONE: List[str] = ["Atelectasis", "Cardiomegaly"]
UNCERTAIN_AS_ZERO: List[str] = ["Consolidation", "Edema", "Pleural Effusion"]

IMG_SIZE: Tuple[int, int] = (224, 224)
BATCH_SIZE: int = 16
EXPERIMENTAL_THRESHOLD: float = 0.5

DEFAULT_MODEL_PATH: str = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
DEFAULT_DATA_CSV: str = "/Users/aady/Downloads/archive/valid.csv"
DEFAULT_DATA_DIR: str = "/Users/aady/Downloads/archive"
DEFAULT_OUTPUT_DIR: str = "/Users/aady/Documents/Minor antigrav/results"


# ---------------------------------------------------------------------------
# Loss & Metric Definitions (Bit-exact matching original B0 notebook)
# ---------------------------------------------------------------------------
def macro_soft_f1_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Exact macro-soft-F1 loss from B0 Kaggle notebook (Cell 25)."""
    y = tf.cast(y_true, tf.float32)
    y_hat = tf.cast(y_pred, tf.float32)
    tp = tf.reduce_sum(y_hat * y, axis=0)
    fp = tf.reduce_sum(y_hat * (1.0 - y), axis=0)
    fn = tf.reduce_sum((1.0 - y_hat) * y, axis=0)
    soft_f1 = 2.0 * tp / (2.0 * tp + fn + fp + 1e-16)
    cost = 1.0 - soft_f1
    return tf.reduce_mean(cost)


def macro_f1_tensor_metric(y_true: tf.Tensor, y_pred: tf.Tensor, thresh: float = 0.5) -> tf.Tensor:
    """Exact macro-F1 tensor metric from B0 Kaggle notebook (Cell 26)."""
    y_pred_bin = tf.cast(tf.greater(y_pred, thresh), tf.float32)
    tp = tf.cast(tf.math.count_nonzero(y_pred_bin * y_true, axis=0), tf.float32)
    fp = tf.cast(tf.math.count_nonzero(y_pred_bin * (1.0 - y_true), axis=0), tf.float32)
    fn = tf.cast(tf.math.count_nonzero((1.0 - y_pred_bin) * y_true, axis=0), tf.float32)
    f1 = 2.0 * tp / (2.0 * tp + fn + fp + 1e-16)
    return tf.reduce_mean(f1)


# ---------------------------------------------------------------------------
# Model Verification & Loading
# ---------------------------------------------------------------------------
def load_and_verify_b0_model(model_path: str) -> keras.Model:
    """
    Loads the B0 model and performs explicit architectural verification
    to ensure it matches the specifications of B0 before running inference.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    print(f"\n[Verification] Loading baseline B0 model from: {model_path}")
    model = keras.models.load_model(model_path, compile=False)

    # 1. Check input shape
    expected_input_shape = (None, 224, 224, 3)
    actual_input_shape = model.input_shape
    assert actual_input_shape == expected_input_shape, (
        f"Input shape mismatch! Expected {expected_input_shape}, got {actual_input_shape}"
    )

    # 2. Check output shape
    expected_output_shape = (None, 5)
    actual_output_shape = model.output_shape
    assert actual_output_shape == expected_output_shape, (
        f"Output shape mismatch! Expected {expected_output_shape}, got {actual_output_shape}"
    )

    # 3. Check parameter counts and frozen backbone
    total_params = model.count_params()
    trainable_params = sum(tf.size(w).numpy() for w in model.trainable_weights)
    non_trainable_params = sum(tf.size(w).numpy() for w in model.non_trainable_weights)

    print(f"[Verification] Total parameters: {total_params:,}")
    print(f"[Verification] Trainable parameters: {trainable_params:,}")
    print(f"[Verification] Non-trainable parameters: {non_trainable_params:,}")

    assert actual_output_shape[-1] == len(TARGET_LABELS), "Output units != 5 target classes"
    assert trainable_params == 5125, (
        f"Expected 5,125 trainable parameters for frozen DenseNet-121 head, got {trainable_params}"
    )

    # 4. Forward pass sanity test on synthetic tensor
    dummy_input = np.ones((1, 224, 224, 3), dtype=np.float32) * 0.5
    dummy_pred = model.predict(dummy_input, verbose=0)
    assert dummy_pred.shape == (1, 5), f"Dummy prediction unexpected shape: {dummy_pred.shape}"
    assert np.all(dummy_pred >= 0.0) and np.all(dummy_pred <= 1.0), (
        "Model outputs are not valid sigmoid probabilities in [0, 1]!"
    )

    print("[Verification] Architectural and forward pass verification PASSED successfully.\n")
    return model


# ---------------------------------------------------------------------------
# Data Preprocessing & Loading
# ---------------------------------------------------------------------------
def prepare_validation_dataframe(csv_path: str, data_root: str) -> pd.DataFrame:
    """
    Reads the validation CSV, filters to Frontal images, applies the exact
    B0 mixed uncertain-label policy, and maps local image paths.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Validation CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"[Data] Loaded {len(df)} total rows from {csv_path}")

    # Frontal filter
    frontal_mask = df["Frontal/Lateral"].astype(str).str.lower() == "frontal"
    df_frontal = df[frontal_mask].copy().reset_index(drop=True)
    print(f"[Data] Filtered to {len(df_frontal)} Frontal images (expected 202)")

    if len(df_frontal) != 202:
        print(f"[Warning] Expected 202 frontal images, found {len(df_frontal)}.")

    # Resolve local file paths
    # CheXpert paths in CSV are: 'CheXpert-v1.0-small/valid/patientXXXXX/studyX/viewX_frontal.jpg'
    resolved_paths: List[str] = []
    for rel_path in df_frontal["Path"]:
        clean_rel = rel_path.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_root, clean_rel)
        if not os.path.exists(full_p):
            raise FileNotFoundError(f"Image file does not exist: {full_p}")
        resolved_paths.append(full_p)
    df_frontal["full_path"] = resolved_paths

    # Apply exact B0 'mixed' label policy
    # Atelectasis & Cardiomegaly: 1.0 and -1.0 -> 1; 0.0/missing -> 0
    # Consolidation, Edema, Pleural Effusion: 1.0 -> 1; -1.0/0.0/missing -> 0
    for cls in TARGET_LABELS:
        raw_vals = df_frontal[cls].fillna(0.0).astype(float)
        if cls in UNCERTAIN_AS_ONE:
            binary_labels = raw_vals.apply(lambda x: 1 if (x == 1.0 or x == -1.0) else 0)
        else:
            binary_labels = raw_vals.apply(lambda x: 1 if x == 1.0 else 0)
        df_frontal[f"label_{cls}"] = binary_labels.astype(int)

    # Extract Patient ID robustly using regex regardless of directory depth
    df_frontal["patient_id"] = df_frontal["Path"].apply(
        lambda p: re.search(r"(patient\d+)", str(p)).group(1) if re.search(r"(patient\d+)", str(p)) else "unknown"
    )

    # Age Bins for demographic fairness analysis
    def get_age_bin(age_val: Any) -> str:
        if pd.isna(age_val):
            return "Unknown"
        try:
            a = float(age_val)
            if a <= 40:
                return "<=40"
            elif a <= 60:
                return "41-60"
            elif a <= 75:
                return "61-75"
            else:
                return ">75"
        except (ValueError, TypeError):
            return "Unknown"

    df_frontal["age_bin"] = df_frontal["Age"].apply(get_age_bin)
    return df_frontal


def load_image_deterministic(image_path: str) -> np.ndarray:
    """
    Deterministic image preprocessor matching exact B0 pipeline:
    - RGB conversion
    - Resize to 224 x 224 with bilinear interpolation
    - Rescale by 1 / 255.0
    - NO random augmentations, NO DenseNet preprocess_input.
    """
    with Image.open(image_path) as img:
        img_rgb = img.convert("RGB")
        img_resized = img_rgb.resize(IMG_SIZE, resample=Image.Resampling.BILINEAR)
        img_array = np.asarray(img_resized, dtype=np.float32)
        img_rescaled = img_array / 255.0
    return img_rescaled


def create_evaluation_batches(df: pd.DataFrame, batch_size: int = BATCH_SIZE):
    """
    Yields deterministic evaluation batches of images, ground truth labels,
    and metadata without shuffling.
    """
    n = len(df)
    label_cols = [f"label_{cls}" for cls in TARGET_LABELS]
    for i in range(0, n, batch_size):
        batch_df = df.iloc[i : i + batch_size]
        batch_images = np.stack([load_image_deterministic(p) for p in batch_df["full_path"]], axis=0)
        batch_labels = batch_df[label_cols].to_numpy(dtype=np.int32)
        yield batch_images, batch_labels, batch_df


# ---------------------------------------------------------------------------
# Metric Computation
# ---------------------------------------------------------------------------
def compute_clinical_and_macro_metrics(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    threshold: float = EXPERIMENTAL_THRESHOLD
) -> Dict[str, Any]:
    """
    Computes per-class and macro-averaged metrics:
    - Precision, Sensitivity (Recall), Specificity, F1-Score at fixed threshold
    - ROC-AUC per class (handles single-class cases explicitly as NaN/None)
    - Macro-F1 and Macro-AUC
    """
    n_samples, n_classes = y_true.shape
    assert n_classes == len(TARGET_LABELS)

    y_pred_binary = (y_pred_probs >= threshold).astype(int)

    per_class_results = {}
    valid_aucs = []
    skipped_auc_classes = []

    for idx, cls in enumerate(TARGET_LABELS):
        yt = y_true[:, idx]
        yp = y_pred_probs[:, idx]
        yb = y_pred_binary[:, idx]

        tp = int(np.sum((yb == 1) & (yt == 1)))
        fp = int(np.sum((yb == 1) & (yt == 0)))
        tn = int(np.sum((yb == 0) & (yt == 0)))
        fn = int(np.sum((yb == 0) & (yt == 1)))

        positives = int(np.sum(yt == 1))
        negatives = int(np.sum(yt == 0))
        prevalence = float(positives / n_samples) if n_samples > 0 else 0.0

        # Precision, Sensitivity (Recall), Specificity, F1 (zero-denominator safe)
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        f1 = float(2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0

        # ROC-AUC computation with single-class guardrail
        unique_classes = np.unique(yt)
        if len(unique_classes) < 2:
            auc = None
            skipped_auc_classes.append({
                "class": cls,
                "reason": f"Only one class present in subset ({unique_classes.tolist()})"
            })
        else:
            auc = float(roc_auc_score(yt, yp))
            valid_aucs.append(auc)

        per_class_results[cls] = {
            "n_samples": n_samples,
            "positives": positives,
            "negatives": negatives,
            "prevalence": round(prevalence, 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "threshold": threshold,
            "precision": round(precision, 4),
            "sensitivity_recall": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4) if auc is not None else None
        }

    # Macro averages
    macro_precision = float(np.mean([per_class_results[c]["precision"] for c in TARGET_LABELS]))
    macro_sensitivity = float(np.mean([per_class_results[c]["sensitivity_recall"] for c in TARGET_LABELS]))
    macro_specificity = float(np.mean([per_class_results[c]["specificity"] for c in TARGET_LABELS]))
    macro_f1 = float(np.mean([per_class_results[c]["f1_score"] for c in TARGET_LABELS]))
    macro_auc = float(np.mean(valid_aucs)) if len(valid_aucs) > 0 else None

    # Compute dataset-level macro soft F1 loss using the exact formula
    macro_soft_loss_val = float(
        macro_soft_f1_loss(
            tf.constant(y_true, dtype=tf.float32),
            tf.constant(y_pred_probs, dtype=tf.float32)
        ).numpy()
    )

    return {
        "n_samples": n_samples,
        "experimental_threshold": threshold,
        "macro_soft_f1_loss": round(macro_soft_loss_val, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_roc_auc": round(macro_auc, 4) if macro_auc is not None else None,
        "macro_precision": round(macro_precision, 4),
        "macro_sensitivity": round(macro_sensitivity, 4),
        "macro_specificity": round(macro_specificity, 4),
        "classes_evaluated_for_auc": len(valid_aucs),
        "skipped_auc_classes": skipped_auc_classes,
        "per_class": per_class_results
    }


# ---------------------------------------------------------------------------
# Demographic Fairness Analysis
# ---------------------------------------------------------------------------
def compute_demographic_fairness_breakdown(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred_probs: np.ndarray
) -> Dict[str, Any]:
    """
    Calculates subgroup metrics across Sex and Age bins, reporting
    sample counts, prevalence, subgroup F1, subgroup AUC, and disparity gaps.
    Unknown age subgroup is reported if present, but excluded from age disparity gaps.
    """
    results: Dict[str, Any] = {"by_sex": {}, "by_age_bin": {}, "disparities": {}}

    # 1. Sex breakdown
    sex_groups = df["Sex"].unique()
    sex_macro_f1s = {}
    sex_macro_aucs = {}

    for s_val in sorted(sex_groups):
        idx = df[df["Sex"] == s_val].index.to_numpy()
        if len(idx) == 0:
            continue
        sub_yt = y_true[idx]
        sub_yp = y_pred_probs[idx]
        sub_metrics = compute_clinical_and_macro_metrics(sub_yt, sub_yp, threshold=EXPERIMENTAL_THRESHOLD)
        results["by_sex"][str(s_val)] = sub_metrics
        sex_macro_f1s[str(s_val)] = sub_metrics["macro_f1"]
        if sub_metrics["macro_roc_auc"] is not None:
            sex_macro_aucs[str(s_val)] = sub_metrics["macro_roc_auc"]

    # Sex disparity gap
    if len(sex_macro_f1s) >= 2:
        max_f1 = max(sex_macro_f1s.values())
        min_f1 = min(sex_macro_f1s.values())
        results["disparities"]["sex_macro_f1_gap"] = round(max_f1 - min_f1, 4)
    if len(sex_macro_aucs) >= 2:
        max_auc = max(sex_macro_aucs.values())
        min_auc = min(sex_macro_aucs.values())
        results["disparities"]["sex_macro_auc_gap"] = round(max_auc - min_auc, 4)

    # 2. Age bin breakdown (dynamically determine evaluated bins from data)
    standard_age_bins = ["<=40", "41-60", "61-75", ">75"]
    age_bins = [b for b in standard_age_bins if b in df["age_bin"].values]
    if "Unknown" in df["age_bin"].values:
        age_bins.append("Unknown")

    age_macro_f1s = {}
    age_macro_aucs = {}

    for ab in age_bins:
        idx = df[df["age_bin"] == ab].index.to_numpy()
        if len(idx) == 0:
            continue
        sub_yt = y_true[idx]
        sub_yp = y_pred_probs[idx]
        sub_metrics = compute_clinical_and_macro_metrics(sub_yt, sub_yp, threshold=EXPERIMENTAL_THRESHOLD)
        results["by_age_bin"][ab] = sub_metrics
        age_macro_f1s[ab] = sub_metrics["macro_f1"]
        if sub_metrics["macro_roc_auc"] is not None:
            age_macro_aucs[ab] = sub_metrics["macro_roc_auc"]

    # Age disparity gap: Exclude 'Unknown' age group from disparity calculations
    valid_age_f1s = [v for k, v in age_macro_f1s.items() if k != "Unknown"]
    valid_age_aucs = [v for k, v in age_macro_aucs.items() if k != "Unknown"]

    if len(valid_age_f1s) >= 2:
        max_f1_age = max(valid_age_f1s)
        min_f1_age = min(valid_age_f1s)
        results["disparities"]["age_macro_f1_gap"] = round(max_f1_age - min_f1_age, 4)
    if len(valid_age_aucs) >= 2:
        max_auc_age = max(valid_age_aucs)
        min_auc_age = min(valid_age_aucs)
        results["disparities"]["age_macro_auc_gap"] = round(max_auc_age - min_auc_age, 4)

    results["disparities"]["interpretability_note"] = (
        "Subgroup performance gaps reflect descriptive empirical observations on N=202 validation "
        "images. Small sample sizes per bin produce wider confidence intervals; observed differences "
        "do not alone prove demographic bias."
    )
    return results


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Stage B1: Reliable Baseline Evaluation for FARMUR-CXR")
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="Path to B0 model file")
    parser.add_argument("--data-csv", type=str, default=DEFAULT_DATA_CSV, help="Path to validation CSV")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR, help="Root path of CheXpert dataset")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directory to save results")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size for inference")
    parser.add_argument("--threshold", type=float, default=EXPERIMENTAL_THRESHOLD, help="Binary decision threshold")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    # Set random seeds for reproducibility
    # Note: Setting seeds ensures reproducible behavior in random number generators,
    # though platform/hardware-level accelerator determinism may depend on low-level backend configurations.
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    print("==================================================================")
    print("      FARMUR-CXR: STAGE B1 — RELIABLE BASELINE EVALUATION         ")
    print("==================================================================")

    # 1. Load and Verify Model
    model = load_and_verify_b0_model(args.model_path)

    # 2. Prepare Dataframe
    df = prepare_validation_dataframe(args.data_csv, args.data_dir)
    n_images = len(df)
    assert n_images == 202, f"Expected 202 frontal images, got {n_images}"

    # 3. Deterministic Inference Loop
    print(f"[Inference] Running deterministic evaluation on {n_images} frontal images...")
    all_preds_list: List[np.ndarray] = []
    all_labels_list: List[np.ndarray] = []

    for batch_imgs, batch_lbls, _ in create_evaluation_batches(df, batch_size=args.batch_size):
        preds = model.predict(batch_imgs, verbose=0)
        all_preds_list.append(preds)
        all_labels_list.append(batch_lbls)

    all_preds = np.concatenate(all_preds_list, axis=0)
    all_labels = np.concatenate(all_labels_list, axis=0)
    assert all_preds.shape == (n_images, 5), f"Prediction shape error: {all_preds.shape}"
    assert all_labels.shape == (n_images, 5), f"Label shape error: {all_labels.shape}"

    # 4. Compute Overall and Class-Wise Metrics
    print("\n[Metrics] Computing overall and pathology-specific metrics...")
    overall_metrics = compute_clinical_and_macro_metrics(all_labels, all_preds, threshold=args.threshold)

    # 5. Compute Demographic Breakdown
    print("[Demographics] Computing Sex and Age subgroup breakdowns...")
    demographic_metrics = compute_demographic_fairness_breakdown(df, all_labels, all_preds)

    # 6. Save Predictions Table
    pred_df = df[["Path", "patient_id", "Sex", "Age", "age_bin", "Frontal/Lateral", "AP/PA"]].copy()
    for i, cls in enumerate(TARGET_LABELS):
        pred_df[f"true_{cls}"] = all_labels[:, i]
        pred_df[f"prob_{cls}"] = all_preds[:, i]
        pred_df[f"pred_{cls}"] = (all_preds[:, i] >= args.threshold).astype(int)

    csv_out_path = os.path.join(args.output_dir, "b1_predictions.csv")
    pred_df.to_csv(csv_out_path, index=False)
    print(f"\n[Saved] Row-level predictions saved to: {csv_out_path}")

    # 7. Save Comprehensive JSON Summary
    full_report = {
        "experiment_id": "B1_Reliable_Baseline_Evaluation",
        "model_path": args.model_path,
        "dataset_csv": args.data_csv,
        "n_evaluated": n_images,
        "target_labels": TARGET_LABELS,
        "experimental_threshold": args.threshold,
        "seed": args.seed,
        "overall_summary": overall_metrics,
        "demographics_summary": demographic_metrics,
        "original_b0_comparison": {
            "b0_batch_sample_size": 16,
            "b0_augmentation_used": True,
            "b0_reported_validation_macro_f1": 0.56,
            "b0_reported_validation_loss": 0.45,
            "b1_full_validation_sample_size": 202,
            "b1_augmentation_used": False,
            "b1_macro_f1": overall_metrics["macro_f1"],
            "b1_macro_soft_f1_loss": overall_metrics["macro_soft_f1_loss"],
            "methodological_warning": (
                "Direct numerical comparison between B0 (reported 0.56 F1 / 0.45 loss) and B1 metrics is "
                "scientifically invalid. B0 metrics were computed on a single batch of 16 images subjected "
                "to random augmentation (shear, zoom, rotation, shifts, flip), whereas B1 evaluates all 202 "
                "frontal validation images deterministically without augmentation. B0 figures are recorded "
                "strictly for baseline provenance tracking."
            )
        }
    }

    json_out_path = os.path.join(args.output_dir, "b1_summary_metrics.json")
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"[Saved] Full metrics JSON saved to: {json_out_path}")

    # 8. Print Executive Terminal Summary Table
    print("\n" + "=" * 78)
    print("                   STAGE B1 EVALUATION RESULTS SUMMARY                    ")
    print("=" * 78)
    print(f"Cohort: {n_images} Frontal X-rays | Decision Threshold: {args.threshold} (Experimental)")
    print(f"Overall Macro-F1: {overall_metrics['macro_f1']:.4f} | Macro-AUC: {overall_metrics['macro_roc_auc']:.4f}")
    print(f"Overall Macro-Soft-F1 Loss: {overall_metrics['macro_soft_f1_loss']:.4f}")
    print("-" * 78)
    print(f"{'Pathology':<18} | {'Prev':<6} | {'Prec':<6} | {'Sens':<6} | {'Spec':<6} | {'F1':<6} | {'AUC':<6}")
    print("-" * 78)
    for cls in TARGET_LABELS:
        m = overall_metrics["per_class"][cls]
        auc_str = f"{m['roc_auc']:.4f}" if m['roc_auc'] is not None else " N/A "
        print(f"{cls:<18} | {m['prevalence']:<6.3f} | {m['precision']:<6.4f} | {m['sensitivity_recall']:<6.4f} | {m['specificity']:<6.4f} | {m['f1_score']:<6.4f} | {auc_str:<6}")
    print("-" * 78)

    print("\nDEMOGRAPHIC SUBGROUPS:")
    print("Sex Breakdown:")
    for sex, sm in demographic_metrics["by_sex"].items():
        auc_val = f"{sm['macro_roc_auc']:.4f}" if sm['macro_roc_auc'] is not None else "N/A"
        print(f"  - {sex:<6} (n={sm['n_samples']:3d}): Macro-F1 = {sm['macro_f1']:.4f}, Macro-AUC = {auc_val}")
    print(f"  Sex Disparity Gap: Macro-F1 Gap = {demographic_metrics['disparities'].get('sex_macro_f1_gap')}, Macro-AUC Gap = {demographic_metrics['disparities'].get('sex_macro_auc_gap')}")

    print("\nAge Bin Breakdown:")
    for ab, am in demographic_metrics["by_age_bin"].items():
        auc_val = f"{am['macro_roc_auc']:.4f}" if am['macro_roc_auc'] is not None else "N/A"
        print(f"  - {ab:<6} (n={am['n_samples']:3d}): Macro-F1 = {am['macro_f1']:.4f}, Macro-AUC = {auc_val}")
    print(f"  Age Disparity Gap (excl. Unknown): Macro-F1 Gap = {demographic_metrics['disparities'].get('age_macro_f1_gap')}, Macro-AUC Gap = {demographic_metrics['disparities'].get('age_macro_auc_gap')}")

    print("\n" + "#" * 78)
    print("METHODOLOGICAL COMPARISON NOTE:")
    print(full_report["original_b0_comparison"]["methodological_warning"])
    print("#" * 78)


if __name__ == "__main__":
    main()
