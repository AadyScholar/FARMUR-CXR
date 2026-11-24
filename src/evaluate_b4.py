#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B4 Seed 42 Adversarial Evaluation
===================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Evaluates the trained B4 Seed 42 Fast-AT model on the exact frozen B3
core evaluation cohort (2,002 images across 660 patients) under:
1. Clean baseline evaluation.
2. FGSM (eps = 4/255).
3. PGD-10 with random start (eps = 4/255, alpha = 1/255, 10 iterations).

Uses the exact deterministic attack noise protocol, image preprocessing,
and primary threshold (0.5) established in Stage B3, without tuning any
hyperparameters on the evaluation cohort.
Directly compares results against the frozen B2-B Seed 42 baseline.
"""

import os
import sys
import time
import json
import hashlib
import resource
from typing import Dict, List, Tuple, Any

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

import tensorflow as tf
import tf_keras as keras

# ---------------------------------------------------------------------------
# Default Paths & Configuration
# ---------------------------------------------------------------------------
BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
B4_CKPT_PATH = "checkpoints/b4/b4_seed42_final.weights.h5"
B3_COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
DATA_DIR = "/Users/aady/Downloads/archive"
OUTPUT_DIR = "results/b4"

B2_BASELINE_METRICS_PATH = "results/b3/b3_b_seed42_metrics.json"

BATCH_SIZE = 16
IMG_SIZE = (224, 224)
EPS_VAL = 4.0 / 255.0       # ~0.01568627
ALPHA_VAL = 1.0 / 255.0     # ~0.00392157 for PGD evaluation
PGD_STEPS = 10
PRIMARY_THRESHOLD = 0.5

LABEL_COLS = [
    "label_Atelectasis",
    "label_Cardiomegaly",
    "label_Consolidation",
    "label_Edema",
    "label_Pleural Effusion"
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compute_sha256(file_path: str) -> str:
    """Computes SHA256 checksum of a file on disk."""
    assert os.path.exists(file_path), f"File not found: {file_path}"
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_peak_memory_mb() -> float:
    """Returns peak RSS in megabytes on macOS."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_maxrss / (1024.0 * 1024.0)


def load_image_batch(paths: List[str], data_dir: str) -> np.ndarray:
    """Loads and preprocesses image batch strictly matching B0/B3."""
    batch_imgs = []
    for p in paths:
        clean_p = p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_dir, clean_p)
        with Image.open(full_p) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
        batch_imgs.append(arr)
    return np.stack(batch_imgs, axis=0)


def compute_metrics_for_scores(
    y_true: np.ndarray,
    probs_clean: np.ndarray,
    probs_eval: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """Computes full suite of discrimination, calibration, and subgroup metrics matching B3."""
    n_samples, n_classes = y_true.shape
    preds_clean = (probs_clean >= threshold).astype(int)
    preds_eval = (probs_eval >= threshold).astype(int)

    # Class-wise ROC-AUC, PR-AUC, F1, Sensitivity, Specificity
    class_aucs = []
    class_aps = []
    class_f1s = []
    class_sens = []
    class_specs = []
    class_fnrs = []
    class_fprs = []
    per_class = {}

    total_tp_to_fn = 0
    total_tn_to_fp = 0
    total_flips = 0

    for c in range(n_classes):
        yc = y_true[:, c]
        pc = probs_eval[:, c]
        pred_c = preds_eval[:, c]
        pred_c_clean = preds_clean[:, c]

        # Discrimination
        if len(np.unique(yc)) > 1:
            auc = float(roc_auc_score(yc, pc))
            ap = float(average_precision_score(yc, pc))
            class_aucs.append(auc)
            class_aps.append(ap)
        else:
            auc, ap = np.nan, np.nan

        f1 = float(f1_score(yc, pred_c, zero_division=0))
        class_f1s.append(f1)

        # Confusion Matrix elements
        pos_mask = (yc == 1)
        neg_mask = (yc == 0)
        n_pos = int(np.sum(pos_mask))
        n_neg = int(np.sum(neg_mask))

        tp = int(np.sum((pred_c == 1) & pos_mask))
        fn = int(np.sum((pred_c == 0) & pos_mask))
        tn = int(np.sum((pred_c == 0) & neg_mask))
        fp = int(np.sum((pred_c == 1) & neg_mask))

        sens = tp / n_pos if n_pos > 0 else np.nan
        spec = tn / n_neg if n_neg > 0 else np.nan
        fnr = fn / n_pos if n_pos > 0 else np.nan
        fpr = fp / n_neg if n_neg > 0 else np.nan

        if not np.isnan(sens): class_sens.append(sens)
        if not np.isnan(spec): class_specs.append(spec)
        if not np.isnan(fnr): class_fnrs.append(fnr)
        if not np.isnan(fpr): class_fprs.append(fpr)

        # Directional transitions
        tp_to_fn = int(np.sum((pred_c_clean == 1) & (pred_c == 0) & pos_mask))
        tn_to_fp = int(np.sum((pred_c_clean == 0) & (pred_c == 1) & neg_mask))
        flips = int(np.sum(pred_c_clean != pred_c))

        total_tp_to_fn += tp_to_fn
        total_tn_to_fp += tn_to_fp
        total_flips += flips

        per_class[LABEL_COLS[c]] = {
            "n_positive": n_pos,
            "n_negative": n_neg,
            "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
            "pr_auc": round(ap, 4) if not np.isnan(ap) else None,
            "f1": round(f1, 4),
            "sensitivity": round(sens, 4) if not np.isnan(sens) else None,
            "specificity": round(spec, 4) if not np.isnan(spec) else None,
            "fnr": round(fnr, 4) if not np.isnan(fnr) else None,
            "fpr": round(fpr, 4) if not np.isnan(fpr) else None,
            "tp_to_fn_transitions": tp_to_fn,
            "tn_to_fp_transitions": tn_to_fp,
            "prediction_flips": flips
        }

    # Demographics
    demographics = {}

    # 1. Sex Disparity
    if "Sex" in meta_df.columns:
        sexes = meta_df["Sex"].values
        sex_dict = {}
        for s in ["Male", "Female"]:
            s_mask = (sexes == s)
            if np.sum(s_mask) >= 10:
                s_aucs = []
                s_aps = []
                s_f1s = []
                for c in range(n_classes):
                    s_yc = y_true[s_mask, c]
                    s_pc = probs_eval[s_mask, c]
                    s_pred = preds_eval[s_mask, c]
                    if len(np.unique(s_yc)) > 1:
                        s_aucs.append(float(roc_auc_score(s_yc, s_pc)))
                        s_aps.append(float(average_precision_score(s_yc, s_pc)))
                    s_f1s.append(float(f1_score(s_yc, s_pred, zero_division=0)))
                sex_dict[s] = {
                    "n_samples": int(np.sum(s_mask)),
                    "macro_roc_auc": round(float(np.mean(s_aucs)), 4) if s_aucs else None,
                    "macro_pr_auc": round(float(np.mean(s_aps)), 4) if s_aps else None,
                    "macro_f1": round(float(np.mean(s_f1s)), 4)
                }
        if "Male" in sex_dict and "Female" in sex_dict and sex_dict["Male"]["macro_roc_auc"] and sex_dict["Female"]["macro_roc_auc"]:
            sex_auc_gap = abs(sex_dict["Male"]["macro_roc_auc"] - sex_dict["Female"]["macro_roc_auc"])
        else:
            sex_auc_gap = None
        demographics["Sex"] = {
            "subgroups": sex_dict,
            "auc_gap": round(sex_auc_gap, 4) if sex_auc_gap is not None else None
        }

    # 2. Age Disparity
    if "age_bin" in meta_df.columns:
        age_bins = meta_df["age_bin"].values
        age_dict = {}
        age_aucs = []
        for b in ["<40", "41-60", "61-75", ">75"]:
            b_mask = (age_bins == b)
            if np.sum(b_mask) >= 10:
                b_auc_list = []
                b_ap_list = []
                b_f1_list = []
                for c in range(n_classes):
                    b_yc = y_true[b_mask, c]
                    b_pc = probs_eval[b_mask, c]
                    b_pred = preds_eval[b_mask, c]
                    if len(np.unique(b_yc)) > 1:
                        b_auc_list.append(float(roc_auc_score(b_yc, b_pc)))
                        b_ap_list.append(float(average_precision_score(b_yc, b_pc)))
                    b_f1_list.append(float(f1_score(b_yc, b_pred, zero_division=0)))
                m_auc = float(np.mean(b_auc_list)) if b_auc_list else None
                age_dict[b] = {
                    "n_samples": int(np.sum(b_mask)),
                    "macro_roc_auc": round(m_auc, 4) if m_auc else None,
                    "macro_pr_auc": round(float(np.mean(b_ap_list)), 4) if b_ap_list else None,
                    "macro_f1": round(float(np.mean(b_f1_list)), 4)
                }
                if m_auc is not None:
                    age_aucs.append(m_auc)
        if len(age_aucs) > 1:
            age_auc_gap = max(age_aucs) - min(age_aucs)
        else:
            age_auc_gap = None
        demographics["Age"] = {
            "subgroups": age_dict,
            "auc_gap": round(age_auc_gap, 4) if age_auc_gap is not None else None
        }

    return {
        "macro_roc_auc": round(float(np.mean(class_aucs)), 4) if class_aucs else None,
        "macro_pr_auc": round(float(np.mean(class_aps)), 4) if class_aps else None,
        "macro_f1": round(float(np.mean(class_f1s)), 4),
        "macro_sensitivity": round(float(np.mean(class_sens)), 4) if class_sens else None,
        "macro_specificity": round(float(np.mean(class_specs)), 4) if class_specs else None,
        "macro_fnr": round(float(np.mean(class_fnrs)), 4) if class_fnrs else None,
        "macro_fpr": round(float(np.mean(class_fprs)), 4) if class_fprs else None,
        "positive_prediction_rate": round(float(np.mean(preds_eval)), 4),
        "total_prediction_flips": total_flips,
        "total_tp_to_fn_transitions": total_tp_to_fn,
        "total_tn_to_fp_transitions": total_tn_to_fp,
        "per_class": per_class,
        "demographics": demographics
    }


# ---------------------------------------------------------------------------
# Evaluation Routine
# ---------------------------------------------------------------------------
def run_evaluation():
    print("=" * 78)
    print("FARMUR-CXR: STAGE B4 SEED 42 ADVERSARIAL EVALUATION")
    print("=" * 78)
    print(f"Platform:            macOS Apple Silicon (M1 CPU)")
    print(f"Backbone:            {BACKBONE_PATH}")
    print(f"B4 Checkpoint:       {B4_CKPT_PATH}")
    print(f"Evaluation Cohort:   {B3_COHORT_CSV}")
    print(f"Attacks:             Clean, FGSM (eps=4/255), PGD-10 (eps=4/255, alpha=1/255)")
    print(f"Primary Threshold:   {PRIMARY_THRESHOLD}")
    print("-" * 78)

    assert os.path.exists(B4_CKPT_PATH), f"FATAL: B4 Checkpoint missing: {B4_CKPT_PATH}"
    ckpt_hash = compute_sha256(B4_CKPT_PATH)
    print(f"[Checkpoint] Verified B4 Checkpoint SHA256: {ckpt_hash}")

    # Load Cohort
    cohort_df = pd.read_csv(B3_COHORT_CSV)
    n_samples = len(cohort_df)
    n_batches = int(np.ceil(n_samples / BATCH_SIZE))
    y_true = cohort_df[LABEL_COLS].values.astype(np.float32)
    print(f"[Cohort] Loaded {n_samples} images across {cohort_df['patient_id'].nunique()} patients ({n_batches} batches).")

    # Load Model
    print(f"[Model] Loading DenseNet-121 backbone from: {BACKBONE_PATH}")
    model = keras.models.load_model(BACKBONE_PATH, compile=False)
    dense_layer = model.get_layer("dense")

    with h5py.File(B4_CKPT_PATH, "r") as f:
        W = f["layers/dense/vars/0"][:]
        b = f["layers/dense/vars/1"][:]
    dense_layer.set_weights([W, b])
    print(f"[Model] Restored B4 weights: W norm = {np.linalg.norm(W):.4f}, b = {b}")

    # Pre-generate frozen initial noise for PGD-10 deterministically matching B3
    noise_all = np.zeros((n_samples, 224, 224, 3), dtype=np.float32)
    for i in range(n_samples):
        rng_i = np.random.RandomState(42000 + i)
        noise_all[i] = rng_i.uniform(-EPS_VAL, EPS_VAL, size=(224, 224, 3)).astype(np.float32)

    # Graph functions
    @tf.function
    def forward_fn(x):
        return model(x, training=False)

    @tf.function
    def fgsm_eval_fn(x, y, eps):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            logits_clean = model(x, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_clean))
        grad = tape.gradient(loss, x)
        x_adv = tf.clip_by_value(x + eps * tf.sign(grad), 0.0, 1.0)
        logits_adv = model(x_adv, training=False)
        loss_adv = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_adv))
        return logits_clean, logits_adv, loss, loss_adv

    @tf.function
    def pgd_step(x_adv, x_orig, y, eps, alpha):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            logits = model(x_adv, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - eps, x_orig + eps)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(ALPHA_VAL, dtype=tf.float32)

    raw_save_path = os.path.join(OUTPUT_DIR, "raw_b4_seed42.npz")
    clean_logits_all = np.zeros((n_samples, 5), dtype=np.float32)
    fgsm_logits_all = np.zeros((n_samples, 5), dtype=np.float32)
    pgd_logits_all = np.zeros((n_samples, 5), dtype=np.float32)
    clean_loss_all = []
    fgsm_loss_all = []
    pgd_loss_all = []

    print("\n" + "=" * 78)
    print("EXECUTING B4 ADVERSARIAL EVALUATION ACROSS 126 BATCHES")
    print("=" * 78)

    t0_eval = time.perf_counter()

    for b in range(n_batches):
        b_start = b * BATCH_SIZE
        b_end = min((b + 1) * BATCH_SIZE, n_samples)
        b_paths = cohort_df["Path"].iloc[b_start:b_end].tolist()
        xb_np = load_image_batch(b_paths, DATA_DIR)
        yb_np = y_true[b_start:b_end]

        xb = tf.constant(xb_np, dtype=tf.float32)
        yb = tf.constant(yb_np, dtype=tf.float32)
        nb = tf.constant(noise_all[b_start:b_end], dtype=tf.float32)

        t0_b = time.perf_counter()

        # 1. Clean & FGSM
        lc, la_fgsm, loss_c, loss_fgsm = fgsm_eval_fn(xb, yb, eps_tf)
        clean_logits_all[b_start:b_end] = lc.numpy()
        fgsm_logits_all[b_start:b_end] = la_fgsm.numpy()
        clean_loss_all.append(float(loss_c.numpy()))
        fgsm_loss_all.append(float(loss_fgsm.numpy()))

        # 2. PGD-10 (Random start)
        x_adv = tf.clip_by_value(xb + nb, 0.0, 1.0)
        for _ in range(PGD_STEPS):
            x_adv = pgd_step(x_adv, xb, yb, eps_tf, alpha_tf)
        la_pgd = forward_fn(x_adv)
        loss_pgd = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=la_pgd))
        pgd_logits_all[b_start:b_end] = la_pgd.numpy()
        pgd_loss_all.append(float(loss_pgd.numpy()))

        dt_b = time.perf_counter() - t0_b
        throughput_b = (b_end - b_start) / dt_b

        # Periodic checkpointing
        if (b + 1) % 10 == 0 or (b + 1) == n_batches:
            print(f"  Batch {b+1:03d}/{n_batches:03d} ({b_end:04d}/{n_samples}) | {dt_b:.2f} s/batch ({throughput_b:5.2f} img/s) | PGD Loss: {float(loss_pgd.numpy()):.4f} | RSS: {get_peak_memory_mb():.1f} MB")

    total_eval_sec = time.perf_counter() - t0_eval
    print(f"\n[Completed] Evaluation finished in {total_eval_sec:.1f} s ({total_eval_sec/60.0:.2f} min).")

    # Probabilities
    clean_probs = 1.0 / (1.0 + np.exp(-clean_logits_all))
    fgsm_probs = 1.0 / (1.0 + np.exp(-fgsm_logits_all))
    pgd_probs = 1.0 / (1.0 + np.exp(-pgd_logits_all))

    # Metric computations
    clean_metrics = compute_metrics_for_scores(y_true, clean_probs, clean_probs, cohort_df, PRIMARY_THRESHOLD)
    fgsm_metrics = compute_metrics_for_scores(y_true, clean_probs, fgsm_probs, cohort_df, PRIMARY_THRESHOLD)
    pgd_metrics = compute_metrics_for_scores(y_true, clean_probs, pgd_probs, cohort_df, PRIMARY_THRESHOLD)

    # Sample-weighted vs batch-mean losses
    batch_lens = np.array([min(BATCH_SIZE, n_samples - b * BATCH_SIZE) for b in range(n_batches)])
    clean_bce_sample_weighted = float(np.sum(np.array(clean_loss_all) * batch_lens) / n_samples)
    fgsm_bce_sample_weighted = float(np.sum(np.array(fgsm_loss_all) * batch_lens) / n_samples)
    pgd_bce_sample_weighted = float(np.sum(np.array(pgd_loss_all) * batch_lens) / n_samples)

    clean_metrics["bce_loss_sample_weighted"] = round(clean_bce_sample_weighted, 4)
    fgsm_metrics["bce_loss_sample_weighted"] = round(fgsm_bce_sample_weighted, 4)
    pgd_metrics["bce_loss_sample_weighted"] = round(pgd_bce_sample_weighted, 4)

    # Save Predictions CSV
    preds_df = cohort_df[["Path", "patient_id", "Sex", "Age", "age_bin"]].copy()
    for c, col in enumerate(LABEL_COLS):
        preds_df[f"{col}_true"] = y_true[:, c]
        preds_df[f"{col}_clean_prob"] = clean_probs[:, c]
        preds_df[f"{col}_fgsm_prob"] = fgsm_probs[:, c]
        preds_df[f"{col}_pgd_prob"] = pgd_probs[:, c]
    preds_csv_path = os.path.join(OUTPUT_DIR, "b4_seed42_predictions.csv")
    preds_df.to_csv(preds_csv_path, index=False)
    print(f"[Saved] Predictions -> {preds_csv_path}")

    # Build Result Dict
    b4_result = {
        "metadata": {
            "experiment": "B4_Seed42_Fast_AT_Evaluation",
            "seed": 42,
            "checkpoint": B4_CKPT_PATH,
            "checkpoint_sha256": ckpt_hash,
            "cohort_csv": B3_COHORT_CSV,
            "n_samples": n_samples,
            "n_patients": int(cohort_df["patient_id"].nunique()),
            "primary_threshold": PRIMARY_THRESHOLD,
            "eps": EPS_VAL,
            "alpha": ALPHA_VAL,
            "pgd_steps": PGD_STEPS,
            "evaluation_time_sec": round(total_eval_sec, 2),
            "peak_rss_mb": round(get_peak_memory_mb(), 2)
        },
        "evaluations": {
            "clean": clean_metrics,
            "fgsm": fgsm_metrics,
            "pgd10": pgd_metrics
        }
    }
    metrics_json_path = os.path.join(OUTPUT_DIR, "b4_seed42_metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(b4_result, f, indent=2)
    print(f"[Saved] Metrics -> {metrics_json_path}")

    # Load B2-B Seed 42 Baseline for Direct Comparison
    with open(B2_BASELINE_METRICS_PATH, "r") as f:
        b2_b = json.load(f)

    b2_clean = b2_b["evaluations"]["clean"]
    b2_fgsm = b2_b["evaluations"]["fgsm"]
    b2_pgd = b2_b["evaluations"]["pgd10"]

    comparison = {
        "summary_table": {
            "clean_roc_auc": {"B2_B": b2_clean["macro_roc_auc"], "B4": clean_metrics["macro_roc_auc"], "delta": round(clean_metrics["macro_roc_auc"] - b2_clean["macro_roc_auc"], 4)},
            "fgsm_roc_auc":  {"B2_B": b2_fgsm["macro_roc_auc"],  "B4": fgsm_metrics["macro_roc_auc"],  "delta": round(fgsm_metrics["macro_roc_auc"] - b2_fgsm["macro_roc_auc"], 4)},
            "pgd10_roc_auc": {"B2_B": b2_pgd["macro_roc_auc"],   "B4": pgd_metrics["macro_roc_auc"],   "delta": round(pgd_metrics["macro_roc_auc"] - b2_pgd["macro_roc_auc"], 4)},
            "clean_pr_auc":  {"B2_B": b2_clean["macro_pr_auc"],  "B4": clean_metrics["macro_pr_auc"],  "delta": round(clean_metrics["macro_pr_auc"] - b2_clean["macro_pr_auc"], 4)},
            "fgsm_pr_auc":   {"B2_B": b2_fgsm["macro_pr_auc"],   "B4": fgsm_metrics["macro_pr_auc"],   "delta": round(fgsm_metrics["macro_pr_auc"] - b2_fgsm["macro_pr_auc"], 4)},
            "pgd10_pr_auc":  {"B2_B": b2_pgd["macro_pr_auc"],    "B4": pgd_metrics["macro_pr_auc"],    "delta": round(pgd_metrics["macro_pr_auc"] - b2_pgd["macro_pr_auc"], 4)},
            "clean_pos_pred_rate": {"B2_B": b2_clean["positive_prediction_rate"], "B4": clean_metrics["positive_prediction_rate"], "delta": round(clean_metrics["positive_prediction_rate"] - b2_clean["positive_prediction_rate"], 4)},
            "pgd10_pos_pred_rate": {"B2_B": b2_pgd["positive_prediction_rate"],   "B4": pgd_metrics["positive_prediction_rate"],   "delta": round(pgd_metrics["positive_prediction_rate"] - b2_pgd["positive_prediction_rate"], 4)},
            "clean_sex_auc_gap":   {"B2_B": b2_clean["demographics"]["Sex"]["auc_gap"], "B4": clean_metrics["demographics"]["Sex"]["auc_gap"], "delta": round(clean_metrics["demographics"]["Sex"]["auc_gap"] - b2_clean["demographics"]["Sex"]["auc_gap"], 4)},
            "pgd10_sex_auc_gap":   {"B2_B": b2_pgd["demographics"]["Sex"]["auc_gap"],   "B4": pgd_metrics["demographics"]["Sex"]["auc_gap"],   "delta": round(pgd_metrics["demographics"]["Sex"]["auc_gap"] - b2_pgd["demographics"]["Sex"]["auc_gap"], 4)}
        },
        "per_class_pgd10_auc": {
            col: {
                "B2_B": b2_pgd["per_class"][col]["roc_auc"],
                "B4": pgd_metrics["per_class"][col]["roc_auc"],
                "delta": round(pgd_metrics["per_class"][col]["roc_auc"] - b2_pgd["per_class"][col]["roc_auc"], 4) if (pgd_metrics["per_class"][col]["roc_auc"] and b2_pgd["per_class"][col]["roc_auc"]) else None
            } for col in LABEL_COLS
        }
    }
    comp_json_path = os.path.join(OUTPUT_DIR, "b4_seed42_comparison.json")
    with open(comp_json_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"[Saved] Baseline Comparison -> {comp_json_path}")

    # Print Summary Table
    print("\n" + "=" * 78)
    print("FARMUR-CXR: STAGE B4 VS B2-B (SEED 42) COMPARISON SUMMARY")
    print("=" * 78)
    print(f"{'Metric':<25} | {'B2-B (Baseline)':<16} | {'B4 (Fast-AT)':<16} | {'Delta':<10}")
    print("-" * 78)
    for m, vals in comparison["summary_table"].items():
        v_b2 = f"{vals['B2_B']:.4f}" if vals['B2_B'] is not None else "N/A"
        v_b4 = f"{vals['B4']:.4f}" if vals['B4'] is not None else "N/A"
        v_d  = f"{vals['delta']:+.4f}" if vals['delta'] is not None else "N/A"
        print(f"{m:<25} | {v_b2:<16} | {v_b4:<16} | {v_d:<10}")
    print("=" * 78)


if __name__ == "__main__":
    run_evaluation()
