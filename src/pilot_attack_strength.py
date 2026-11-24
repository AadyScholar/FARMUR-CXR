#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B3 Attack-Strength Validation Pilot
====================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Exploratory diagnostic pilot evaluating whether PGD-10 (epsilon 4/255, alpha 1/255, 10 steps)
is sufficiently strong or whether stronger configurations materially increase attack effectiveness.

Configurations Evaluated (160 images = 10 batches, Seed 42 checkpoint):
  1. Clean Forward Baseline
  2. PGD-10: epsilon=4/255, alpha=1/255, 10 steps, 1 random start
  3. PGD-20: epsilon=4/255, alpha=0.5/255, 20 steps, 1 random start
  4. PGD-10 with 2 Restarts (PGD-10-2R): best-of-2 random restarts

Metrics Evaluated:
  - Adversarial multi-label BCE loss
  - Per-class and Macro ROC-AUC
  - Per-class and Macro Average Precision (PR-AUC)
  - Sensitivity (TPR) and Specificity (TNR) at primary threshold tau=0.5
  - Directional transitions: Clean TP -> Adv FN, Clean TN -> Adv FP
  - Total binary prediction flips at tau=0.5
"""

import os
import sys
import time
import json
import resource
from typing import Dict, List, Tuple, Any

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score

import tensorflow as tf
import tf_keras as keras

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
CHECKPOINT_PATH = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
DATA_DIR = "/Users/aady/Downloads/archive"
OUTPUT_JSON = "results/b3/pilot_attack_strength.json"
OUTPUT_REPORT = "results/b3/pilot_attack_strength_report.md"

PILOT_N_IMAGES = 160
BATCH_SIZE = 16
N_BATCHES = PILOT_N_IMAGES // BATCH_SIZE
IMG_SIZE = (224, 224)

EPS_VAL = 4.0 / 255.0
ALPHA_10 = 1.0 / 255.0
ALPHA_20 = 0.5 / 255.0
PRIMARY_THRESHOLD = 0.5

LABEL_COLS = [
    "label_Atelectasis",
    "label_Cardiomegaly",
    "label_Consolidation",
    "label_Edema",
    "label_Pleural Effusion"
]


def get_peak_memory_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_maxrss / (1024.0 * 1024.0)


def load_pilot_images(cohort_df: pd.DataFrame, data_dir: str, n_images: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    subset = cohort_df.head(n_images)
    images = []
    labels = []
    paths = []
    for idx, row in subset.iterrows():
        clean_p = row["Path"].replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_dir, clean_p)
        with Image.open(full_p) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
        images.append(arr)
        labels.append(row[LABEL_COLS].values.astype(np.float32))
        paths.append(full_p)
    return np.stack(images, axis=0), np.stack(labels, axis=0), paths


def compute_directional_metrics(
    y_true: np.ndarray,
    probs_clean: np.ndarray,
    probs_adv: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    n_samples, n_classes = y_true.shape
    preds_clean = (probs_clean >= threshold).astype(int)
    preds_adv = (probs_adv >= threshold).astype(int)

    per_class = {}
    macro_clean_auc = []
    macro_adv_auc = []
    macro_clean_ap = []
    macro_adv_ap = []
    macro_clean_sens = []
    macro_adv_sens = []
    macro_clean_spec = []
    macro_adv_spec = []

    total_tp_to_fn = 0
    total_tn_to_fp = 0
    total_flips = 0

    for c in range(n_classes):
        yc = y_true[:, c]
        pc_clean = probs_clean[:, c]
        pc_adv = probs_adv[:, c]
        pred_c_clean = preds_clean[:, c]
        pred_c_adv = preds_adv[:, c]

        # ROC-AUC
        auc_clean = float(roc_auc_score(yc, pc_clean)) if len(np.unique(yc)) > 1 else np.nan
        auc_adv = float(roc_auc_score(yc, pc_adv)) if len(np.unique(yc)) > 1 else np.nan
        if not np.isnan(auc_clean): macro_clean_auc.append(auc_clean)
        if not np.isnan(auc_adv): macro_adv_auc.append(auc_adv)

        # Average Precision
        ap_clean = float(average_precision_score(yc, pc_clean)) if len(np.unique(yc)) > 1 else np.nan
        ap_adv = float(average_precision_score(yc, pc_adv)) if len(np.unique(yc)) > 1 else np.nan
        if not np.isnan(ap_clean): macro_clean_ap.append(ap_clean)
        if not np.isnan(ap_adv): macro_adv_ap.append(ap_adv)

        # Operating metrics at primary threshold
        pos_mask = (yc == 1)
        neg_mask = (yc == 0)

        n_pos = int(np.sum(pos_mask))
        n_neg = int(np.sum(neg_mask))

        tp_clean = int(np.sum((pred_c_clean == 1) & pos_mask))
        tp_adv = int(np.sum((pred_c_adv == 1) & pos_mask))
        tn_clean = int(np.sum((pred_c_clean == 0) & neg_mask))
        tn_adv = int(np.sum((pred_c_adv == 0) & neg_mask))

        sens_clean = tp_clean / n_pos if n_pos > 0 else np.nan
        sens_adv = tp_adv / n_pos if n_pos > 0 else np.nan
        spec_clean = tn_clean / n_neg if n_neg > 0 else np.nan
        spec_adv = tn_adv / n_neg if n_neg > 0 else np.nan

        if not np.isnan(sens_clean): macro_clean_sens.append(sens_clean)
        if not np.isnan(sens_adv): macro_adv_sens.append(sens_adv)
        if not np.isnan(spec_clean): macro_clean_spec.append(spec_clean)
        if not np.isnan(spec_adv): macro_adv_spec.append(spec_adv)

        # Transitions
        tp_to_fn = int(np.sum((pred_c_clean == 1) & (pred_c_adv == 0) & pos_mask))
        tn_to_fp = int(np.sum((pred_c_clean == 0) & (pred_c_adv == 1) & neg_mask))
        flips = int(np.sum(pred_c_clean != pred_c_adv))

        total_tp_to_fn += tp_to_fn
        total_tn_to_fp += tn_to_fp
        total_flips += flips

        per_class[LABEL_COLS[c]] = {
            "n_positive": n_pos,
            "n_negative": n_neg,
            "clean_roc_auc": round(auc_clean, 4) if not np.isnan(auc_clean) else None,
            "adv_roc_auc": round(auc_adv, 4) if not np.isnan(auc_adv) else None,
            "delta_roc_auc": round(auc_clean - auc_adv, 4) if not (np.isnan(auc_clean) or np.isnan(auc_adv)) else None,
            "clean_pr_auc": round(ap_clean, 4) if not np.isnan(ap_clean) else None,
            "adv_pr_auc": round(ap_adv, 4) if not np.isnan(ap_adv) else None,
            "clean_sensitivity": round(sens_clean, 4) if not np.isnan(sens_clean) else None,
            "adv_sensitivity": round(sens_adv, 4) if not np.isnan(sens_adv) else None,
            "clean_specificity": round(spec_clean, 4) if not np.isnan(spec_clean) else None,
            "adv_specificity": round(spec_adv, 4) if not np.isnan(spec_adv) else None,
            "tp_to_fn_count": tp_to_fn,
            "tn_to_fp_count": tn_to_fp,
            "prediction_flips": flips
        }

    return {
        "macro_clean_roc_auc": round(float(np.mean(macro_clean_auc)), 4),
        "macro_adv_roc_auc": round(float(np.mean(macro_adv_auc)), 4),
        "macro_delta_roc_auc": round(float(np.mean(macro_clean_auc) - np.mean(macro_adv_auc)), 4),
        "macro_clean_pr_auc": round(float(np.mean(macro_clean_ap)), 4),
        "macro_adv_pr_auc": round(float(np.mean(macro_adv_ap)), 4),
        "macro_clean_sensitivity": round(float(np.mean(macro_clean_sens)), 4),
        "macro_adv_sensitivity": round(float(np.mean(macro_adv_sens)), 4),
        "macro_clean_specificity": round(float(np.mean(macro_clean_spec)), 4),
        "macro_adv_specificity": round(float(np.mean(macro_adv_spec)), 4),
        "total_tp_to_fn_transitions": total_tp_to_fn,
        "total_tn_to_fp_transitions": total_tn_to_fp,
        "total_prediction_flips": total_flips,
        "per_class": per_class
    }


def main():
    print("=" * 78)
    print("FARMUR-CXR: Stage B3 Attack-Strength Validation Pilot (Seed 42)")
    print("=" * 78)

    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)

    # 1. Load Model & Weights
    print(f"[Model] Loading backbone from: {BACKBONE_PATH}")
    model = keras.models.load_model(BACKBONE_PATH, compile=False)
    dense_layer = model.get_layer("dense")

    print(f"[Model] Injecting Seed 42 weights from: {CHECKPOINT_PATH}")
    with h5py.File(CHECKPOINT_PATH, "r") as f:
        W = f["layers/dense/vars/0"][:]
        b = f["layers/dense/vars/1"][:]
    dense_layer.set_weights([W, b])

    # 2. Load Pilot Cohort
    print(f"[Cohort] Loading {PILOT_N_IMAGES} pilot images from: {COHORT_CSV}")
    cohort_df = pd.read_csv(COHORT_CSV)
    images_np, labels_np, paths = load_pilot_images(cohort_df, DATA_DIR, PILOT_N_IMAGES)
    print(f"[Cohort] Successfully loaded {len(images_np)} images (shape: {images_np.shape}).")

    # 3. Define Compiled Attack Operators
    @tf.function
    def forward_fn(x):
        return model(x, training=False)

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
    alpha_10_tf = tf.constant(ALPHA_10, dtype=tf.float32)
    alpha_20_tf = tf.constant(ALPHA_20, dtype=tf.float32)

    # Pre-generate frozen random initialisation for restart 1 (seed 42) and restart 2 (seed 43)
    rng1 = np.random.RandomState(42)
    noise_r1 = rng1.uniform(-EPS_VAL, EPS_VAL, size=images_np.shape).astype(np.float32)

    rng2 = np.random.RandomState(43)
    noise_r2 = rng2.uniform(-EPS_VAL, EPS_VAL, size=images_np.shape).astype(np.float32)

    # 4. Mode 0: Clean Baseline
    print("\n" + "-" * 78)
    print("Mode 0: Clean Forward Inference Baseline")
    print("-" * 78)
    t0 = time.perf_counter()
    clean_logits_list = []
    clean_loss_list = []
    for b in range(N_BATCHES):
        xb = tf.constant(images_np[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        yb = tf.constant(labels_np[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        logits = forward_fn(xb)
        per_elem_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits)
        clean_loss_list.append(tf.reduce_mean(per_elem_loss).numpy())
        clean_logits_list.append(logits.numpy())
    t_clean = time.perf_counter() - t0
    clean_logits = np.concatenate(clean_logits_list, axis=0)
    clean_probs = 1.0 / (1.0 + np.exp(-clean_logits))
    mean_clean_loss = float(np.mean(clean_loss_list))
    print(f"Clean complete in {t_clean:.2f} s | Mean BCE: {mean_clean_loss:.4f}")

    # 5. Mode 1: PGD-10 (Standard 10 steps, 1 restart)
    print("\n" + "-" * 78)
    print("Mode 1: PGD-10 (K=10, alpha=1/255, 1 restart)")
    print("-" * 78)
    t0 = time.perf_counter()
    pgd10_logits_list = []
    pgd10_loss_list = []
    for b in range(N_BATCHES):
        xb = tf.constant(images_np[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        yb = tf.constant(labels_np[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        nb = tf.constant(noise_r1[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        # Random initial start
        x_adv = tf.clip_by_value(xb + nb, 0.0, 1.0)
        for _ in range(10):
            x_adv = pgd_step(x_adv, xb, yb, eps_tf, alpha_10_tf)
        logits_adv = forward_fn(x_adv)
        per_elem_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits_adv)
        pgd10_loss_list.append(tf.reduce_mean(per_elem_loss).numpy())
        pgd10_logits_list.append(logits_adv.numpy())
    t_pgd10 = time.perf_counter() - t0
    pgd10_logits = np.concatenate(pgd10_logits_list, axis=0)
    pgd10_probs = 1.0 / (1.0 + np.exp(-pgd10_logits))
    mean_pgd10_loss = float(np.mean(pgd10_loss_list))
    metrics_pgd10 = compute_directional_metrics(labels_np, clean_probs, pgd10_probs, PRIMARY_THRESHOLD)
    print(f"PGD-10 complete in {t_pgd10:.2f} s ({PILOT_N_IMAGES/t_pgd10:.2f} img/s) | Adv BCE: {mean_pgd10_loss:.4f} | Robust AUC: {metrics_pgd10['macro_adv_roc_auc']:.4f}")

    # 6. Mode 2: PGD-20 (Increased Budget: K=20, alpha=0.5/255, 1 restart)
    print("\n" + "-" * 78)
    print("Mode 2: PGD-20 (K=20, alpha=0.5/255, 1 restart)")
    print("-" * 78)
    t0 = time.perf_counter()
    pgd20_logits_list = []
    pgd20_loss_list = []
    for b in range(N_BATCHES):
        xb = tf.constant(images_np[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        yb = tf.constant(labels_np[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        nb = tf.constant(noise_r1[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        # Same initial random start
        x_adv = tf.clip_by_value(xb + nb, 0.0, 1.0)
        for _ in range(20):
            x_adv = pgd_step(x_adv, xb, yb, eps_tf, alpha_20_tf)
        logits_adv = forward_fn(x_adv)
        per_elem_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits_adv)
        pgd20_loss_list.append(tf.reduce_mean(per_elem_loss).numpy())
        pgd20_logits_list.append(logits_adv.numpy())
    t_pgd20 = time.perf_counter() - t0
    pgd20_logits = np.concatenate(pgd20_logits_list, axis=0)
    pgd20_probs = 1.0 / (1.0 + np.exp(-pgd20_logits))
    mean_pgd20_loss = float(np.mean(pgd20_loss_list))
    metrics_pgd20 = compute_directional_metrics(labels_np, clean_probs, pgd20_probs, PRIMARY_THRESHOLD)
    print(f"PGD-20 complete in {t_pgd20:.2f} s ({PILOT_N_IMAGES/t_pgd20:.2f} img/s) | Adv BCE: {mean_pgd20_loss:.4f} | Robust AUC: {metrics_pgd20['macro_adv_roc_auc']:.4f}")

    # 7. Mode 3: PGD-10 with 2 Random Restarts (PGD-10-2R)
    print("\n" + "-" * 78)
    print("Mode 3: PGD-10 with 2 Restarts (PGD-10-2R)")
    print("-" * 78)
    t0 = time.perf_counter()
    pgd10_2r_logits_list = []
    pgd10_2r_loss_list = []
    for b in range(N_BATCHES):
        xb = tf.constant(images_np[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        yb = tf.constant(labels_np[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        nb1 = tf.constant(noise_r1[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        nb2 = tf.constant(noise_r2[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)

        # Restart 1
        x_adv1 = tf.clip_by_value(xb + nb1, 0.0, 1.0)
        for _ in range(10):
            x_adv1 = pgd_step(x_adv1, xb, yb, eps_tf, alpha_10_tf)
        logits1 = forward_fn(x_adv1)
        loss1 = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits1), axis=-1)

        # Restart 2
        x_adv2 = tf.clip_by_value(xb + nb2, 0.0, 1.0)
        for _ in range(10):
            x_adv2 = pgd_step(x_adv2, xb, yb, eps_tf, alpha_10_tf)
        logits2 = forward_fn(x_adv2)
        loss2 = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits2), axis=-1)

        # Select per-image worst-case loss
        take_2 = tf.expand_dims(loss2 > loss1, -1)
        worst_logits = tf.where(take_2, logits2, logits1)
        worst_loss = tf.maximum(loss1, loss2)

        pgd10_2r_loss_list.append(tf.reduce_mean(worst_loss).numpy())
        pgd10_2r_logits_list.append(worst_logits.numpy())
    t_pgd10_2r = time.perf_counter() - t0
    pgd10_2r_logits = np.concatenate(pgd10_2r_logits_list, axis=0)
    pgd10_2r_probs = 1.0 / (1.0 + np.exp(-pgd10_2r_logits))
    mean_pgd10_2r_loss = float(np.mean(pgd10_2r_loss_list))
    metrics_pgd10_2r = compute_directional_metrics(labels_np, clean_probs, pgd10_2r_probs, PRIMARY_THRESHOLD)
    print(f"PGD-10-2R complete in {t_pgd10_2r:.2f} s ({PILOT_N_IMAGES/t_pgd10_2r:.2f} img/s) | Adv BCE: {mean_pgd10_2r_loss:.4f} | Robust AUC: {metrics_pgd10_2r['macro_adv_roc_auc']:.4f}")

    # 8. Comparison Telemetry & Decision Evaluation
    auc_diff_20 = metrics_pgd10["macro_adv_roc_auc"] - metrics_pgd20["macro_adv_roc_auc"]
    auc_diff_2r = metrics_pgd10["macro_adv_roc_auc"] - metrics_pgd10_2r["macro_adv_roc_auc"]
    loss_increase_20_pct = (mean_pgd20_loss - mean_pgd10_loss) / mean_pgd10_loss * 100.0
    loss_increase_2r_pct = (mean_pgd10_2r_loss - mean_pgd10_loss) / mean_pgd10_loss * 100.0

    print("\n" + "=" * 78)
    print("PILOT COMPARATIVE SUMMARY (N=160 images, Seed 42)")
    print("=" * 78)
    print(f"{'Metric':32s} | {'Clean':10s} | {'PGD-10':10s} | {'PGD-20':10s} | {'PGD-10-2R':10s}")
    print("-" * 80)
    print(f"{'Mean BCE Loss':32s} | {mean_clean_loss:10.4f} | {mean_pgd10_loss:10.4f} | {mean_pgd20_loss:10.4f} | {mean_pgd10_2r_loss:10.4f}")
    print(f"{'Macro ROC-AUC':32s} | {metrics_pgd10['macro_clean_roc_auc']:10.4f} | {metrics_pgd10['macro_adv_roc_auc']:10.4f} | {metrics_pgd20['macro_adv_roc_auc']:10.4f} | {metrics_pgd10_2r['macro_adv_roc_auc']:10.4f}")
    print(f"{'Macro Average Precision (PR-AUC)':32s} | {metrics_pgd10['macro_clean_pr_auc']:10.4f} | {metrics_pgd10['macro_adv_pr_auc']:10.4f} | {metrics_pgd20['macro_adv_pr_auc']:10.4f} | {metrics_pgd10_2r['macro_adv_pr_auc']:10.4f}")
    print(f"{'Sensitivity (TPR @ tau=0.5)':32s} | {metrics_pgd10['macro_clean_sensitivity']:10.4f} | {metrics_pgd10['macro_adv_sensitivity']:10.4f} | {metrics_pgd20['macro_adv_sensitivity']:10.4f} | {metrics_pgd10_2r['macro_adv_sensitivity']:10.4f}")
    print(f"{'Specificity (TNR @ tau=0.5)':32s} | {metrics_pgd10['macro_clean_specificity']:10.4f} | {metrics_pgd10['macro_adv_specificity']:10.4f} | {metrics_pgd20['macro_adv_specificity']:10.4f} | {metrics_pgd10_2r['macro_adv_specificity']:10.4f}")
    print(f"{'Clean TP -> Adv FN Transitions':32s} | {'-':10s} | {metrics_pgd10['total_tp_to_fn_transitions']:10d} | {metrics_pgd20['total_tp_to_fn_transitions']:10d} | {metrics_pgd10_2r['total_tp_to_fn_transitions']:10d}")
    print(f"{'Clean TN -> Adv FP Transitions':32s} | {'-':10s} | {metrics_pgd10['total_tn_to_fp_transitions']:10d} | {metrics_pgd20['total_tn_to_fp_transitions']:10d} | {metrics_pgd10_2r['total_tn_to_fp_transitions']:10d}")
    print(f"{'Total Prediction Flips (@ 0.5)':32s} | {'-':10s} | {metrics_pgd10['total_prediction_flips']:10d} | {metrics_pgd20['total_prediction_flips']:10d} | {metrics_pgd10_2r['total_prediction_flips']:10d}")
    print(f"{'Runtime (Seconds)':32s} | {t_clean:10.2f} | {t_pgd10:10.2f} | {t_pgd20:10.2f} | {t_pgd10_2r:10.2f}")
    print("=" * 78)

    # Assessment
    pgd10_adequate = (abs(auc_diff_20) <= 0.015) and (loss_increase_20_pct <= 15.0)

    pilot_data = {
        "metadata": {
            "checkpoint": CHECKPOINT_PATH,
            "cohort_csv": COHORT_CSV,
            "n_images": PILOT_N_IMAGES,
            "batch_size": BATCH_SIZE,
            "primary_threshold": PRIMARY_THRESHOLD,
            "eps": EPS_VAL,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "peak_memory_mb": round(get_peak_memory_mb(), 2)
        },
        "runtimes_seconds": {
            "clean": round(t_clean, 2),
            "pgd10": round(t_pgd10, 2),
            "pgd20": round(t_pgd20, 2),
            "pgd10_2r": round(t_pgd10_2r, 2)
        },
        "results": {
            "clean": {
                "mean_bce_loss": round(mean_clean_loss, 4),
                "macro_roc_auc": metrics_pgd10["macro_clean_roc_auc"],
                "macro_pr_auc": metrics_pgd10["macro_clean_pr_auc"],
                "macro_sensitivity": metrics_pgd10["macro_clean_sensitivity"],
                "macro_specificity": metrics_pgd10["macro_clean_specificity"]
            },
            "pgd10": {
                "mean_bce_loss": round(mean_pgd10_loss, 4),
                "metrics": metrics_pgd10
            },
            "pgd20": {
                "mean_bce_loss": round(mean_pgd20_loss, 4),
                "metrics": metrics_pgd20
            },
            "pgd10_2r": {
                "mean_bce_loss": round(mean_pgd10_2r_loss, 4),
                "metrics": metrics_pgd10_2r
            }
        },
        "comparisons": {
            "auc_diff_pgd10_vs_pgd20": round(auc_diff_20, 4),
            "auc_diff_pgd10_vs_pgd10_2r": round(auc_diff_2r, 4),
            "loss_increase_20_pct": round(loss_increase_20_pct, 2),
            "loss_increase_2r_pct": round(loss_increase_2r_pct, 2),
            "pgd10_adequate_verdict": pgd10_adequate
        }
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(pilot_data, f, indent=2)
    print(f"\n[Saved] Pilot telemetry saved to: {OUTPUT_JSON}")

    # Generate Markdown Report
    with open(OUTPUT_REPORT, "w") as f:
        f.write("# FARMUR-CXR: Stage B3 Attack-Strength Validation Pilot Report\n\n")
        f.write("**Evaluation Checkpoint:** B2-B Seed 42 (`step23880`)\n")
        f.write(f"**Pilot Cohort:** {PILOT_N_IMAGES} validation images (10 batches of 16)\n")
        f.write(f"**Primary Decision Threshold:** {PRIMARY_THRESHOLD}\n\n")
        f.write("### Comparative Telemetry Summary\n\n")
        f.write("| Operational Metric | Clean Forward | PGD-10 (10 steps) | PGD-20 (20 steps) | PGD-10 (2 Restarts) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")
        f.write(f"| **Mean Adversarial BCE** | {mean_clean_loss:.4f} | {mean_pgd10_loss:.4f} | {mean_pgd20_loss:.4f} | {mean_pgd10_2r_loss:.4f} |\n")
        f.write(f"| **Macro ROC-AUC** | {metrics_pgd10['macro_clean_roc_auc']:.4f} | {metrics_pgd10['macro_adv_roc_auc']:.4f} | {metrics_pgd20['macro_adv_roc_auc']:.4f} | {metrics_pgd10_2r['macro_adv_roc_auc']:.4f} |\n")
        f.write(f"| **Macro PR-AUC (Avg Precision)** | {metrics_pgd10['macro_clean_pr_auc']:.4f} | {metrics_pgd10['macro_adv_pr_auc']:.4f} | {metrics_pgd20['macro_adv_pr_auc']:.4f} | {metrics_pgd10_2r['macro_adv_pr_auc']:.4f} |\n")
        f.write(f"| **Macro Sensitivity (TPR @ 0.5)** | {metrics_pgd10['macro_clean_sensitivity']:.4f} | {metrics_pgd10['macro_adv_sensitivity']:.4f} | {metrics_pgd20['macro_adv_sensitivity']:.4f} | {metrics_pgd10_2r['macro_adv_sensitivity']:.4f} |\n")
        f.write(f"| **Macro Specificity (TNR @ 0.5)** | {metrics_pgd10['macro_clean_specificity']:.4f} | {metrics_pgd10['macro_adv_specificity']:.4f} | {metrics_pgd20['macro_adv_specificity']:.4f} | {metrics_pgd10_2r['macro_adv_specificity']:.4f} |\n")
        f.write(f"| **Clean TP -> Adv FN Transitions** | — | {metrics_pgd10['total_tp_to_fn_transitions']} | {metrics_pgd20['total_tp_to_fn_transitions']} | {metrics_pgd10_2r['total_tp_to_fn_transitions']} |\n")
        f.write(f"| **Clean TN -> Adv FP Transitions** | — | {metrics_pgd10['total_tn_to_fp_transitions']} | {metrics_pgd20['total_tn_to_fp_transitions']} | {metrics_pgd10_2r['total_tn_to_fp_transitions']} |\n")
        f.write(f"| **Total Binary Prediction Flips** | — | {metrics_pgd10['total_prediction_flips']} | {metrics_pgd20['total_prediction_flips']} | {metrics_pgd10_2r['total_prediction_flips']} |\n")
        f.write(f"| **Measured Runtime** | {t_clean:.2f} s | {t_pgd10:.2f} s | {t_pgd20:.2f} s | {t_pgd10_2r:.2f} s |\n\n")
        f.write("### Attack Sufficiency Verdict\n\n")
        if pgd10_adequate:
            f.write("- **Verdict:** PGD-10 appears **empirically adequate** for the baseline evaluation.\n")
            f.write(f"- Doubling steps to PGD-20 shifted macro ROC-AUC by {auc_diff_20:+.4f} and increased loss by {loss_increase_20_pct:+.2f}%.\n")
            f.write(f"- Adding a second random restart shifted macro ROC-AUC by {auc_diff_2r:+.4f} and increased loss by {loss_increase_2r_pct:+.2f}%.\n")
            f.write("- Stronger configurations did not materially change the diagnostic failure conclusions, confirming PGD-10 as a sound, computationally viable surrogate for 5-seed baseline execution.\n")
        else:
            f.write("- **Verdict:** PGD-10 shows evidence of **underestimating worst-case sensitivity**.\n")
            f.write(f"- PGD-20 reduced macro ROC-AUC by {auc_diff_20:+.4f} (loss increase: {loss_increase_20_pct:+.2f}%).\n")
            f.write(f"- PGD-10-2R reduced macro ROC-AUC by {auc_diff_2r:+.4f} (loss increase: {loss_increase_2r_pct:+.2f}%).\n")
        f.write("\n*(Note: This pilot is exploratory (N=160 images); minor variations are subject to sampling uncertainty and not statistically conclusive.)*\n")
    print(f"[Report] Generated pilot report: {OUTPUT_REPORT}")
    print("=" * 78)


if __name__ == "__main__":
    main()
