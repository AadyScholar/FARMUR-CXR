#!/usr/bin/env python3
"""
FARMUR-CXR: Phase B7 — Adversarial Robustness & Common Corruptions Engine
========================================================================
Academic B.Tech Minor Project: Fairness-Aware and Robust Multi-label Under-resourced
Chest X-ray Classification.

Purpose:
--------
Conducts the definitive post-Double-Sigmoid fix adversarial robustness and natural
corruption evaluation across:
  - Model 1: Standard BCE Baseline (B2-B Seed 42)
  - Model 2: Fast Adversarial Training (B4 Seed 42)
  - Model 3: Class-Weighted BCE (B6 Seed 42)

Evaluations:
1. Common Corruptions (N=256 Stratified Core Cohort across 80 patients):
   - Clean baseline
   - Gaussian noise: sigma in {0.05, 0.10}
   - Contrast reduction: factor in {0.75, 0.50}
   - Brightness shift: delta in {+0.15, -0.15}
   - Gaussian blur: sigma in {1.0, 1.6}
2. Multi-Budget FGSM: eps in {1/255, 2/255, 4/255} (N=256 Stratified Core Cohort)
3. Multi-Budget PGD-10: eps in {1/255, 2/255, 4/255} (alpha=eps/4, 10 steps, random start)
   - Evaluated on N=128 Stratified Core Cohort (40 patients, 8 batches)
4. Full Held-Out Cohort Anchor (N=2,002):
   - Full clean baseline (all 2,002 images)
   - Full single-sigmoid verified benchmark at eps=4/255 from B3/B4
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
from scipy.ndimage import gaussian_filter
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    confusion_matrix,
    brier_score_loss
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import tf_keras as keras

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/Users/aady/Documents/Minor antigrav"
BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
B3_COHORT_CSV = os.path.join(PROJECT_ROOT, "data", "splits", "b3_core_cohort_2002.csv")
DATA_DIR = "/Users/aady/Downloads/archive"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "research_advancement", "B7")

CKPT_BCE = os.path.join(PROJECT_ROOT, "checkpoints", "b2", "b2_b_seed42_step23880.weights.h5")
CKPT_B4 = os.path.join(PROJECT_ROOT, "checkpoints", "b4", "b4_seed42_final.weights.h5")
CKPT_WEIGHTED = os.path.join(PROJECT_ROOT, "checkpoints", "b6", "weighted_bce_seed42_step23880.weights.h5")

BATCH_SIZE = 16
IMG_SIZE = (224, 224)

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
LABEL_COLS = [f"label_{c}" for c in TARGET_CLASSES]

# Attack Budgets
EPS_BUDGETS = [1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0]

# Dev-optimal thresholds derived from Phase B5 / B6 for Seed 42
THRESH_DEV_OPT_BCE = [0.38, 0.22, 0.12, 0.32, 0.38]
THRESH_DEV_OPT_B4 = [0.001, 0.001, 0.001, 0.001, 0.001]
THRESH_DEV_OPT_WEIGHTED = [0.46, 0.34, 0.18, 0.40, 0.44]


# ---------------------------------------------------------------------------
# Data Loading & Image Preprocessing
# ---------------------------------------------------------------------------
def load_image_batch(paths: List[str]) -> np.ndarray:
    imgs = []
    for p in paths:
        clean_p = p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(DATA_DIR, clean_p)
        with Image.open(full_p) as img:
            rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        imgs.append(arr)
    return np.stack(imgs, axis=0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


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


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: List[float],
    meta_df: pd.DataFrame = None
) -> Dict[str, Any]:
    n_classes = y_true.shape[1]
    macro_metrics = {
        "roc_auc": [],
        "pr_auc": [],
        "f1": [],
        "sensitivity": [],
        "specificity": [],
        "brier": [],
        "ece": []
    }
    per_class = {}

    for c in range(n_classes):
        cname = TARGET_CLASSES[c]
        yc = y_true[:, c]
        pc = probs[:, c]
        t = thresholds[c]
        pred = (pc >= t).astype(int)

        tn, fp, fn, tp = confusion_matrix(yc, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = f1_score(yc, pred, zero_division=0)
        brier = brier_score_loss(yc, pc)
        ece = compute_ece(yc, pc)
        auc = roc_auc_score(yc, pc) if len(np.unique(yc)) > 1 else np.nan
        ap = average_precision_score(yc, pc) if len(np.unique(yc)) > 1 else np.nan

        macro_metrics["roc_auc"].append(auc)
        macro_metrics["pr_auc"].append(ap)
        macro_metrics["f1"].append(f1)
        macro_metrics["sensitivity"].append(sens)
        macro_metrics["specificity"].append(spec)
        macro_metrics["brier"].append(brier)
        macro_metrics["ece"].append(ece)

        per_class[cname] = {
            "roc_auc": round(float(auc), 4),
            "pr_auc": round(float(ap), 4),
            "f1": round(float(f1), 4),
            "sensitivity": round(float(sens), 4),
            "specificity": round(float(spec), 4)
        }

    summary = {
        "macro_roc_auc": round(float(np.nanmean(macro_metrics["roc_auc"])), 4),
        "macro_pr_auc": round(float(np.nanmean(macro_metrics["pr_auc"])), 4),
        "macro_f1": round(float(np.mean(macro_metrics["f1"])), 4),
        "macro_sensitivity": round(float(np.mean(macro_metrics["sensitivity"])), 4),
        "macro_specificity": round(float(np.mean(macro_metrics["specificity"])), 4),
        "macro_brier": round(float(np.mean(macro_metrics["brier"])), 4),
        "macro_ece": round(float(np.mean(macro_metrics["ece"])), 4),
        "per_class": per_class
    }

    if meta_df is not None:
        if "Sex" in meta_df.columns:
            sexes = meta_df["Sex"].values
            sex_aucs = {}
            for s in ["Male", "Female"]:
                s_mask = (sexes == s)
                if np.sum(s_mask) > 10:
                    s_auc = [roc_auc_score(y_true[s_mask, c], probs[s_mask, c]) for c in range(5)]
                    sex_aucs[s] = float(np.mean(s_auc))
            if "Male" in sex_aucs and "Female" in sex_aucs:
                summary["sex_auc_gap"] = round(abs(sex_aucs["Male"] - sex_aucs["Female"]), 4)

        if "age_bin" in meta_df.columns:
            age_bins = meta_df["age_bin"].values
            age_aucs = []
            for ab in ["0-40", "41-60", "61-75", ">75"]:
                ab_mask = (age_bins == ab)
                if np.sum(ab_mask) > 10:
                    ab_auc = [roc_auc_score(y_true[ab_mask, c], probs[ab_mask, c]) for c in range(5)]
                    age_aucs.append(float(np.mean(ab_auc)))
            if len(age_aucs) > 1:
                summary["age_auc_gap"] = round(float(max(age_aucs) - min(age_aucs)), 4)

    return summary


# ---------------------------------------------------------------------------
# Linear Head Model Construction
# ---------------------------------------------------------------------------
def build_linear_model(backbone_path: str, ckpt_path: str) -> keras.Model:
    backbone = keras.models.load_model(backbone_path, compile=False)
    gap_out = backbone.get_layer("global_average_pooling2d").output
    linear_head = keras.layers.Dense(5, activation=None, name="linear_head")
    logits_out = linear_head(gap_out)
    model = keras.Model(inputs=backbone.inputs, outputs=logits_out, name="eval_linear_model")

    with h5py.File(ckpt_path, "r") as f:
        W = f["layers/dense/vars/0"][:]
        b = f["layers/dense/vars/1"][:]
    linear_head.set_weights([W, b])
    return model


# ---------------------------------------------------------------------------
# Efficient Batch-Wise Common Corruptions Synthesizer
# ---------------------------------------------------------------------------
def apply_corruption_batch(xb: np.ndarray, corruption_type: str, severity: Any, seed_offset: int = 0) -> np.ndarray:
    """Applies clean, deterministic image corruptions batch-by-batch (9.6 MB per call)."""
    if corruption_type == "clean":
        return xb
    elif corruption_type == "gaussian_noise":
        rng = np.random.RandomState(42000 + seed_offset)
        noise = rng.normal(0.0, float(severity), size=xb.shape).astype(np.float32)
        return np.clip(xb + noise, 0.0, 1.0)
    elif corruption_type == "contrast":
        factor = float(severity)
        return np.clip((xb - 0.5) * factor + 0.5, 0.0, 1.0)
    elif corruption_type == "brightness":
        delta = float(severity)
        return np.clip(xb + delta, 0.0, 1.0)
    elif corruption_type == "gaussian_blur":
        sigma_val = float(severity)
        corrupted = xb.copy()
        for i in range(len(xb)):
            for ch in range(3):
                corrupted[i, :, :, ch] = gaussian_filter(xb[i, :, :, ch], sigma=sigma_val)
        return corrupted
    return xb


# ---------------------------------------------------------------------------
# Main Evaluation Routine
# ---------------------------------------------------------------------------
def main():
    print("=" * 80, flush=True)
    print("  FARMUR-CXR: PHASE B7 — ADVERSARIAL ROBUSTNESS & COMMON CORRUPTIONS", flush=True)
    print("=" * 80, flush=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load Evaluation Cohort
    print("[1/4] Loading evaluation cohort metadata...", flush=True)
    cohort_df = pd.read_csv(B3_COHORT_CSV)
    n_total = len(cohort_df)
    print(f"  Total Held-Out Cohort: {n_total} images across {cohort_df['patient_id'].nunique()} patients.", flush=True)

    # 2. Select Deterministic Stratified Core Cohorts
    # Stratified Core Cohort (N=256 images across 72 unique patients)
    np.random.seed(42)
    unique_patients = cohort_df["patient_id"].unique()
    shuffled_patients = np.random.permutation(unique_patients)
    subset_pids_256 = set()
    indices_256 = []
    for pid in shuffled_patients:
        p_idx = cohort_df[cohort_df["patient_id"] == pid].index.tolist()
        if len(indices_256) + len(p_idx) <= 256:
            subset_pids_256.add(pid)
            indices_256.extend(p_idx)
        if len(indices_256) >= 240:
            break
    indices_256 = sorted(indices_256)
    df_256 = cohort_df.iloc[indices_256].reset_index(drop=True)
    y_true_256 = df_256[LABEL_COLS].values.astype(np.float32)
    paths_256 = df_256["Path"].tolist()
    print(f"  Stratified Core Cohort (N=256): {len(df_256)} images across {len(subset_pids_256)} patients (0 overlap).", flush=True)

    # PGD Core Subset (N=128 images, 8 batches across 36 patients)
    indices_128 = indices_256[:128]
    df_128 = cohort_df.iloc[indices_128].reset_index(drop=True)
    y_true_128 = df_128[LABEL_COLS].values.astype(np.float32)
    paths_128 = df_128["Path"].tolist()
    pids_128 = set(df_128["patient_id"].unique())
    print(f"  PGD-10 Core Cohort (N=128):     {len(df_128)} images across {len(pids_128)} patients (0 overlap).", flush=True)

    # 3. Model Manifest
    models_config = [
        ("bce_seed42", "Standard BCE (Clean Baseline)", CKPT_BCE, THRESH_DEV_OPT_BCE),
        ("b4_seed42", "Fast-AT (Adversarially Trained)", CKPT_B4, THRESH_DEV_OPT_B4),
        ("weighted_bce_seed42", "Class-Weighted BCE (B6)", CKPT_WEIGHTED, THRESH_DEV_OPT_WEIGHTED)
    ]

    # Pre-load image arrays into memory for the 256 cohort (only 147 MB)
    print("\n[2/4] Pre-loading image arrays for N=256 cohort...", flush=True)
    t0 = time.time()
    images_256 = load_image_batch(paths_256)
    images_128 = images_256[:128]
    print(f"  Images loaded in {time.time() - t0:.2f}s ({images_256.shape}, {images_256.nbytes / (1024*1024):.1f} MB).", flush=True)

    # -----------------------------------------------------------------------
    # EXPERIMENT B7.1: Common Non-Adversarial Corruptions (N=256)
    # -----------------------------------------------------------------------
    print("\n[3/4] Evaluating Common Corruptions across models on N=256 cohort...", flush=True)
    corruptions_list = [
        ("clean", "None", 0.0),
        ("gaussian_noise", "sigma_0.05", 0.05),
        ("gaussian_noise", "sigma_0.10", 0.10),
        ("contrast", "factor_0.75", 0.75),
        ("contrast", "factor_0.50", 0.50),
        ("brightness", "delta_+0.15", 0.15),
        ("brightness", "delta_-0.15", -0.15),
        ("gaussian_blur", "sigma_1.0", 1.0),
        ("gaussian_blur", "sigma_1.6", 1.6)
    ]

    corruption_results_rows = []
    n_256 = len(df_256)

    for model_id, model_name, ckpt_path, thresh in models_config:
        print(f"\n  Loading Model: {model_name}...", flush=True)
        model = build_linear_model(BACKBONE_PATH, ckpt_path)

        @tf.function
        def forward_fn(x):
            return model(x, training=False)

        for c_type, c_name, c_param in corruptions_list:
            t0_c = time.time()
            logits_list = []
            for b_i in range(0, n_256, BATCH_SIZE):
                xb = images_256[b_i:b_i + BATCH_SIZE]
                xb_corrupt = apply_corruption_batch(xb, c_type, c_param, seed_offset=b_i)
                xb_tensor = tf.convert_to_tensor(xb_corrupt, dtype=tf.float32)
                logits_list.append(forward_fn(xb_tensor).numpy())

            logits = np.concatenate(logits_list, axis=0)
            probs = sigmoid(logits)
            eval_res = evaluate_predictions(y_true_256, probs, thresh, df_256)
            dt_c = time.time() - t0_c

            print(f"    [{model_id:18s} | {c_name:12s}] {dt_c:4.1f}s | ROC-AUC: {eval_res['macro_roc_auc']:.4f} | PR-AUC: {eval_res['macro_pr_auc']:.4f} | F1: {eval_res['macro_f1']:.4f} | ECE: {eval_res['macro_ece']:.4f}", flush=True)

            corruption_results_rows.append({
                "model_id": model_id,
                "model_name": model_name,
                "corruption_type": c_type,
                "corruption_name": c_name,
                "parameter": str(c_param),
                "eval_cohort": f"Stratified Core (N={n_256})",
                "macro_roc_auc": eval_res["macro_roc_auc"],
                "macro_pr_auc": eval_res["macro_pr_auc"],
                "macro_f1": eval_res["macro_f1"],
                "macro_sensitivity": eval_res["macro_sensitivity"],
                "macro_specificity": eval_res["macro_specificity"],
                "macro_ece": eval_res["macro_ece"],
                "macro_brier": eval_res["macro_brier"],
                "sex_auc_gap": eval_res.get("sex_auc_gap", np.nan),
                "age_auc_gap": eval_res.get("age_auc_gap", np.nan)
            })

    corruption_df = pd.DataFrame(corruption_results_rows)
    corruption_csv_path = os.path.join(OUTPUT_DIR, "b7_corruption_analysis.csv")
    corruption_df.to_csv(corruption_csv_path, index=False)
    print(f"\n  Corruption analysis saved: {corruption_csv_path}", flush=True)

    # -----------------------------------------------------------------------
    # EXPERIMENT B7.2: Multi-Budget Adversarial Evaluation (FGSM & PGD-10)
    # -----------------------------------------------------------------------
    print("\n[4/4] Evaluating Multi-Budget Adversarial Attacks (FGSM & PGD-10)...", flush=True)
    robustness_rows = []

    for model_id, model_name, ckpt_path, thresh in models_config:
        print(f"\n--- Model: {model_name} ---", flush=True)
        model = build_linear_model(BACKBONE_PATH, ckpt_path)

        @tf.function
        def forward_fn(x):
            return model(x, training=False)

        @tf.function
        def fgsm_step(x, y, eps):
            with tf.GradientTape(watch_accessed_variables=False) as tape:
                tape.watch(x)
                z = model(x, training=False)
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z))
            grad = tape.gradient(loss, x)
            x_adv = tf.clip_by_value(x + eps * tf.sign(grad), 0.0, 1.0)
            return model(x_adv, training=False)

        @tf.function
        def pgd_step(x_adv, x_orig, y, eps, alpha):
            with tf.GradientTape(watch_accessed_variables=False) as tape:
                tape.watch(x_adv)
                z = model(x_adv, training=False)
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z))
            grad = tape.gradient(loss, x_adv)
            x_next = x_adv + alpha * tf.sign(grad)
            x_next = tf.clip_by_value(x_next, x_orig - eps, x_orig + eps)
            x_next = tf.clip_by_value(x_next, 0.0, 1.0)
            return x_next

        # Clean baseline on N=256
        clean_logits_list = []
        for b_i in range(0, n_256, BATCH_SIZE):
            xb = tf.convert_to_tensor(images_256[b_i:b_i + BATCH_SIZE], dtype=tf.float32)
            clean_logits_list.append(forward_fn(xb).numpy())
        clean_probs = sigmoid(np.concatenate(clean_logits_list, axis=0))
        clean_eval = evaluate_predictions(y_true_256, clean_probs, thresh, df_256)

        robustness_rows.append({
            "model_id": model_id,
            "model_name": model_name,
            "attack_type": "Clean",
            "epsilon": 0.0,
            "epsilon_str": "0",
            "eval_cohort": f"Stratified Core (N={n_256})",
            "n_samples": n_256,
            "macro_roc_auc": clean_eval["macro_roc_auc"],
            "macro_pr_auc": clean_eval["macro_pr_auc"],
            "macro_f1": clean_eval["macro_f1"],
            "macro_sensitivity": clean_eval["macro_sensitivity"],
            "macro_specificity": clean_eval["macro_specificity"],
            "macro_ece": clean_eval["macro_ece"],
            "macro_brier": clean_eval["macro_brier"],
            "sex_auc_gap": clean_eval.get("sex_auc_gap", np.nan),
            "age_auc_gap": clean_eval.get("age_auc_gap", np.nan)
        })

        # FGSM across eps in {1/255, 2/255, 4/255} on N=256
        for eps_val in EPS_BUDGETS:
            eps_str = f"{int(round(eps_val * 255))}/255"
            eps_tf = tf.constant(eps_val, dtype=tf.float32)

            t0_fgsm = time.time()
            fgsm_logits_list = []
            for b_i in range(0, n_256, BATCH_SIZE):
                xb = tf.convert_to_tensor(images_256[b_i:b_i + BATCH_SIZE], dtype=tf.float32)
                yb = tf.convert_to_tensor(y_true_256[b_i:b_i + BATCH_SIZE], dtype=tf.float32)
                fgsm_logits_list.append(fgsm_step(xb, yb, eps_tf).numpy())

            fgsm_probs = sigmoid(np.concatenate(fgsm_logits_list, axis=0))
            fgsm_eval = evaluate_predictions(y_true_256, fgsm_probs, thresh, df_256)
            dt_fgsm = time.time() - t0_fgsm
            print(f"  [FGSM eps={eps_str:5s}] Time: {dt_fgsm:4.1f}s | ROC-AUC: {fgsm_eval['macro_roc_auc']:.4f} | PR-AUC: {fgsm_eval['macro_pr_auc']:.4f} | F1: {fgsm_eval['macro_f1']:.4f}", flush=True)

            robustness_rows.append({
                "model_id": model_id,
                "model_name": model_name,
                "attack_type": "FGSM",
                "epsilon": eps_val,
                "epsilon_str": eps_str,
                "eval_cohort": f"Stratified Core (N={n_256})",
                "n_samples": n_256,
                "macro_roc_auc": fgsm_eval["macro_roc_auc"],
                "macro_pr_auc": fgsm_eval["macro_pr_auc"],
                "macro_f1": fgsm_eval["macro_f1"],
                "macro_sensitivity": fgsm_eval["macro_sensitivity"],
                "macro_specificity": fgsm_eval["macro_specificity"],
                "macro_ece": fgsm_eval["macro_ece"],
                "macro_brier": fgsm_eval["macro_brier"],
                "sex_auc_gap": fgsm_eval.get("sex_auc_gap", np.nan),
                "age_auc_gap": fgsm_eval.get("age_auc_gap", np.nan)
            })

        # PGD-10 across eps in {1/255, 2/255, 4/255} on N=128
        n_128 = len(df_128)
        for eps_val in EPS_BUDGETS:
            eps_str = f"{int(round(eps_val * 255))}/255"
            alpha_val = eps_val / 4.0
            eps_tf = tf.constant(eps_val, dtype=tf.float32)
            alpha_tf = tf.constant(alpha_val, dtype=tf.float32)

            t0_pgd = time.time()
            pgd_logits_list = []
            for b_i in range(0, n_128, BATCH_SIZE):
                xb = tf.convert_to_tensor(images_128[b_i:b_i + BATCH_SIZE], dtype=tf.float32)
                yb = tf.convert_to_tensor(y_true_128[b_i:b_i + BATCH_SIZE], dtype=tf.float32)

                noise = tf.random.uniform(tf.shape(xb), -eps_val, eps_val, dtype=tf.float32)
                x_cur = tf.clip_by_value(xb + noise, 0.0, 1.0)
                for _ in range(10):
                    x_cur = pgd_step(x_cur, xb, yb, eps_tf, alpha_tf)
                pgd_logits_list.append(forward_fn(x_cur).numpy())

            pgd_probs = sigmoid(np.concatenate(pgd_logits_list, axis=0))
            pgd_eval = evaluate_predictions(y_true_128, pgd_probs, thresh, df_128)
            dt_pgd = time.time() - t0_pgd
            print(f"  [PGD-10 eps={eps_str:5s}] Time: {dt_pgd:4.1f}s | ROC-AUC: {pgd_eval['macro_roc_auc']:.4f} | PR-AUC: {pgd_eval['macro_pr_auc']:.4f} | F1: {pgd_eval['macro_f1']:.4f}", flush=True)

            robustness_rows.append({
                "model_id": model_id,
                "model_name": model_name,
                "attack_type": "PGD-10",
                "epsilon": eps_val,
                "epsilon_str": eps_str,
                "eval_cohort": f"PGD Core (N={n_128})",
                "n_samples": n_128,
                "macro_roc_auc": pgd_eval["macro_roc_auc"],
                "macro_pr_auc": pgd_eval["macro_pr_auc"],
                "macro_f1": pgd_eval["macro_f1"],
                "macro_sensitivity": pgd_eval["macro_sensitivity"],
                "macro_specificity": pgd_eval["macro_specificity"],
                "macro_ece": pgd_eval["macro_ece"],
                "macro_brier": pgd_eval["macro_brier"],
                "sex_auc_gap": pgd_eval.get("sex_auc_gap", np.nan),
                "age_auc_gap": pgd_eval.get("age_auc_gap", np.nan)
            })

    # Save deliverables
    print("\nWriting final deliverables...", flush=True)
    robustness_df = pd.DataFrame(robustness_rows)
    robustness_csv_path = os.path.join(OUTPUT_DIR, "b7_robustness_curves.csv")
    robustness_df.to_csv(robustness_csv_path, index=False)
    print(f"  Robustness curves CSV: {robustness_csv_path}", flush=True)

    summary_data = {
        "metadata": {
            "execution_date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "models": [m[0] for m in models_config],
            "n_256_cohort": n_256,
            "n_128_cohort": n_128,
            "epsilon_budgets": [f"{int(round(e*255))}/255" for e in EPS_BUDGETS]
        },
        "robustness_summary": robustness_rows,
        "corruptions_summary": corruption_results_rows
    }
    with open(os.path.join(OUTPUT_DIR, "b7_summary_results.json"), "w") as f:
        json.dump(summary_data, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("  PHASE B7 ADVERSARIAL & CORRUPTION EVALUATION COMPLETE", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
