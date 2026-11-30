#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2C Five-Seed Adversarial Evaluation Suite
===========================================================
Academic B.Tech Project: Fairness-Aware and Robust Multi-label CXR Classification

Objective:
----------
Executes matched white-box adversarial evaluations across all five seeds (42-46)
on the standardized 500-image deterministic evaluation subset
(data/splits/b3_core_subset_500.csv, N = 500 radiographs, 166 patients).

Attacks:
- FGSM (eps = 4/255, 1 step)
- PGD-10 (eps = 4/255, alpha = 1/255, 10 steps, random initialization)
- Label-conditioned white-box gradient ascent on true model logits

Outputs:
- FIVE_SEED_ADVERSARIAL_RESULTS.csv
- manifests/five_seed_subset_predictions.csv
"""

import os
import sys
import json
import time
import hashlib
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    brier_score_loss
)

import tensorflow as tf
import tf_keras as keras

BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
SUBSET_500_CSV = "data/splits/b3_core_subset_500.csv"
DATA_DIR = "/Users/aady/Downloads/archive"
OUTPUT_DIR = "research_improvements/stage_2c"
MANIFESTS_DIR = os.path.join(OUTPUT_DIR, "manifests")

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
LABEL_COLS = [f"label_{c}" for c in TARGET_CLASSES]
SEEDS = [42, 43, 44, 45, 46]

COMMON_B5_THRESHOLDS = [0.24, 0.12, 0.075, 0.21, 0.345]
UNIV_05_THRESHOLDS = [0.5, 0.5, 0.5, 0.5, 0.5]

EPS_VAL = 4.0 / 255.0       # 0.01568627
ALPHA_VAL = 1.0 / 255.0     # 0.00392157
PGD_STEPS = 10
BATCH_SIZE = 25
IMG_SIZE = (224, 224)

def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def load_image_batch(paths: List[str], data_dir: str) -> np.ndarray:
    batch_imgs = []
    for p in paths:
        clean_p = p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_dir, clean_p)
        with Image.open(full_p) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
        batch_imgs.append(arr)
    return np.stack(batch_imgs, axis=0)

def build_linear_model(ckpt_path: str, name: str):
    base_model = keras.models.load_model(BACKBONE_PATH, compile=False)
    for layer in base_model.layers:
        layer.trainable = False

    gap_output = base_model.get_layer("global_average_pooling2d").output
    linear_head = keras.layers.Dense(5, activation=None, name=f"head_{name}")
    logits = linear_head(gap_output)
    model = keras.models.Model(inputs=base_model.input, outputs=logits, name=name)

    with h5py.File(ckpt_path, "r") as f:
        W = f["layers/dense/vars/0"][:]
        b = f["layers/dense/vars/1"][:]
    linear_head.set_weights([W, b])
    return model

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
        auc = roc_auc_score(yc, pc) if len(np.unique(yc)) > 1 else 0.5
        ap = average_precision_score(yc, pc) if len(np.unique(yc)) > 1 else 0.0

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
    os.makedirs(MANIFESTS_DIR, exist_ok=True)

    print("=" * 78)
    print("FARMUR-CXR: STAGE 2C FIVE-SEED ADVERSARIAL EVALUATION PIPELINE")
    print("=" * 78)

    subset_df = pd.read_csv(SUBSET_500_CSV)
    n_samples = len(subset_df)
    n_patients = subset_df["patient_id"].nunique()
    print(f"[Cohort] Loaded {n_samples} images from {n_patients} patients ({SUBSET_500_CSV}).")

    img_paths = subset_df["Path"].tolist()
    labels = subset_df[LABEL_COLS].values.astype(np.float32)
    n_batches = int(np.ceil(n_samples / BATCH_SIZE))

    # Preload the 500 evaluation images into memory for speed
    print(f"[Preload] Preloading {n_samples} evaluation images into RAM...")
    t0_load = time.time()
    images_uint8 = []
    for p in img_paths:
        clean_p = p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(DATA_DIR, clean_p)
        with Image.open(full_p) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(img_rgb, dtype=np.uint8)
        images_uint8.append(arr)
    eval_imgs_uint8 = np.stack(images_uint8, axis=0)
    print(f"[Preload] Loaded {n_samples} images in {time.time() - t0_load:.1f}s.")

    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(ALPHA_VAL, dtype=tf.float32)

    @tf.function
    def fgsm_attack(model, x, y, eps):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            logits = model(x, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
        grad = tape.gradient(loss, x)
        x_adv = x + eps * tf.sign(grad)
        x_adv = tf.clip_by_value(x_adv, x - eps, x + eps)
        x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)
        return x_adv

    @tf.function
    def pgd10_attack(model, x, y, eps, alpha):
        delta = tf.random.uniform(tf.shape(x), -eps, eps, dtype=tf.float32)
        x_adv = tf.clip_by_value(x + delta, 0.0, 1.0)
        for _ in range(PGD_STEPS):
            with tf.GradientTape(watch_accessed_variables=False) as tape:
                tape.watch(x_adv)
                logits = model(x_adv, training=False)
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
            grad = tape.gradient(loss, x_adv)
            x_adv = x_adv + alpha * tf.sign(grad)
            x_adv = tf.clip_by_value(x_adv, x - eps, x + eps)
            x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)
        return x_adv

    adv_records = []
    manifest_df = subset_df[["cohort_sample_index", "sample_index", "Path", "patient_id", "Sex", "Age", "age_bin"]].copy()

    for seed in SEEDS:
        print(f"\n" + "-" * 60)
        print(f"ADVERSARIAL EVALUATION: SEED {seed}")
        print("-" * 60)

        base_ckpt = f"checkpoints/b2/b2_b_seed{seed}_step23880.weights.h5"
        fastat_ckpt = f"checkpoints/b4_corrected/b4_corrected_seed{seed}_final.weights.h5"

        model_a = build_linear_model(base_ckpt, f"Base_{seed}")
        model_b = build_linear_model(fastat_ckpt, f"FastAT_{seed}")

        preds = {
            "ModelA": {"clean": [], "fgsm": [], "pgd": []},
            "ModelB": {"clean": [], "fgsm": [], "pgd": []}
        }

        t0_seed_eval = time.time()
        for b in range(n_batches):
            s_idx = b * BATCH_SIZE
            e_idx = min(s_idx + BATCH_SIZE, n_samples)
            x_batch = tf.cast(eval_imgs_uint8[s_idx:e_idx], tf.float32) / 255.0
            y_batch = tf.constant(labels[s_idx:e_idx])

            # Model A
            la_clean = model_a(x_batch, training=False)
            preds["ModelA"]["clean"].append(tf.sigmoid(la_clean).numpy())

            xa_fgsm = fgsm_attack(model_a, x_batch, y_batch, eps_tf)
            preds["ModelA"]["fgsm"].append(tf.sigmoid(model_a(xa_fgsm, training=False)).numpy())

            xa_pgd = pgd10_attack(model_a, x_batch, y_batch, eps_tf, alpha_tf)
            preds["ModelA"]["pgd"].append(tf.sigmoid(model_a(xa_pgd, training=False)).numpy())

            # Model B
            lb_clean = model_b(x_batch, training=False)
            preds["ModelB"]["clean"].append(tf.sigmoid(lb_clean).numpy())

            xb_fgsm = fgsm_attack(model_b, x_batch, y_batch, eps_tf)
            preds["ModelB"]["fgsm"].append(tf.sigmoid(model_b(xb_fgsm, training=False)).numpy())

            xb_pgd = pgd10_attack(model_b, x_batch, y_batch, eps_tf, alpha_tf)
            preds["ModelB"]["pgd"].append(tf.sigmoid(model_b(xb_pgd, training=False)).numpy())

        print(f"  Seed {seed} evaluated across 3 conditions in {time.time() - t0_seed_eval:.1f}s.")

        for m in ["ModelA", "ModelB"]:
            for cond in ["clean", "fgsm", "pgd"]:
                preds[m][cond] = np.concatenate(preds[m][cond], axis=0)

        # Record metrics
        for m, m_name in [("ModelA", "B2-B Baseline"), ("ModelB", "Corrected Fast-AT")]:
            for cond in ["clean", "fgsm", "pgd"]:
                p_arr = preds[m][cond]
                res_u = evaluate_metrics(p_arr, labels, UNIV_05_THRESHOLDS)
                res_b = evaluate_metrics(p_arr, labels, COMMON_B5_THRESHOLDS)

                adv_records.append({
                    "seed": seed,
                    "model_id": m,
                    "model_name": m_name,
                    "condition": cond.upper(),
                    "macro_roc_auc": round(res_u["macro_roc_auc"], 4),
                    "macro_pr_auc": round(res_u["macro_pr_auc"], 4),
                    "macro_f1_univ05": round(res_u["macro_f1"], 4),
                    "macro_f1_b5": round(res_b["macro_f1"], 4),
                    "macro_sensitivity_b5": round(res_b["macro_sensitivity"], 4),
                    "macro_specificity_b5": round(res_b["macro_specificity"], 4),
                    "macro_ece": round(res_u["macro_ece"], 4),
                    "macro_brier": round(res_u["macro_brier"], 4)
                })

        # Save manifest sample predictions for Seed 42
        if seed == 42:
            for c_idx, c_name in enumerate(TARGET_CLASSES):
                manifest_df[f"label_{c_name}"] = labels[:, c_idx]
                manifest_df[f"base_clean_{c_name}"] = preds["ModelA"]["clean"][:, c_idx]
                manifest_df[f"base_pgd_{c_name}"] = preds["ModelA"]["pgd"][:, c_idx]
                manifest_df[f"fastat_clean_{c_name}"] = preds["ModelB"]["clean"][:, c_idx]
                manifest_df[f"fastat_pgd_{c_name}"] = preds["ModelB"]["pgd"][:, c_idx]

    df_adv = pd.DataFrame(adv_records)
    csv_path = os.path.join(OUTPUT_DIR, "FIVE_SEED_ADVERSARIAL_RESULTS.csv")
    df_adv.to_csv(csv_path, index=False)
    print(f"\n[Saved] Five-seed adversarial results to: {csv_path}")

    # Manifest
    manifest_path = os.path.join(MANIFESTS_DIR, "five_seed_subset_predictions.csv")
    manifest_df.to_csv(manifest_path, index=False)
    print(f"[Saved] Sample predictions manifest to: {manifest_path}")

    # Summary Statistics across Seeds
    print("\n" + "=" * 78)
    print("FIVE-SEED ADVERSARIAL PERFORMANCE SUMMARY")
    print("=" * 78)
    for cond in ["CLEAN", "FGSM", "PGD"]:
        sub_a = df_adv[(df_adv["model_id"] == "ModelA") & (df_adv["condition"] == cond)].sort_values("seed")
        sub_b = df_adv[(df_adv["model_id"] == "ModelB") & (df_adv["condition"] == cond)].sort_values("seed")

        auc_a = sub_a["macro_roc_auc"].values
        auc_b = sub_b["macro_roc_auc"].values
        diff = auc_b - auc_a

        t_stat, p_val = stats.ttest_rel(auc_b, auc_a)
        print(f"Condition: {cond}")
        print(f"  Model A AUC: {np.mean(auc_a):.4f} ± {np.std(auc_a, ddof=1):.4f} (range: {np.min(auc_a):.4f} - {np.max(auc_a):.4f})")
        print(f"  Model B AUC: {np.mean(auc_b):.4f} ± {np.std(auc_b, ddof=1):.4f} (range: {np.min(auc_b):.4f} - {np.max(auc_b):.4f})")
        print(f"  Diff (B - A): {np.mean(diff):+.4f} ± {np.std(diff, ddof=1):.4f} (paired t-stat: {t_stat:.4f}, p = {p_val:.5f})")

if __name__ == "__main__":
    main()
