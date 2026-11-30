#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A Matched Adversarial Evaluation Pipeline
============================================================
Evaluates all four matched experimental arms on Seed 42 across the
500-image, 166-patient adversarial evaluation subset:
- Model A: Frozen DenseNet-121 + standard BCE (B2-B Baseline)
- Model B: Frozen DenseNet-121 + corrected Fast-AT (Stage 2C Model B)
- Model C: Partially unfrozen DenseNet-121 + standard BCE (Stage 3A Model C)
- Model D: Partially unfrozen DenseNet-121 + corrected Fast-AT (Stage 3A Model D)

Attacks:
1. White-box FGSM: epsilon = 4/255
2. White-box PGD-10: epsilon = 4/255, alpha = 1/255, 10 steps, reproducible uniform noise restart (seed = 42000 + i)

Outputs:
- ADVERSARIAL_EVALUATION.csv
- SUBGROUP_RESULTS.csv
- manifests/adversarial_subset_predictions_stage3a.csv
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
    recall_score,
    precision_score,
    confusion_matrix
)

import tensorflow as tf
import tf_keras as keras

STAGE_3A_DIR = "research_improvements/stage_3a"
MANIFESTS_DIR = os.path.join(STAGE_3A_DIR, "manifests")
os.makedirs(STAGE_3A_DIR, exist_ok=True)
os.makedirs(MANIFESTS_DIR, exist_ok=True)

MODEL_B0_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
CKPT_A = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
CKPT_B = "checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5"
CKPT_C = os.path.join(STAGE_3A_DIR, "checkpoints", "model_C_seed42_final.weights.h5")
CKPT_D = os.path.join(STAGE_3A_DIR, "checkpoints", "model_D_seed42_final.weights.h5")

DATA_DIR = "/Users/aady/Downloads/archive"
SUBSET_CSV = "data/splits/b3_core_subset_500.csv"

EPS_VAL = 4.0 / 255.0
ALPHA_VAL = 1.0 / 255.0
PGD_STEPS = 10
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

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
    "ModelB": [0.23, 0.22, 0.09, 0.295, 0.27],
    "ModelC": [0.02, 0.02, 0.02, 0.02, 0.52],
    "ModelD": [0.02, 0.02, 0.02, 0.02, 0.02]
}

def load_image(path: str) -> np.ndarray:
    clean_p = path.replace("CheXpert-v1.0-small/", "")
    full_p = os.path.join(DATA_DIR, clean_p)
    with Image.open(full_p) as img:
        img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
        arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    return arr

def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thresholds: List[float]) -> Dict[str, Any]:
    n_classes = len(CLASSES)
    auc_list, pr_list, f1_list, recall_list = [], [], [], []
    per_class = {}

    for c in range(n_classes):
        yc = y_true[:, c]
        pc = probs[:, c]
        th = thresholds[c]

        auc = float(roc_auc_score(yc, pc)) if len(np.unique(yc)) > 1 else np.nan
        pr = float(average_precision_score(yc, pc)) if len(np.unique(yc)) > 1 else np.nan

        pred_c = (pc >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(yc, pred_c, labels=[0, 1]).ravel()
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = float(f1_score(yc, pred_c, zero_division=0))

        if not np.isnan(auc): auc_list.append(auc)
        if not np.isnan(pr): pr_list.append(pr)
        f1_list.append(f1)
        recall_list.append(rec)

        per_class[CLASSES[c]] = {
            "roc_auc": round(auc, 6),
            "pr_auc": round(pr, 6),
            "f1": round(f1, 6),
            "recall": round(rec, 6)
        }

    return {
        "macro_roc_auc": float(np.mean(auc_list)) if auc_list else np.nan,
        "macro_pr_auc": float(np.mean(pr_list)) if pr_list else np.nan,
        "macro_f1": float(np.mean(f1_list)),
        "macro_recall": float(np.mean(recall_list)),
        "per_class": per_class
    }

def evaluate_model_adversarial(
    model: keras.Model,
    df_cohort: pd.DataFrame,
    batch_size: int = BATCH_SIZE
) -> Dict[str, Any]:
    n_samples = len(df_cohort)
    n_batches = int(np.ceil(n_samples / batch_size))
    y_true = df_cohort[[f"label_{c}" for c in CLASSES]].values.astype(np.float32)

    # Pre-generate noise for PGD-10 deterministically per sample
    noise_all = np.zeros((n_samples, 224, 224, 3), dtype=np.float32)
    for i in range(n_samples):
        rng_i = np.random.RandomState(42000 + i)
        noise_all[i] = rng_i.uniform(-EPS_VAL, EPS_VAL, size=(224, 224, 3)).astype(np.float32)

    # Compiled attack functions
    @tf.function
    def fgsm_step(x, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            logits_clean = model(x, training=False)
            loss_c = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_clean))
        grad = tape.gradient(loss_c, x)
        x_adv = tf.clip_by_value(x + EPS_VAL * tf.sign(grad), 0.0, 1.0)
        logits_adv = model(x_adv, training=False)
        loss_a = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_adv))
        return logits_clean, logits_adv, loss_c, loss_a

    @tf.function
    def pgd_iteration(x_adv, x_orig, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            logits = model(x_adv, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + ALPHA_VAL * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - EPS_VAL, x_orig + EPS_VAL)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    clean_probs_all, fgsm_probs_all, pgd_probs_all = [], [], []
    clean_loss_all, fgsm_loss_all, pgd_loss_all = [], [], []

    for b in range(n_batches):
        b_start = b * batch_size
        b_end = min((b + 1) * batch_size, n_samples)
        sub_paths = df_cohort["Path"].iloc[b_start:b_end].tolist()

        imgs = [load_image(p) for p in sub_paths]
        xb = tf.constant(np.stack(imgs, axis=0), dtype=tf.float32)
        yb = tf.constant(y_true[b_start:b_end], dtype=tf.float32)

        # 1. Clean & FGSM
        l_clean, l_fgsm, loss_c, loss_f = fgsm_step(xb, yb)
        p_clean = tf.nn.sigmoid(l_clean).numpy()
        p_fgsm = tf.nn.sigmoid(l_fgsm).numpy()

        clean_probs_all.append(p_clean)
        fgsm_probs_all.append(p_fgsm)
        clean_loss_all.append(float(loss_c))
        fgsm_loss_all.append(float(loss_f))

        # 2. PGD-10
        noise_b = tf.constant(noise_all[b_start:b_end], dtype=tf.float32)
        x_pgd = tf.clip_by_value(xb + noise_b, 0.0, 1.0)

        for step in range(PGD_STEPS):
            x_pgd = pgd_iteration(x_pgd, xb, yb)

        l_pgd = model(x_pgd, training=False)
        loss_p = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=l_pgd))
        p_pgd = tf.nn.sigmoid(l_pgd).numpy()

        pgd_probs_all.append(p_pgd)
        pgd_loss_all.append(float(loss_p))

    return {
        "clean_probs": np.concatenate(clean_probs_all, axis=0),
        "fgsm_probs": np.concatenate(fgsm_probs_all, axis=0),
        "pgd_probs": np.concatenate(pgd_probs_all, axis=0),
        "clean_loss": float(np.mean(clean_loss_all)),
        "fgsm_loss": float(np.mean(fgsm_loss_all)),
        "pgd_loss": float(np.mean(pgd_loss_all))
    }

def main():
    print("=" * 80)
    print("FARMUR-CXR: Stage 3A Matched Adversarial Evaluation Pipeline")
    print("=" * 80)

    df_subset = pd.read_csv(SUBSET_CSV)
    y_true = df_subset[[f"label_{c}" for c in CLASSES]].values.astype(np.float32)
    print(f"Loaded adversarial evaluation subset: {len(df_subset)} images across {df_subset['patient_id'].nunique()} patients.")

    # Base model architecture
    base_model = keras.models.load_model(MODEL_B0_PATH, compile=False)
    dense_layer = base_model.get_layer("dense")

    models_config = [
        ("ModelA", "Frozen DenseNet-121 + BCE (B2-B Baseline)", "frozen", CKPT_A),
        ("ModelB", "Frozen DenseNet-121 + Fast-AT (Stage 2C)", "frozen", CKPT_B),
        ("ModelC", "Unfrozen DenseNet-121 + BCE (Stage 3A)", "unfrozen", CKPT_C),
        ("ModelD", "Unfrozen DenseNet-121 + Fast-AT (Stage 3A)", "unfrozen", CKPT_D)
    ]

    adv_records = []
    subgroup_records = []
    manifest_df = df_subset.copy()

    for model_id, model_name, m_type, ckpt_path in models_config:
        print(f"\n--- Evaluating Robustness for {model_id}: {model_name} ---")
        if m_type == "frozen":
            with h5py.File(ckpt_path, "r") as f:
                W = f["layers/dense/vars/0"][:]
                b = f["layers/dense/vars/1"][:]
            dense_layer.set_weights([W, b])
            b0_fresh = keras.models.load_model(MODEL_B0_PATH, compile=False)
            for l_name in UNFROZEN_CONV_NAMES:
                base_model.get_layer(l_name).set_weights(b0_fresh.get_layer(l_name).get_weights())
        else:
            base_model.load_weights(ckpt_path)

        t0 = time.perf_counter()
        res = evaluate_model_adversarial(base_model, df_subset)
        t1 = time.perf_counter()
        print(f"  Attack evaluation finished in {t1 - t0:.2f}s ({ (t1 - t0)/60:.2f} min).")
        print(f"  Losses: Clean={res['clean_loss']:.4f}, FGSM={res['fgsm_loss']:.4f}, PGD-10={res['pgd_loss']:.4f}")

        p_clean = res["clean_probs"]
        p_fgsm = res["fgsm_probs"]
        p_pgd = res["pgd_probs"]

        th_dev = THRESHOLDS_DEV_OPT[model_id]
        th_u05 = [0.50] * 5

        # Clean, FGSM, PGD metrics
        m_clean_dev = compute_metrics(y_true, p_clean, th_dev)
        m_fgsm_dev = compute_metrics(y_true, p_fgsm, th_dev)
        m_pgd_dev = compute_metrics(y_true, p_pgd, th_dev)

        m_clean_u05 = compute_metrics(y_true, p_clean, th_u05)
        m_fgsm_u05 = compute_metrics(y_true, p_fgsm, th_u05)
        m_pgd_u05 = compute_metrics(y_true, p_pgd, th_u05)

        # Transitions
        pred_clean_dev = (p_clean >= th_dev).astype(int)
        pred_fgsm_dev = (p_fgsm >= th_dev).astype(int)
        pred_pgd_dev = (p_pgd >= th_dev).astype(int)

        tp_to_fn_fgsm = int(np.sum((pred_clean_dev == 1) & (pred_fgsm_dev == 0) & (y_true == 1)))
        tn_to_fp_fgsm = int(np.sum((pred_clean_dev == 0) & (pred_fgsm_dev == 1) & (y_true == 0)))
        tp_to_fn_pgd = int(np.sum((pred_clean_dev == 1) & (pred_pgd_dev == 0) & (y_true == 1)))
        tn_to_fp_pgd = int(np.sum((pred_clean_dev == 0) & (pred_pgd_dev == 1) & (y_true == 0)))

        adv_records.append({
            "model_id": model_id,
            "model_name": model_name,
            "clean_loss": round(res["clean_loss"], 6),
            "fgsm_loss": round(res["fgsm_loss"], 6),
            "pgd10_loss": round(res["pgd_loss"], 6),
            "delta_loss_fgsm": round(res["fgsm_loss"] - res["clean_loss"], 6),
            "delta_loss_pgd10": round(res["pgd_loss"] - res["clean_loss"], 6),
            "clean_roc_auc": round(m_clean_dev["macro_roc_auc"], 6),
            "fgsm_roc_auc": round(m_fgsm_dev["macro_roc_auc"], 6),
            "pgd10_roc_auc": round(m_pgd_dev["macro_roc_auc"], 6),
            "clean_pr_auc": round(m_clean_dev["macro_pr_auc"], 6),
            "fgsm_pr_auc": round(m_fgsm_dev["macro_pr_auc"], 6),
            "pgd10_pr_auc": round(m_pgd_dev["macro_pr_auc"], 6),
            "clean_f1_devopt": round(m_clean_dev["macro_f1"], 6),
            "fgsm_f1_devopt": round(m_fgsm_dev["macro_f1"], 6),
            "pgd10_f1_devopt": round(m_pgd_dev["macro_f1"], 6),
            "clean_f1_univ05": round(m_clean_u05["macro_f1"], 6),
            "fgsm_f1_univ05": round(m_fgsm_u05["macro_f1"], 6),
            "pgd10_f1_univ05": round(m_pgd_u05["macro_f1"], 6),
            "clean_recall_devopt": round(m_clean_dev["macro_recall"], 6),
            "fgsm_recall_devopt": round(m_fgsm_dev["macro_recall"], 6),
            "pgd10_recall_devopt": round(m_pgd_dev["macro_recall"], 6),
            "fgsm_tp_to_fn": tp_to_fn_fgsm,
            "fgsm_tn_to_fp": tn_to_fp_fgsm,
            "pgd10_tp_to_fn": tp_to_fn_pgd,
            "pgd10_tn_to_fp": tn_to_fp_pgd
        })

        # Subgroup evaluations (Sex & Age)
        for sex in ["Male", "Female"]:
            s_mask = (df_subset["Sex"] == sex).values
            if np.sum(s_mask) >= 10:
                s_y = y_true[s_mask]
                s_pc = p_clean[s_mask]
                s_pf = p_fgsm[s_mask]
                s_pp = p_pgd[s_mask]
                s_c_auc = np.mean([roc_auc_score(s_y[:, c], s_pc[:, c]) for c in range(5)])
                s_f_auc = np.mean([roc_auc_score(s_y[:, c], s_pf[:, c]) for c in range(5)])
                s_p_auc = np.mean([roc_auc_score(s_y[:, c], s_pp[:, c]) for c in range(5)])
                subgroup_records.append({
                    "model_id": model_id,
                    "subgroup_type": "Sex",
                    "subgroup_value": sex,
                    "n_samples": int(np.sum(s_mask)),
                    "clean_roc_auc": round(float(s_c_auc), 6),
                    "fgsm_roc_auc": round(float(s_f_auc), 6),
                    "pgd10_roc_auc": round(float(s_p_auc), 6)
                })

        for age_b in ["<40", "41-60", "61-75", ">75"]:
            a_mask = (df_subset["age_bin"] == age_b).values
            if np.sum(a_mask) >= 10:
                a_y = y_true[a_mask]
                a_pc = p_clean[a_mask]
                a_pf = p_fgsm[a_mask]
                a_pp = p_pgd[a_mask]
                a_c_auc = np.mean([roc_auc_score(a_y[:, c], a_pc[:, c]) for c in range(5) if len(np.unique(a_y[:, c])) > 1])
                a_f_auc = np.mean([roc_auc_score(a_y[:, c], a_pf[:, c]) for c in range(5) if len(np.unique(a_y[:, c])) > 1])
                a_p_auc = np.mean([roc_auc_score(a_y[:, c], a_pp[:, c]) for c in range(5) if len(np.unique(a_y[:, c])) > 1])
                subgroup_records.append({
                    "model_id": model_id,
                    "subgroup_type": "Age",
                    "subgroup_value": age_b,
                    "n_samples": int(np.sum(a_mask)),
                    "clean_roc_auc": round(float(a_c_auc), 6),
                    "fgsm_roc_auc": round(float(a_f_auc), 6),
                    "pgd10_roc_auc": round(float(a_p_auc), 6)
                })

        # Save to manifest
        for c_idx, c_name in enumerate(CLASSES):
            manifest_df[f"{model_id}_clean_prob_{c_name}"] = p_clean[:, c_idx]
            manifest_df[f"{model_id}_fgsm_prob_{c_name}"] = p_fgsm[:, c_idx]
            manifest_df[f"{model_id}_pgd10_prob_{c_name}"] = p_pgd[:, c_idx]

    # Save CSV outputs
    df_adv = pd.DataFrame(adv_records)
    out_adv_path = os.path.join(STAGE_3A_DIR, "ADVERSARIAL_EVALUATION.csv")
    df_adv.to_csv(out_adv_path, index=False)
    print(f"\n[Saved] ADVERSARIAL_EVALUATION.csv -> {out_adv_path}")

    df_sub = pd.DataFrame(subgroup_records)
    out_sub_path = os.path.join(STAGE_3A_DIR, "SUBGROUP_RESULTS.csv")
    df_sub.to_csv(out_sub_path, index=False)
    print(f"[Saved] SUBGROUP_RESULTS.csv -> {out_sub_path}")

    out_man_path = os.path.join(MANIFESTS_DIR, "adversarial_subset_predictions_stage3a.csv")
    manifest_df.to_csv(out_man_path, index=False)
    print(f"[Saved] manifests/adversarial_subset_predictions_stage3a.csv -> {out_man_path}")

    print("\nAdversarial evaluation complete!")

if __name__ == "__main__":
    main()
