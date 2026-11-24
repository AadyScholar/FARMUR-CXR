#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B3 Adversarial Robustness Baseline Evaluation
==============================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Performs rigorous, reproducible, and fully transactional adversarial evaluation
across all five frozen B2-B checkpoints (Seeds 42, 43, 44, 45, 46) on the audited
2,002-image core cohort (data/splits/b3_core_cohort_2002.csv).

Evaluation Modes per Seed:
  1. Clean Forward Inference
  2. Single-Step FGSM (epsilon = 4/255)
  3. Random-Start PGD-10 (epsilon = 4/255, alpha = 1/255, 10 steps)

Strict Invariants & Controls:
----------------------------
1. Fixed Primary Threshold: tau = 0.5 for all formal thresholded metrics.
2. Identical Core Cohort: Exactly 2,002 patient-clustered images evaluated in
   identical mini-batch sequence across all five seeds.
3. Invariant Random Start: The initial random perturbations delta_0 for PGD-10 are
   deterministically generated per image index (seed = 42000 + i) and identical across seeds.
4. Resumable & Transactional: Saves intermediate batch results and state metadata;
   safely resumes without duplicate computation if interrupted.
5. Comprehensive Telemetry: Logs per-class and macro ROC-AUC, PR-AUC, F1, Sensitivity,
   Specificity, FNR, FPR, Clean TP -> Adv FN transitions, Clean TN -> Adv FP transitions,
   and demographic breakdowns (Sex, Age) with disparity gaps.
"""

import os
import sys
import time
import json
import resource
import argparse
from typing import Dict, List, Tuple, Any, Optional

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

import tensorflow as tf
import tf_keras as keras

# ---------------------------------------------------------------------------
# Default Constants
# ---------------------------------------------------------------------------
DEFAULT_BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
DEFAULT_COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
DEFAULT_DATA_DIR = "/Users/aady/Downloads/archive"
DEFAULT_OUTPUT_DIR = "results/b3"

CHECKPOINTS_DIR = "checkpoints/b2"
ALL_SEEDS = [42, 43, 44, 45, 46]

BATCH_SIZE = 16
IMG_SIZE = (224, 224)
EPS_VAL = 4.0 / 255.0    # ~0.01568627
ALPHA_VAL = 1.0 / 255.0  # ~0.00392157
PGD_STEPS = 10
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


def compute_metrics_for_scores(
    y_true: np.ndarray,
    probs_clean: np.ndarray,
    probs_eval: np.ndarray,
    meta_df: pd.DataFrame,
    threshold: float = 0.5
) -> Dict[str, Any]:
    n_samples, n_classes = y_true.shape
    preds_clean = (probs_clean >= threshold).astype(int)
    preds_eval = (probs_eval >= threshold).astype(int)

    per_class = {}
    macro_auc = []
    macro_ap = []
    macro_f1 = []
    macro_sens = []
    macro_spec = []
    macro_fnr = []
    macro_fpr = []

    total_tp_to_fn = 0
    total_tn_to_fp = 0
    total_flips = 0

    for c in range(n_classes):
        yc = y_true[:, c]
        pc = probs_eval[:, c]
        pred_c = preds_eval[:, c]
        pred_c_clean = preds_clean[:, c]

        # Discrimination metrics
        auc = float(roc_auc_score(yc, pc)) if len(np.unique(yc)) > 1 else np.nan
        ap = float(average_precision_score(yc, pc)) if len(np.unique(yc)) > 1 else np.nan
        f1 = float(f1_score(yc, pred_c, zero_division=0))

        if not np.isnan(auc): macro_auc.append(auc)
        if not np.isnan(ap): macro_ap.append(ap)
        macro_f1.append(f1)

        pos_mask = (yc == 1)
        neg_mask = (yc == 0)
        n_pos = int(np.sum(pos_mask))
        n_neg = int(np.sum(neg_mask))

        tp = int(np.sum((pred_c == 1) & pos_mask))
        fp = int(np.sum((pred_c == 1) & neg_mask))
        tn = int(np.sum((pred_c == 0) & neg_mask))
        fn = int(np.sum((pred_c == 0) & pos_mask))

        sens = tp / n_pos if n_pos > 0 else np.nan
        spec = tn / n_neg if n_neg > 0 else np.nan
        fnr = fn / n_pos if n_pos > 0 else np.nan
        fpr = fp / n_neg if n_neg > 0 else np.nan

        if not np.isnan(sens): macro_sens.append(sens)
        if not np.isnan(spec): macro_spec.append(spec)
        if not np.isnan(fnr): macro_fnr.append(fnr)
        if not np.isnan(fpr): macro_fpr.append(fpr)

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

    # Demographic Subgroup Metrics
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
        "macro_roc_auc": round(float(np.mean(macro_auc)), 4) if macro_auc else None,
        "macro_pr_auc": round(float(np.mean(macro_ap)), 4) if macro_ap else None,
        "macro_f1": round(float(np.mean(macro_f1)), 4),
        "macro_sensitivity": round(float(np.mean(macro_sens)), 4) if macro_sens else None,
        "macro_specificity": round(float(np.mean(macro_spec)), 4) if macro_spec else None,
        "macro_fnr": round(float(np.mean(macro_fnr)), 4) if macro_fnr else None,
        "macro_fpr": round(float(np.mean(macro_fpr)), 4) if macro_fpr else None,
        "total_tp_to_fn_transitions": total_tp_to_fn,
        "total_tn_to_fp_transitions": total_tn_to_fp,
        "total_prediction_flips": total_flips,
        "per_class": per_class,
        "demographics": demographics
    }


def evaluate_single_seed(
    seed: int,
    model: keras.Model,
    dense_layer: keras.layers.Dense,
    cohort_df: pd.DataFrame,
    data_dir: str,
    output_dir: str,
    checkpoints_dir: str
) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"EVALUATING CHECKPOINT: Seed {seed}")
    print("=" * 78)

    ckpt_file = os.path.join(checkpoints_dir, f"b2_b_seed{seed}_step23880.weights.h5")
    assert os.path.exists(ckpt_file), f"FATAL: Checkpoint missing: {ckpt_file}"

    # Load weights
    with h5py.File(ckpt_file, "r") as f:
        W = f["layers/dense/vars/0"][:]
        b = f["layers/dense/vars/1"][:]
    dense_layer.set_weights([W, b])
    print(f"[Model] Restored Seed {seed} weights (kernel norm: {np.linalg.norm(W):.4f}, bias: {b})")

    n_samples = len(cohort_df)
    n_batches = int(np.ceil(n_samples / BATCH_SIZE))
    y_true = cohort_df[LABEL_COLS].values.astype(np.float32)

    # Pre-generate frozen initial noise for PGD-10 for every sample index deterministically
    noise_all = np.zeros((n_samples, 224, 224, 3), dtype=np.float32)
    for i in range(n_samples):
        rng_i = np.random.RandomState(42000 + i)
        noise_all[i] = rng_i.uniform(-EPS_VAL, EPS_VAL, size=(224, 224, 3)).astype(np.float32)

    # Compiled functions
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

    # Intermediate recovery files
    raw_save_path = os.path.join(output_dir, f"raw_b3_b_seed{seed}.npz")
    metrics_save_path = os.path.join(output_dir, f"b3_b_seed{seed}_metrics.json")
    preds_save_path = os.path.join(output_dir, f"b3_b_seed{seed}_predictions.csv")

    # Check if seed evaluation is already completely finished
    if os.path.exists(metrics_save_path) and os.path.exists(preds_save_path):
        print(f"[Resume] Seed {seed} already fully evaluated. Loading existing metrics...")
        with open(metrics_save_path, "r") as f:
            return json.load(f)

    # Initialize or resume arrays
    clean_logits_all = np.zeros((n_samples, 5), dtype=np.float32)
    fgsm_logits_all = np.zeros((n_samples, 5), dtype=np.float32)
    pgd_logits_all = np.zeros((n_samples, 5), dtype=np.float32)
    clean_loss_all = []
    fgsm_loss_all = []
    pgd_loss_all = []

    start_batch = 0
    if os.path.exists(raw_save_path):
        data = np.load(raw_save_path)
        start_batch = int(data["completed_batches"])
        clean_logits_all = data["clean_logits"]
        fgsm_logits_all = data["fgsm_logits"]
        pgd_logits_all = data["pgd_logits"]
        clean_loss_all = list(data["clean_losses"])
        fgsm_loss_all = list(data["fgsm_losses"])
        pgd_loss_all = list(data["pgd_losses"])
        print(f"[Resume] Resuming Seed {seed} from batch {start_batch}/{n_batches}...")

    t0_seed = time.perf_counter()
    for b in range(start_batch, n_batches):
        b_start = b * BATCH_SIZE
        b_end = min((b + 1) * BATCH_SIZE, n_samples)
        b_paths = cohort_df["Path"].iloc[b_start:b_end].tolist()
        xb_np = load_image_batch(b_paths, data_dir)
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

        # Save intermediate state after every batch
        np.savez_compressed(
            raw_save_path,
            completed_batches=b + 1,
            clean_logits=clean_logits_all,
            fgsm_logits=fgsm_logits_all,
            pgd_logits=pgd_logits_all,
            clean_losses=np.array(clean_loss_all, dtype=np.float32),
            fgsm_losses=np.array(fgsm_loss_all, dtype=np.float32),
            pgd_losses=np.array(pgd_loss_all, dtype=np.float32)
        )

        if (b + 1) % 5 == 0 or (b + 1) == n_batches:
            print(f"  [Seed {seed}] Batch {b+1:03d}/{n_batches:03d} ({b_end:04d}/{n_samples}) | {dt_b:.2f} s/batch ({throughput_b:5.2f} img/s) | PGD Loss: {float(loss_pgd.numpy()):.4f} | RSS: {get_peak_memory_mb():.1f} MB")

    t_total_seed = time.perf_counter() - t0_seed
    print(f"[Seed {seed}] Completed all 126 batches in {t_total_seed:.2f} s ({t_total_seed/60.0:.2f} min).")

    # Probabilities
    clean_probs = 1.0 / (1.0 + np.exp(-clean_logits_all))
    fgsm_probs = 1.0 / (1.0 + np.exp(-fgsm_logits_all))
    pgd_probs = 1.0 / (1.0 + np.exp(-pgd_logits_all))

    # Metric computations
    clean_metrics = compute_metrics_for_scores(y_true, clean_probs, clean_probs, cohort_df, PRIMARY_THRESHOLD)
    fgsm_metrics = compute_metrics_for_scores(y_true, clean_probs, fgsm_probs, cohort_df, PRIMARY_THRESHOLD)
    pgd_metrics = compute_metrics_for_scores(y_true, clean_probs, pgd_probs, cohort_df, PRIMARY_THRESHOLD)

    seed_result = {
        "seed": seed,
        "checkpoint": ckpt_file,
        "n_samples": n_samples,
        "primary_threshold": PRIMARY_THRESHOLD,
        "eps": EPS_VAL,
        "alpha": ALPHA_VAL,
        "pgd_steps": PGD_STEPS,
        "runtimes": {
            "total_seconds": round(t_total_seed, 2),
            "total_minutes": round(t_total_seed / 60.0, 2)
        },
        "losses": {
            "clean_bce": round(float(np.mean(clean_loss_all)), 4),
            "fgsm_bce": round(float(np.mean(fgsm_loss_all)), 4),
            "pgd10_bce": round(float(np.mean(pgd_loss_all)), 4)
        },
        "evaluations": {
            "clean": clean_metrics,
            "fgsm": fgsm_metrics,
            "pgd10": pgd_metrics
        },
        "robustness_deltas": {
            "fgsm_delta_roc_auc": round(clean_metrics["macro_roc_auc"] - fgsm_metrics["macro_roc_auc"], 4),
            "pgd10_delta_roc_auc": round(clean_metrics["macro_roc_auc"] - pgd_metrics["macro_roc_auc"], 4),
            "fgsm_delta_pr_auc": round(clean_metrics["macro_pr_auc"] - fgsm_metrics["macro_pr_auc"], 4),
            "pgd10_delta_pr_auc": round(clean_metrics["macro_pr_auc"] - pgd_metrics["macro_pr_auc"], 4)
        },
        "probability_shifts": {
            "fgsm_mean_abs_prob_shift": round(float(np.mean(np.abs(fgsm_probs - clean_probs))), 4),
            "pgd10_mean_abs_prob_shift": round(float(np.mean(np.abs(pgd_probs - clean_probs))), 4),
            "fgsm_max_prob_shift": round(float(np.max(np.abs(fgsm_probs - clean_probs))), 4),
            "pgd10_max_prob_shift": round(float(np.max(np.abs(pgd_probs - clean_probs))), 4)
        }
    }

    # Save JSON metrics
    with open(metrics_save_path, "w") as f:
        json.dump(seed_result, f, indent=2)

    # Save Predictions CSV
    preds_df = cohort_df.copy()
    for c, col in enumerate(LABEL_COLS):
        c_name = col.replace("label_", "")
        preds_df[f"prob_clean_{c_name}"] = clean_probs[:, c]
        preds_df[f"prob_fgsm_{c_name}"] = fgsm_probs[:, c]
        preds_df[f"prob_pgd10_{c_name}"] = pgd_probs[:, c]
        preds_df[f"pred_clean_{c_name}"] = (clean_probs[:, c] >= PRIMARY_THRESHOLD).astype(int)
        preds_df[f"pred_fgsm_{c_name}"] = (fgsm_probs[:, c] >= PRIMARY_THRESHOLD).astype(int)
        preds_df[f"pred_pgd10_{c_name}"] = (pgd_probs[:, c] >= PRIMARY_THRESHOLD).astype(int)
    preds_df.to_csv(preds_save_path, index=False)
    print(f"[Saved] Seed {seed} metrics -> {metrics_save_path}")
    print(f"[Saved] Seed {seed} predictions -> {preds_save_path}")

    # Remove temporary raw file to save space
    if os.path.exists(raw_save_path):
        os.remove(raw_save_path)

    return seed_result


def main():
    parser = argparse.ArgumentParser(description="FARMUR-CXR: Stage B3 Adversarial Robustness Evaluation")
    parser.add_argument("--seeds", type=int, nargs="+", default=ALL_SEEDS,
                        help="List of random seeds to evaluate (default: 42 43 44 45 46)")
    parser.add_argument("--cohort-csv", type=str, default=DEFAULT_COHORT_CSV,
                        help="Path to 2,002-image core cohort CSV")
    parser.add_argument("--backbone-path", type=str, default=DEFAULT_BACKBONE_PATH,
                        help="Path to DenseNet-121 backbone model")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Path to raw CheXpert dataset directory")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="Directory to store B3 results")
    args = parser.parse_args()

    print("=" * 78)
    print("FARMUR-CXR: Stage B3 Adversarial Robustness Baseline Evaluation")
    print("=" * 78)
    print(f"Seeds to evaluate: {args.seeds}")
    print(f"Cohort CSV:        {args.cohort_csv}")
    print(f"Output Directory:  {args.output_dir}")
    print(f"Batch Size:        {BATCH_SIZE}")
    print(f"Attack Budget:     eps = {EPS_VAL:.6f} (4/255), alpha = {ALPHA_VAL:.6f} (1/255), steps = {PGD_STEPS}")
    print(f"Primary Threshold: {PRIMARY_THRESHOLD}")
    print("-" * 78)

    os.makedirs(args.output_dir, exist_ok=True)
    cohort_df = pd.read_csv(args.cohort_csv)
    print(f"[Cohort] Loaded {len(cohort_df)} images across {cohort_df['patient_id'].nunique()} patients.")

    # Load Model Backbone once
    print(f"[Model] Loading backbone from: {args.backbone_path}")
    model = keras.models.load_model(args.backbone_path, compile=False)
    dense_layer = model.get_layer("dense")

    all_seed_results = []
    t0_all = time.perf_counter()

    for s in args.seeds:
        res = evaluate_single_seed(
            seed=s,
            model=model,
            dense_layer=dense_layer,
            cohort_df=cohort_df,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            checkpoints_dir=CHECKPOINTS_DIR
        )
        all_seed_results.append(res)

    t_all = time.perf_counter() - t0_all

    # Multi-Seed Aggregate Summary
    summary_path = os.path.join(args.output_dir, "b3_five_seed_summary.json")
    if len(all_seed_results) == 5:
        print("\n" + "=" * 78)
        print("COMPUTING 5-SEED AGGREGATE SUMMARY")
        print("=" * 78)

        clean_aucs = [r["evaluations"]["clean"]["macro_roc_auc"] for r in all_seed_results]
        fgsm_aucs = [r["evaluations"]["fgsm"]["macro_roc_auc"] for r in all_seed_results]
        pgd_aucs = [r["evaluations"]["pgd10"]["macro_roc_auc"] for r in all_seed_results]

        clean_aps = [r["evaluations"]["clean"]["macro_pr_auc"] for r in all_seed_results]
        fgsm_aps = [r["evaluations"]["fgsm"]["macro_pr_auc"] for r in all_seed_results]
        pgd_aps = [r["evaluations"]["pgd10"]["macro_pr_auc"] for r in all_seed_results]

        sex_gaps_clean = [r["evaluations"]["clean"]["demographics"]["Sex"]["auc_gap"] for r in all_seed_results if r["evaluations"]["clean"]["demographics"]["Sex"]["auc_gap"] is not None]
        sex_gaps_pgd = [r["evaluations"]["pgd10"]["demographics"]["Sex"]["auc_gap"] for r in all_seed_results if r["evaluations"]["pgd10"]["demographics"]["Sex"]["auc_gap"] is not None]

        summary_data = {
            "metadata": {
                "cohort_csv": args.cohort_csv,
                "n_samples": len(cohort_df),
                "n_patients": int(cohort_df["patient_id"].nunique()),
                "seeds": args.seeds,
                "primary_threshold": PRIMARY_THRESHOLD,
                "eps": EPS_VAL,
                "alpha": ALPHA_VAL,
                "pgd_steps": PGD_STEPS,
                "total_wall_clock_minutes": round(t_all / 60.0, 2),
                "peak_memory_mb": round(get_peak_memory_mb(), 2),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
            },
            "aggregate_metrics": {
                "clean_macro_roc_auc": {
                    "mean": round(float(np.mean(clean_aucs)), 4),
                    "std": round(float(np.std(clean_aucs, ddof=1)), 4),
                    "min": round(float(np.min(clean_aucs)), 4),
                    "max": round(float(np.max(clean_aucs)), 4),
                    "values": clean_aucs
                },
                "fgsm_macro_roc_auc": {
                    "mean": round(float(np.mean(fgsm_aucs)), 4),
                    "std": round(float(np.std(fgsm_aucs, ddof=1)), 4),
                    "min": round(float(np.min(fgsm_aucs)), 4),
                    "max": round(float(np.max(fgsm_aucs)), 4),
                    "values": fgsm_aucs
                },
                "pgd10_macro_roc_auc": {
                    "mean": round(float(np.mean(pgd_aucs)), 4),
                    "std": round(float(np.std(pgd_aucs, ddof=1)), 4),
                    "min": round(float(np.min(pgd_aucs)), 4),
                    "max": round(float(np.max(pgd_aucs)), 4),
                    "values": pgd_aucs
                },
                "clean_macro_pr_auc": {
                    "mean": round(float(np.mean(clean_aps)), 4),
                    "std": round(float(np.std(clean_aps, ddof=1)), 4),
                    "values": clean_aps
                },
                "pgd10_macro_pr_auc": {
                    "mean": round(float(np.mean(pgd_aps)), 4),
                    "std": round(float(np.std(pgd_aps, ddof=1)), 4),
                    "values": pgd_aps
                },
                "sex_auc_gap_clean": {
                    "mean": round(float(np.mean(sex_gaps_clean)), 4) if sex_gaps_clean else None,
                    "std": round(float(np.std(sex_gaps_clean, ddof=1)), 4) if len(sex_gaps_clean) > 1 else None,
                    "values": sex_gaps_clean
                },
                "sex_auc_gap_pgd10": {
                    "mean": round(float(np.mean(sex_gaps_pgd)), 4) if sex_gaps_pgd else None,
                    "std": round(float(np.std(sex_gaps_pgd, ddof=1)), 4) if len(sex_gaps_pgd) > 1 else None,
                    "values": sex_gaps_pgd
                }
            },
            "per_seed": all_seed_results
        }

        with open(summary_path, "w") as f:
            json.dump(summary_data, f, indent=2)
        print(f"[Summary] Saved 5-seed aggregate summary -> {summary_path}")

        print("\n" + "=" * 78)
        print("STAGE B3 BASELINE SUMMARY RESULTS (N=2,002, 5 SEEDS)")
        print("=" * 78)
        print(f"Clean Macro ROC-AUC:   {np.mean(clean_aucs):.4f} +/- {np.std(clean_aucs, ddof=1):.4f} (range: [{min(clean_aucs):.4f}, {max(clean_aucs):.4f}])")
        print(f"FGSM Macro ROC-AUC:    {np.mean(fgsm_aucs):.4f} +/- {np.std(fgsm_aucs, ddof=1):.4f} (range: [{min(fgsm_aucs):.4f}, {max(fgsm_aucs):.4f}])")
        print(f"PGD-10 Macro ROC-AUC:  {np.mean(pgd_aucs):.4f} +/- {np.std(pgd_aucs, ddof=1):.4f} (range: [{min(pgd_aucs):.4f}, {max(pgd_aucs):.4f}])")
        print(f"Clean Sex AUC Gap:     {np.mean(sex_gaps_clean):.4f} +/- {np.std(sex_gaps_clean, ddof=1):.4f}")
        print(f"PGD-10 Sex AUC Gap:    {np.mean(sex_gaps_pgd):.4f} +/- {np.std(sex_gaps_pgd, ddof=1):.4f}")
        print(f"Total Execution Time:  {t_all/60.0:.2f} minutes ({t_all/3600.0:.2f} hours)")
        print("=" * 78)

    print("\n[Done] B3 Evaluation script finished cleanly.")


if __name__ == "__main__":
    main()
