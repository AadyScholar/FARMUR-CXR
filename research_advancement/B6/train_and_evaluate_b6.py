#!/usr/bin/env python3
"""
FARMUR-CXR: Phase B6 — Advanced Loss-Function Comparison Engine
==============================================================
Academic B.Tech Minor Project: Fairness-Aware and Robust Multi-label Under-resourced
Chest X-ray Classification.

Purpose:
--------
Investigates whether modern loss functions designed for class-imbalanced multi-label
medical imaging improve clean discrimination, tail-class performance, calibration,
or demographic fairness over standard Binary Cross-Entropy (BCE).

Models Compared across 5 Random Seeds (42, 43, 44, 45, 46):
  1. Standard BCE (Baseline Arm)
  2. Class-Weighted BCE (Pos-weight sqrt-inverse frequency)
  3. Focal Loss (Lin et al., gamma=2.0, alpha=0.25)
  4. Asymmetric Loss (ASL, Ridnik et al., gamma_neg=4.0, gamma_pos=0.0, margin=0.05)

Rigorous Experimental Invariants:
  - Architecture: Dense(5) head on 1024-d DenseNet-121 cached features
  - Weights Initializer: GlorotUniform(seed=s), Bias: Zeros()
  - Optimizer: RMSprop(lr=0.001, rho=0.9, eps=1e-7)
  - Training Budget: Exactly 23,880 optimizer updates (batch size 16)
  - Batch Sequence: Bit-identical deterministic sequencing across arms for each seed
  - Evaluated on:
      * Disjoint Development Partition (N=26,870 across 9,020 patients)
      * Core Evaluation Cohort (N=2,002 across 660 patients)
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import h5py
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    brier_score_loss
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import tf_keras as keras

# ---------------------------------------------------------------------------
# Project Constants & Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/Users/aady/Documents/Minor antigrav"
FEATURES_H5 = os.path.join(PROJECT_ROOT, "data", "features", "b2_densenet121_features.h5")
SPLIT_CSV = os.path.join(PROJECT_ROOT, "data", "splits", "b2_train_val_split.csv")
B3_COHORT_CSV = os.path.join(PROJECT_ROOT, "data", "splits", "b3_core_cohort_2002.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "research_advancement", "B6")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "b6")

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
SEEDS = [42, 43, 44, 45, 46]
ARMS = ["bce", "weighted_bce", "focal_loss", "asymmetric_loss"]

TOTAL_OPTIMIZER_STEPS = 23880
BATCH_SIZE = 16
LEARNING_RATE = 0.001

# Positive class weights for Class-Weighted BCE (sqrt inverse prevalence)
# Training set class prevalences: [31.17%, 15.80%, 6.74%, 26.15%, 40.11%]
# pos_weight = sqrt((N - N_pos) / N_pos)
CLASS_POS_WEIGHTS = tf.constant([1.486, 2.308, 3.720, 1.680, 1.222], dtype=tf.float32)


# ---------------------------------------------------------------------------
# Mathematical Loss Function Implementations
# ---------------------------------------------------------------------------
@tf.function
def loss_bce(y_true: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """Numerically stable standard Binary Cross-Entropy with logits."""
    per_element = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits)
    return tf.reduce_mean(per_element)


@tf.function
def loss_weighted_bce(y_true: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """Class-weighted BCE scaling positive loss by sqrt-inverse frequency."""
    per_element = tf.nn.weighted_cross_entropy_with_logits(
        labels=y_true, logits=logits, pos_weight=CLASS_POS_WEIGHTS
    )
    return tf.reduce_mean(per_element)


@tf.function
def loss_focal(y_true: tf.Tensor, logits: tf.Tensor, gamma: float = 2.0, alpha: float = 0.25) -> tf.Tensor:
    """
    Multi-label Focal Loss with logits (Lin et al., 2017).
    FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    p = tf.sigmoid(logits)
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits)
    p_t = y_true * p + (1.0 - y_true) * (1.0 - p)
    alpha_t = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)
    focal_weight = alpha_t * tf.pow(tf.maximum(1.0 - p_t, 0.0), gamma)
    loss = focal_weight * bce
    return tf.reduce_mean(loss)


@tf.function
def loss_asl(
    y_true: tf.Tensor,
    logits: tf.Tensor,
    gamma_neg: float = 4.0,
    gamma_pos: float = 0.0,
    clip_margin: float = 0.05,
    eps: float = 1e-7
) -> tf.Tensor:
    """
    Asymmetric Loss (ASL) for multi-label classification (Ridnik et al., ICCV 2021).
    Decouples positive and negative focusing with probability margin shift.
    """
    p = tf.sigmoid(logits)
    
    # Positive loss
    if gamma_pos > 0.0:
        pos_weight = tf.pow(tf.maximum(1.0 - p, 0.0), gamma_pos)
    else:
        pos_weight = 1.0
    loss_pos = - y_true * pos_weight * tf.math.log(tf.clip_by_value(p, eps, 1.0))
    
    # Negative loss with margin clipping
    p_neg = p
    if clip_margin > 0.0:
        p_neg = tf.maximum(p_neg - clip_margin, 0.0)
    neg_weight = tf.pow(p_neg, gamma_neg)
    loss_neg = - (1.0 - y_true) * neg_weight * tf.math.log(tf.clip_by_value(1.0 - p_neg, eps, 1.0))
    
    loss = loss_pos + loss_neg
    return tf.reduce_mean(loss)


def get_loss_fn(arm: str):
    if arm == "bce":
        return loss_bce
    elif arm == "weighted_bce":
        return loss_weighted_bce
    elif arm == "focal_loss":
        return loss_focal
    elif arm == "asymmetric_loss":
        return loss_asl
    else:
        raise ValueError(f"Unknown arm: {arm}")


# ---------------------------------------------------------------------------
# Architecture & Optimizer Setup
# ---------------------------------------------------------------------------
def build_model(seed: int) -> Tuple[keras.Model, keras.layers.Dense]:
    inputs = keras.Input(shape=(1024,), dtype=tf.float32, name="features")
    dense_layer = keras.layers.Dense(
        units=5,
        activation=None,
        use_bias=True,
        kernel_initializer=keras.initializers.GlorotUniform(seed=seed),
        bias_initializer=keras.initializers.Zeros(),
        name="dense"
    )
    logits = dense_layer(inputs)
    model = keras.Model(inputs=inputs, outputs=logits, name=f"head_seed{seed}")
    return model, dense_layer


def build_optimizer(lr: float = LEARNING_RATE) -> keras.optimizers.Optimizer:
    if hasattr(keras.optimizers, "legacy") and hasattr(keras.optimizers.legacy, "RMSprop"):
        return keras.optimizers.legacy.RMSprop(
            learning_rate=lr, rho=0.9, momentum=0.0, epsilon=1e-7, centered=False
        )
    return keras.optimizers.RMSprop(
        learning_rate=lr, rho=0.9, momentum=0.0, epsilon=1e-7, centered=False
    )


# ---------------------------------------------------------------------------
# Deterministic Batch Sequence Generator (Bit-Identical to B2)
# ---------------------------------------------------------------------------
def precompute_epoch_permutations(seed: int, n_samples: int, n_epochs: int = 4) -> Dict[int, np.ndarray]:
    """
    Precomputes the exact deterministic permutations for each epoch.
    Bit-identical to B2's get_batch_indices_for_step, but executes O(1) in the step loop.
    """
    perms = {}
    for epoch_idx in range(1, n_epochs + 1):
        epoch_rng = np.random.default_rng(seed + epoch_idx * 1000)
        perms[epoch_idx] = epoch_rng.permutation(n_samples)
    return perms



# ---------------------------------------------------------------------------
# Calibration & Metrics Helper Functions
# ---------------------------------------------------------------------------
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


def find_f1_optimal_thresholds(y_true: np.ndarray, probs: np.ndarray) -> List[float]:
    best_thresholds = []
    t_candidates = np.linspace(0.02, 0.98, 97)
    for c in range(y_true.shape[1]):
        yc = y_true[:, c]
        pc = probs[:, c]
        best_f1 = -1.0
        best_t = 0.50
        for t in t_candidates:
            pred = (pc >= t).astype(int)
            f1 = f1_score(yc, pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        best_thresholds.append(float(best_t))
    return best_thresholds


def compute_detailed_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: List[float],
    meta: Dict[str, Any] = None
) -> Dict[str, Any]:
    n_classes = y_true.shape[1]
    macro_metrics = {
        "roc_auc": [],
        "pr_auc": [],
        "f1": [],
        "precision": [],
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
        prec = precision_score(yc, pred, zero_division=0)
        f1 = f1_score(yc, pred, zero_division=0)
        brier = brier_score_loss(yc, pc)
        ece = compute_ece(yc, pc)
        auc = roc_auc_score(yc, pc) if len(np.unique(yc)) > 1 else np.nan
        ap = average_precision_score(yc, pc) if len(np.unique(yc)) > 1 else np.nan

        macro_metrics["roc_auc"].append(auc)
        macro_metrics["pr_auc"].append(ap)
        macro_metrics["f1"].append(f1)
        macro_metrics["precision"].append(prec)
        macro_metrics["sensitivity"].append(sens)
        macro_metrics["specificity"].append(spec)
        macro_metrics["brier"].append(brier)
        macro_metrics["ece"].append(ece)

        per_class[cname] = {
            "threshold": float(t),
            "roc_auc": float(auc),
            "pr_auc": float(ap),
            "f1": float(f1),
            "precision": float(prec),
            "sensitivity": float(sens),
            "specificity": float(spec),
            "brier": float(brier),
            "ece": float(ece),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
        }

    summary = {
        "macro_roc_auc": float(np.nanmean(macro_metrics["roc_auc"])),
        "macro_pr_auc": float(np.nanmean(macro_metrics["pr_auc"])),
        "macro_f1": float(np.mean(macro_metrics["f1"])),
        "macro_precision": float(np.mean(macro_metrics["precision"])),
        "macro_sensitivity": float(np.mean(macro_metrics["sensitivity"])),
        "macro_specificity": float(np.mean(macro_metrics["specificity"])),
        "macro_brier": float(np.mean(macro_metrics["brier"])),
        "macro_ece": float(np.mean(macro_metrics["ece"])),
        "per_class": per_class
    }

    # Demographic subgroup evaluations if metadata available
    if meta is not None and "Sex" in meta:
        sexes = np.array(meta["Sex"])
        sex_metrics = {}
        for s in ["Male", "Female"]:
            s_mask = (sexes == s)
            if np.sum(s_mask) > 10:
                s_aucs = [roc_auc_score(y_true[s_mask, c], probs[s_mask, c]) for c in range(5)]
                s_pr_aucs = [average_precision_score(y_true[s_mask, c], probs[s_mask, c]) for c in range(5)]
                sex_metrics[s] = {
                    "count": int(np.sum(s_mask)),
                    "macro_roc_auc": float(np.mean(s_aucs)),
                    "macro_pr_auc": float(np.mean(s_pr_aucs))
                }
        if "Male" in sex_metrics and "Female" in sex_metrics:
            summary["sex_auc_gap"] = abs(sex_metrics["Male"]["macro_roc_auc"] - sex_metrics["Female"]["macro_roc_auc"])
            summary["sex_pr_auc_gap"] = abs(sex_metrics["Male"]["macro_pr_auc"] - sex_metrics["Female"]["macro_pr_auc"])
        summary["by_sex"] = sex_metrics

    if meta is not None and "age_bin" in meta:
        age_bins = np.array(meta["age_bin"])
        age_metrics = {}
        for ab in ["0-40", "41-60", "61-75", ">75"]:
            ab_mask = (age_bins == ab)
            if np.sum(ab_mask) > 10:
                ab_aucs = [roc_auc_score(y_true[ab_mask, c], probs[ab_mask, c]) for c in range(5)]
                ab_pr_aucs = [average_precision_score(y_true[ab_mask, c], probs[ab_mask, c]) for c in range(5)]
                age_metrics[ab] = {
                    "count": int(np.sum(ab_mask)),
                    "macro_roc_auc": float(np.mean(ab_aucs)),
                    "macro_pr_auc": float(np.mean(ab_pr_aucs))
                }
        valid_aucs = [v["macro_roc_auc"] for v in age_metrics.values() if v.get("macro_roc_auc") is not None]
        if valid_aucs:
            summary["age_auc_gap"] = float(max(valid_aucs) - min(valid_aucs))
        summary["by_age_bin"] = age_metrics

    return summary


# ---------------------------------------------------------------------------
# Main Training & Evaluation Routine
# ---------------------------------------------------------------------------
def main():
    print("=" * 80)
    print("  FARMUR-CXR: PHASE B6 — ADVANCED LOSS-FUNCTION EXPERIMENTAL COMPARISON")
    print("=" * 80)
    print(f"Target Classes: {TARGET_CLASSES}")
    print(f"Arms: {ARMS}")
    print(f"Seeds: {SEEDS}")
    print(f"Total Updates per Model: {TOTAL_OPTIMIZER_STEPS:,} (Batch Size {BATCH_SIZE})")
    print("=" * 80 + "\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # 1. Load Data
    print("[1/4] Loading cached features and setting up patient cohorts...")
    t0 = time.time()
    with h5py.File(FEATURES_H5, "r") as f:
        all_splits = f["split"][:]
        train_idx = np.where(all_splits == b"train")[0]
        val_idx = np.where(all_splits == b"val")[0]

        train_feats = f["features"][train_idx]
        train_labels = f["labels"][train_idx].astype(np.float32)

        val_feats = f["features"][val_idx]
        val_labels = f["labels"][val_idx].astype(np.float32)
        val_paths = [p.decode("utf-8") if isinstance(p, bytes) else p for p in f["image_paths"][val_idx]]
        val_patients = [p.decode("utf-8") if isinstance(p, bytes) else p for p in f["patient_ids"][val_idx]]

    b3_df = pd.read_csv(B3_COHORT_CSV)
    b3_path_set = set(b3_df["Path"].tolist())

    is_eval = np.array([p in b3_path_set for p in val_paths])
    is_dev = ~is_eval

    dev_feats = val_feats[is_dev]
    dev_labels = val_labels[is_dev]
    dev_pids = set(np.array(val_patients)[is_dev])

    eval_feats = val_feats[is_eval]
    eval_labels = val_labels[is_eval]
    eval_pids = set(np.array(val_patients)[is_eval])

    print(f"  Feature loading completed in {time.time() - t0:.2f}s.")
    print(f"  Train:      N = {len(train_feats):,} samples")
    print(f"  Dev Cohort: N = {len(dev_feats):,} samples ({len(dev_pids)} unique patients)")
    print(f"  Eval Cohort:N = {len(eval_feats):,} samples ({len(eval_pids)} unique patients)")
    assert len(dev_pids.intersection(eval_pids)) == 0, "Patient leakage between dev and eval!"
    print("  Patient Disjointness Check: PASSED (0 overlap)\n")

    # Demographic metadata for evaluation cohort
    eval_meta = {
        "Sex": b3_df["Sex"].tolist(),
        "Age": b3_df["Age"].tolist(),
        "age_bin": b3_df["age_bin"].tolist()
    }

    n_train = len(train_feats)
    batches_per_epoch = int(np.ceil(n_train / BATCH_SIZE))

    # Data structures to accumulate results
    all_runs_summary = []
    per_class_records = []
    all_models_data = {}

    total_runs = len(ARMS) * len(SEEDS)
    current_run = 0

    # 2. Train Models
    print(f"[2/4] Executing training and evaluation across {total_runs} experimental configurations...")
    for arm in ARMS:
        loss_fn = get_loss_fn(arm)
        all_models_data[arm] = {}

        for seed in SEEDS:
            current_run += 1
            run_name = f"{arm}_seed{seed}"
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{run_name}_step{TOTAL_OPTIMIZER_STEPS}.weights.h5")
            print(f"\n--- [{current_run}/{total_runs}] Arm: {arm.upper()} | Seed: {seed} ---")

            model, dense_layer = build_model(seed=seed)
            optimizer = build_optimizer(lr=LEARNING_RATE)

            if os.path.exists(ckpt_path):
                print(f"  [Resume] Found existing checkpoint: {ckpt_path}. Loading weights...", flush=True)
                model.load_weights(ckpt_path)
                t_train = 0.0
            else:
                print(f"  [Train] Initiating training: {TOTAL_OPTIMIZER_STEPS:,} updates...", flush=True)
                t_train_start = time.time()
                epoch_perms = precompute_epoch_permutations(seed, n_train, n_epochs=4)

                @tf.function
                def train_step_tf(xb, yb):
                    with tf.GradientTape() as tape:
                        logits = model(xb, training=True)
                        loss = loss_fn(yb, logits)
                    grads = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(grads, model.trainable_variables))
                    return loss

                for step in range(TOTAL_OPTIMIZER_STEPS):
                    epoch_idx = (step // batches_per_epoch) + 1
                    batch_idx_in_epoch = step % batches_per_epoch
                    b_idx = epoch_perms[epoch_idx][batch_idx_in_epoch * BATCH_SIZE : (batch_idx_in_epoch + 1) * BATCH_SIZE]
                    xb = tf.convert_to_tensor(train_feats[b_idx], dtype=tf.float32)
                    yb = tf.convert_to_tensor(train_labels[b_idx], dtype=tf.float32)
                    step_loss = train_step_tf(xb, yb)

                    if (step + 1) % 5000 == 0 or (step + 1) == TOTAL_OPTIMIZER_STEPS:
                        print(f"    Step {step + 1:5d} / {TOTAL_OPTIMIZER_STEPS:5d} | Loss: {float(step_loss.numpy()):.4f}", flush=True)

                t_train = time.time() - t_train_start
                print(f"  [Train] Completed in {t_train:.1f}s ({TOTAL_OPTIMIZER_STEPS * BATCH_SIZE / t_train:.1f} samples/s)", flush=True)
                model.save_weights(ckpt_path)
                print(f"  [Save] Checkpoint saved: {ckpt_path}", flush=True)

            # Extract final weights
            W, b = dense_layer.get_weights()

            # Forward pass on Dev cohort
            dev_logits = np.dot(dev_feats, W) + b
            dev_probs = sigmoid(dev_logits)

            # Forward pass on Eval cohort
            eval_logits = np.dot(eval_feats, W) + b
            eval_probs = sigmoid(eval_logits)

            # Fit F1-optimal thresholds on Dev cohort
            opt_thresholds = find_f1_optimal_thresholds(dev_labels, dev_probs)
            univ_thresholds = [0.50] * 5

            # Evaluate on Dev Cohort (Universal 0.50)
            dev_metrics_univ = compute_detailed_metrics(dev_labels, dev_probs, univ_thresholds)
            # Evaluate on Eval Cohort (Universal 0.50)
            eval_metrics_univ = compute_detailed_metrics(eval_labels, eval_probs, univ_thresholds, eval_meta)
            # Evaluate on Eval Cohort (Dev-Fitted Optimal Thresholds)
            eval_metrics_opt = compute_detailed_metrics(eval_labels, eval_probs, opt_thresholds, eval_meta)

            print(f"  [Eval Results — Seed {seed}]")
            print(f"    Eval ROC-AUC:      {eval_metrics_univ['macro_roc_auc']:.4f}")
            print(f"    Eval PR-AUC:       {eval_metrics_univ['macro_pr_auc']:.4f}")
            print(f"    Eval F1 (Univ 0.5):{eval_metrics_univ['macro_f1']:.4f} (Sens: {eval_metrics_univ['macro_sensitivity']:.4f}, Spec: {eval_metrics_univ['macro_specificity']:.4f})")
            print(f"    Eval F1 (Dev-Opt): {eval_metrics_opt['macro_f1']:.4f} (Sens: {eval_metrics_opt['macro_sensitivity']:.4f}, Spec: {eval_metrics_opt['macro_specificity']:.4f})")
            print(f"    Eval ECE:          {eval_metrics_univ['macro_ece']:.4f} | Brier: {eval_metrics_univ['macro_brier']:.4f}")
            print(f"    Sex AUC Gap:       {eval_metrics_univ.get('sex_auc_gap', 0.0):.4f} | Age AUC Gap: {eval_metrics_univ.get('age_auc_gap', 0.0):.4f}")

            # Save predictions CSV for Eval cohort
            preds_df = pd.DataFrame({
                "cohort_sample_index": b3_df["cohort_sample_index"],
                "Path": b3_df["Path"],
                "patient_id": b3_df["patient_id"],
                "Sex": b3_df["Sex"],
                "Age": b3_df["Age"],
                "age_bin": b3_df["age_bin"]
            })
            for c, cname in enumerate(TARGET_CLASSES):
                preds_df[f"label_{cname}"] = eval_labels[:, c].astype(int)
                preds_df[f"logit_{cname}"] = eval_logits[:, c]
                preds_df[f"prob_{cname}"] = eval_probs[:, c]
                preds_df[f"pred_univ_{cname}"] = (eval_probs[:, c] >= 0.50).astype(int)
                preds_df[f"pred_opt_{cname}"] = (eval_probs[:, c] >= opt_thresholds[c]).astype(int)

            eval_preds_path = os.path.join(OUTPUT_DIR, f"{run_name}_eval_predictions.csv")
            preds_df.to_csv(eval_preds_path, index=False)

            # Store summary row
            all_runs_summary.append({
                "arm": arm,
                "seed": seed,
                "train_time_sec": round(t_train, 2),
                # Dev cohort metrics
                "dev_macro_roc_auc": round(dev_metrics_univ["macro_roc_auc"], 4),
                "dev_macro_pr_auc": round(dev_metrics_univ["macro_pr_auc"], 4),
                "dev_macro_f1_univ": round(dev_metrics_univ["macro_f1"], 4),
                "dev_macro_ece": round(dev_metrics_univ["macro_ece"], 4),
                "dev_macro_brier": round(dev_metrics_univ["macro_brier"], 4),
                # Eval cohort metrics (Universal 0.50)
                "eval_macro_roc_auc": round(eval_metrics_univ["macro_roc_auc"], 4),
                "eval_macro_pr_auc": round(eval_metrics_univ["macro_pr_auc"], 4),
                "eval_macro_f1_univ": round(eval_metrics_univ["macro_f1"], 4),
                "eval_macro_prec_univ": round(eval_metrics_univ["macro_precision"], 4),
                "eval_macro_sens_univ": round(eval_metrics_univ["macro_sensitivity"], 4),
                "eval_macro_spec_univ": round(eval_metrics_univ["macro_specificity"], 4),
                "eval_macro_ece": round(eval_metrics_univ["macro_ece"], 4),
                "eval_macro_brier": round(eval_metrics_univ["macro_brier"], 4),
                # Eval cohort metrics (Dev-Optimized Thresholds)
                "eval_macro_f1_opt": round(eval_metrics_opt["macro_f1"], 4),
                "eval_macro_prec_opt": round(eval_metrics_opt["macro_precision"], 4),
                "eval_macro_sens_opt": round(eval_metrics_opt["macro_sensitivity"], 4),
                "eval_macro_spec_opt": round(eval_metrics_opt["macro_specificity"], 4),
                # Fairness gaps
                "eval_sex_auc_gap": round(eval_metrics_univ.get("sex_auc_gap", 0.0), 4),
                "eval_age_auc_gap": round(eval_metrics_univ.get("age_auc_gap", 0.0), 4)
            })

            # Store per-class records
            for cname in TARGET_CLASSES:
                pu = eval_metrics_univ["per_class"][cname]
                po = eval_metrics_opt["per_class"][cname]
                per_class_records.append({
                    "arm": arm,
                    "seed": seed,
                    "pathology": cname,
                    "opt_threshold": round(po["threshold"], 4),
                    "roc_auc": round(pu["roc_auc"], 4),
                    "pr_auc": round(pu["pr_auc"], 4),
                    "f1_univ": round(pu["f1"], 4),
                    "sens_univ": round(pu["sensitivity"], 4),
                    "spec_univ": round(pu["specificity"], 4),
                    "f1_opt": round(po["f1"], 4),
                    "sens_opt": round(po["sensitivity"], 4),
                    "spec_opt": round(po["specificity"], 4),
                    "ece": round(pu["ece"], 4),
                    "brier": round(pu["brier"], 4)
                })

            all_models_data[arm][seed] = {
                "eval_metrics_univ": eval_metrics_univ,
                "eval_metrics_opt": eval_metrics_opt,
                "opt_thresholds": opt_thresholds
            }

    # 3. Statistical Significance Testing vs. Baseline BCE
    print("\n[3/4] Performing paired statistical significance tests vs. Baseline BCE across 5 seeds...")
    stat_tests = {}
    summary_df = pd.DataFrame(all_runs_summary)

    test_metrics = [
        "eval_macro_roc_auc",
        "eval_macro_pr_auc",
        "eval_macro_f1_univ",
        "eval_macro_f1_opt",
        "eval_macro_ece",
        "eval_macro_brier",
        "eval_sex_auc_gap",
        "eval_age_auc_gap"
    ]

    bce_df = summary_df[summary_df["arm"] == "bce"].sort_values("seed").reset_index(drop=True)

    for arm in ["weighted_bce", "focal_loss", "asymmetric_loss"]:
        arm_df = summary_df[summary_df["arm"] == arm].sort_values("seed").reset_index(drop=True)
        stat_tests[arm] = {}

        for m in test_metrics:
            diffs = arm_df[m].to_numpy() - bce_df[m].to_numpy()
            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
            se_diff = std_diff / np.sqrt(len(diffs))
            # 95% CI using t-distribution with df = 4
            t_crit = stats.t.ppf(0.975, df=4)
            ci_lower = mean_diff - t_crit * se_diff
            ci_upper = mean_diff + t_crit * se_diff

            # Paired t-test
            t_stat, t_pval = stats.ttest_rel(arm_df[m], bce_df[m])
            # Wilcoxon signed rank test
            try:
                w_stat, w_pval = stats.wilcoxon(arm_df[m], bce_df[m])
            except Exception:
                w_stat, w_pval = np.nan, np.nan

            stat_tests[arm][m] = {
                "mean_diff": round(mean_diff, 4),
                "std_diff": round(std_diff, 4),
                "se_diff": round(se_diff, 4),
                "ci_95": [round(float(ci_lower), 4), round(float(ci_upper), 4)],
                "t_stat": round(float(t_stat), 4) if not np.isnan(t_stat) else None,
                "t_pval": round(float(t_pval), 6) if not np.isnan(t_pval) else None,
                "wilcoxon_stat": round(float(w_stat), 4) if not np.isnan(w_stat) else None,
                "wilcoxon_pval": round(float(w_pval), 6) if not np.isnan(w_pval) else None,
                "significant_p05": bool(t_pval < 0.05) if not np.isnan(t_pval) else False
            }

    # 4. Save Deliverables
    print("\n[4/4] Writing structured deliverables...")
    summary_csv_path = os.path.join(OUTPUT_DIR, "b6_loss_comparison.csv")
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"  Summary comparison CSV: {summary_csv_path}")

    per_class_df = pd.DataFrame(per_class_records)
    per_class_csv_path = os.path.join(OUTPUT_DIR, "b6_per_class_metrics.csv")
    per_class_df.to_csv(per_class_csv_path, index=False)
    print(f"  Per-class metrics CSV:  {per_class_csv_path}")

    stat_json_path = os.path.join(OUTPUT_DIR, "b6_statistical_tests.json")
    with open(stat_json_path, "w") as f:
        json.dump(stat_tests, f, indent=2)
    print(f"  Statistical tests JSON: {stat_json_path}")

    # Compute aggregate 5-seed statistics per arm
    agg_summary = {}
    for arm in ARMS:
        sub = summary_df[summary_df["arm"] == arm]
        agg_summary[arm] = {
            "eval_macro_roc_auc": f"{sub['eval_macro_roc_auc'].mean():.4f} +/- {sub['eval_macro_roc_auc'].std():.4f}",
            "eval_macro_pr_auc": f"{sub['eval_macro_pr_auc'].mean():.4f} +/- {sub['eval_macro_pr_auc'].std():.4f}",
            "eval_macro_f1_univ": f"{sub['eval_macro_f1_univ'].mean():.4f} +/- {sub['eval_macro_f1_univ'].std():.4f}",
            "eval_macro_sens_univ": f"{sub['eval_macro_sens_univ'].mean():.4f} +/- {sub['eval_macro_sens_univ'].std():.4f}",
            "eval_macro_spec_univ": f"{sub['eval_macro_spec_univ'].mean():.4f} +/- {sub['eval_macro_spec_univ'].std():.4f}",
            "eval_macro_f1_opt": f"{sub['eval_macro_f1_opt'].mean():.4f} +/- {sub['eval_macro_f1_opt'].std():.4f}",
            "eval_macro_sens_opt": f"{sub['eval_macro_sens_opt'].mean():.4f} +/- {sub['eval_macro_sens_opt'].std():.4f}",
            "eval_macro_spec_opt": f"{sub['eval_macro_spec_opt'].mean():.4f} +/- {sub['eval_macro_spec_opt'].std():.4f}",
            "eval_macro_ece": f"{sub['eval_macro_ece'].mean():.4f} +/- {sub['eval_macro_ece'].std():.4f}",
            "eval_macro_brier": f"{sub['eval_macro_brier'].mean():.4f} +/- {sub['eval_macro_brier'].std():.4f}",
            "eval_sex_auc_gap": f"{sub['eval_sex_auc_gap'].mean():.4f} +/- {sub['eval_sex_auc_gap'].std():.4f}",
            "eval_age_auc_gap": f"{sub['eval_age_auc_gap'].mean():.4f} +/- {sub['eval_age_auc_gap'].std():.4f}"
        }

    agg_json_path = os.path.join(OUTPUT_DIR, "b6_aggregate_summary.json")
    with open(agg_json_path, "w") as f:
        json.dump(agg_summary, f, indent=2)
    print(f"  Aggregate summary JSON: {agg_json_path}")

    print("\n" + "=" * 80)
    print("  PHASE B6 EXPERIMENTAL RUN COMPLETED SUCCESSFULLY")
    print("=" * 80)
    for arm, metrics in agg_summary.items():
        print(f"\nArm: {arm.upper()}")
        for k, v in metrics.items():
            print(f"  {k:22s}: {v}")


if __name__ == "__main__":
    main()
