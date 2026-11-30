#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B2 Controlled Loss-Function Training Engine
============================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Purpose:
--------
Execute a scientifically controlled experiment comparing:
  - Arm B2-A: Original Macro Soft-F1 Loss (B0 baseline)
  - Arm B2-B: Numerically Stable Binary Cross-Entropy (BCE) with Logits

Experimental Invariants & Strict Controls:
------------------------------------------
1. Feature Cache:
   - Identical pre-computed DenseNet-121 1024-d pooled features
     from data/features/b2_densenet121_features.h5.
2. Architecture:
   - Single linear Dense(5) head: 5,120 weights + 5 biases = 5,125 trainable parameters.
3. Initialization:
   - For a given random seed s in {42, 43, 44, 45, 46}, Dense weights are initialized
     identically using GlorotUniform(seed=s) and Zeros() for bias.
4. Batch Sequencing:
   - Mini-batch ordering is bit-identical between B2-A and B2-B for each paired seed.
5. Training Budget:
   - Exactly 23,880 optimizer updates per arm (batch size 16), matching B0's 23,880 steps.
   - On the 162,155-sample training partition, this corresponds to ~2.356 epochs.
6. Optimizer:
   - Legacy RMSprop (lr=0.001, rho=0.9, momentum=0.0, epsilon=1e-7, centered=False).
7. Epistemic Separation:
   - Internal Validation (N=28,872): Primary held-out evaluation benchmark.
   - Official Validation (N=202): External anchor for historical comparison with B0/B1/B1-R;
     strictly treated as a previously inspected reference, not an untouched test set.
"""

import os
import sys
import time
import json
import argparse
import hashlib
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
import h5py
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix

# Set TensorFlow / Keras environment
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import tf_keras as keras

# ---------------------------------------------------------------------------
# Project Constants & Default Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FEATURES_H5: str = os.path.join(PROJECT_ROOT, "data", "features", "b2_densenet121_features.h5")
DEFAULT_SPLIT_CSV: str = os.path.join(PROJECT_ROOT, "data", "splits", "b2_train_val_split.csv")
DEFAULT_TRAIN_CSV: str = "/Users/aady/Downloads/archive/train.csv"
DEFAULT_VALID_CSV: str = "/Users/aady/Downloads/archive/valid.csv"
DEFAULT_OUTPUT_DIR: str = os.path.join(PROJECT_ROOT, "results", "b2")
DEFAULT_CHECKPOINT_DIR: str = os.path.join(PROJECT_ROOT, "checkpoints", "b2")
DEFAULT_EXPERIMENT_LOG: str = os.path.join(PROJECT_ROOT, "results", "experiment_log.csv")

TARGET_CLASSES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]

TOTAL_OPTIMIZER_STEPS: int = 23880
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_LR: float = 0.001
DEFAULT_RHO: float = 0.9
DEFAULT_EPSILON: float = 1e-7


# ---------------------------------------------------------------------------
# Mathematical Loss Function Implementations
# ---------------------------------------------------------------------------
@tf.function
def macro_soft_f1_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Compute macro soft F1-score as cost: 1 - mean(soft_f1 across classes).
    Exact implementation from B0 notebook (cell 25).
    Operates on continuous probabilities y_pred in (0, 1).
    """
    y = tf.cast(y_true, tf.float32)
    y_hat = tf.cast(y_pred, tf.float32)
    tp = tf.reduce_sum(y_hat * y, axis=0)
    fp = tf.reduce_sum(y_hat * (1.0 - y), axis=0)
    fn = tf.reduce_sum((1.0 - y_hat) * y, axis=0)
    soft_f1 = (2.0 * tp) / (2.0 * tp + fn + fp + 1e-16)
    cost = 1.0 - soft_f1
    macro_cost = tf.reduce_mean(cost)
    return macro_cost


@tf.function
def bce_with_logits_loss(y_true: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """
    Numerically stable multi-label Binary Cross-Entropy with logits.
    Uses log-sum-exp stabilization: max(z, 0) - z*y + log(1 + exp(-abs(z))).
    Operates on raw unbounded logits z in R^5.
    """
    y = tf.cast(y_true, tf.float32)
    z = tf.cast(logits, tf.float32)
    per_element_loss = tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z)
    return tf.reduce_mean(per_element_loss)


# ---------------------------------------------------------------------------
# Linear Head Architecture & Initialization
# ---------------------------------------------------------------------------
def build_linear_head(arm: str, seed: int) -> Tuple[keras.Model, keras.layers.Dense]:
    """
    Builds the single linear Dense(5) classification head.
    
    Both arms use identical GlorotUniform(seed=seed) kernel initialization
    and Zeros() bias initialization.
    
    Returns:
        model: keras.Model taking (1024,) features as input.
        dense_layer: the underlying Dense layer.
    """
    inputs = keras.Input(shape=(1024,), dtype=tf.float32, name="pooled_features")
    dense_layer = keras.layers.Dense(
        units=5,
        activation=None,  # Always output raw logits z for direct telemetry
        use_bias=True,
        kernel_initializer=keras.initializers.GlorotUniform(seed=seed),
        bias_initializer=keras.initializers.Zeros(),
        name="dense_classification_head"
    )
    logits = dense_layer(inputs)
    
    if arm == "b2_a":
        # Arm B2-A: Sigmoid probability output for Macro Soft-F1
        probs = tf.sigmoid(logits, name="sigmoid_output")
        model = keras.Model(inputs=inputs, outputs=[logits, probs], name="head_b2_a_soft_f1")
    elif arm == "b2_b":
        # Arm B2-B: Raw logits output for BCE
        probs = tf.sigmoid(logits, name="sigmoid_eval")
        model = keras.Model(inputs=inputs, outputs=[logits, probs], name="head_b2_b_bce")
    else:
        raise ValueError(f"Unknown arm: {arm}. Must be 'b2_a' or 'b2_b'.")
        
    return model, dense_layer


def build_optimizer(lr: float = DEFAULT_LR, rho: float = DEFAULT_RHO, epsilon: float = DEFAULT_EPSILON) -> keras.optimizers.Optimizer:
    """
    Instantiates RMSprop matching B0 configuration.
    Uses legacy.RMSprop to run at full speed on macOS Apple Silicon without M1 warnings.
    """
    if hasattr(keras.optimizers, "legacy") and hasattr(keras.optimizers.legacy, "RMSprop"):
        return keras.optimizers.legacy.RMSprop(
            learning_rate=lr,
            rho=rho,
            momentum=0.0,
            epsilon=epsilon,
            centered=False
        )
    return keras.optimizers.RMSprop(
        learning_rate=lr,
        rho=rho,
        momentum=0.0,
        epsilon=epsilon,
        centered=False
    )


# ---------------------------------------------------------------------------
# Data Loading & Partitioning
# ---------------------------------------------------------------------------
def load_dataset(features_h5_path: str, split_csv_path: str, train_csv_path: str) -> Dict[str, Any]:
    """
    Loads pre-computed features and labels into memory for fast, deterministic training.
    Validates patient disjointness and partitions train vs internal validation.
    """
    print(f"[Data] Loading feature cache from: {features_h5_path}")
    if not os.path.exists(features_h5_path):
        raise FileNotFoundError(f"Features cache not found: {features_h5_path}")
    if not os.path.exists(split_csv_path):
        raise FileNotFoundError(f"Split CSV not found: {split_csv_path}")

    split_df = pd.read_csv(split_csv_path)
    train_mask = (split_df["split"] == "train").to_numpy()
    val_mask = (split_df["split"] == "val").to_numpy()

    n_train = int(np.sum(train_mask))
    n_val = int(np.sum(val_mask))
    print(f"[Data] Partition counts: {n_train:,} Train images, {n_val:,} Internal Validation images")
    assert n_train == 162155, f"Expected 162,155 train samples, got {n_train}"
    assert n_val == 28872, f"Expected 28,872 val samples, got {n_val}"

    # Verify disjoint patients
    train_pids = set(split_df.loc[train_mask, "patient_id"])
    val_pids = set(split_df.loc[val_mask, "patient_id"])
    overlap = train_pids.intersection(val_pids)
    assert len(overlap) == 0, f"Critical error: {len(overlap)} overlapping patients between train and val!"
    print(f"[Data] Patient disjointness verified: 0 overlapping patients ({len(train_pids):,} train, {len(val_pids):,} val)")

    with h5py.File(features_h5_path, "r") as h5:
        print("[Data] Reading feature arrays into memory...")
        t0 = time.time()
        all_features = h5["features"][:]
        all_labels = h5["labels"][:]
        print(f"[Data] Features loaded in {time.time() - t0:.2f}s. Shape: {all_features.shape}, dtype: {all_features.dtype}")

    # Split arrays
    train_features = all_features[train_mask]
    train_labels = all_labels[train_mask].astype(np.float32)
    val_features = all_features[val_mask]
    val_labels = all_labels[val_mask].astype(np.float32)

    # Load demographic metadata for internal validation
    val_meta = {}
    if os.path.exists(train_csv_path):
        print(f"[Data] Loading demographic metadata from: {train_csv_path}")
        raw_df = pd.read_csv(train_csv_path, usecols=["Path", "Sex", "Age", "Frontal/Lateral"])
        raw_frontal = raw_df[raw_df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)
        val_frontal = raw_frontal[val_mask].reset_index(drop=True)
        
        # Age binning (<40, 41-60, 61-75, >75)
        ages = val_frontal["Age"].fillna(-1).to_numpy()
        age_bins = []
        for a in ages:
            if a < 0:
                age_bins.append("Unknown")
            elif a <= 40:
                age_bins.append("0-40")
            elif a <= 60:
                age_bins.append("41-60")
            elif a <= 75:
                age_bins.append("61-75")
            else:
                age_bins.append(">75")
                
        val_meta["Sex"] = val_frontal["Sex"].fillna("Unknown").tolist()
        val_meta["Age"] = ages.tolist()
        val_meta["age_bin"] = age_bins

    return {
        "train_features": train_features,
        "train_labels": train_labels,
        "val_features": val_features,
        "val_labels": val_labels,
        "val_meta": val_meta,
        "n_train": n_train,
        "n_val": n_val
    }


# ---------------------------------------------------------------------------
# Evaluation & Metric Diagnostics
# ---------------------------------------------------------------------------
def evaluate_model(
    model: keras.Model,
    dense_layer: keras.layers.Dense,
    optimizer: keras.optimizers.Optimizer,
    features: np.ndarray,
    labels: np.ndarray,
    meta: Dict[str, Any],
    batch_size: int = 1024
) -> Dict[str, Any]:
    """
    Computes comprehensive evaluation metrics on a feature cohort:
      - Continuous pre-sigmoid logits (min, 10th, median, mean, 90th, max, std)
      - Probabilities and saturation frequencies (% >= 0.99, % <= 0.01, % exact 1.0)
      - Per-class and Macro ROC-AUC from logits and from probabilities
      - Per-class and Macro F1, Precision, Sensitivity, Specificity
      - Macro Soft-F1 cost and Binary Cross-Entropy loss
      - RMSprop second-moment accumulators (v_W, v_b per class)
      - Demographic subgroup metrics (Sex, Age) and disparity gaps
    """
    n_samples = len(features)
    logits_list = []
    probs_list = []

    # Forward pass in batches to preserve low memory overhead
    for i in range(0, n_samples, batch_size):
        batch_feat = tf.convert_to_tensor(features[i:i + batch_size], dtype=tf.float32)
        batch_logits, batch_probs = model(batch_feat, training=False)
        logits_list.append(batch_logits.numpy())
        probs_list.append(batch_probs.numpy())

    logits = np.concatenate(logits_list, axis=0)  # (N, 5)
    probs = np.concatenate(probs_list, axis=0)    # (N, 5)

    # Losses
    t_labels = tf.convert_to_tensor(labels, dtype=tf.float32)
    t_probs = tf.convert_to_tensor(probs, dtype=tf.float32)
    t_logits = tf.convert_to_tensor(logits, dtype=tf.float32)
    val_soft_f1_cost = float(macro_soft_f1_loss(t_labels, t_probs).numpy())
    val_bce_loss = float(bce_with_logits_loss(t_labels, t_logits).numpy())

    # Optimizer accumulator extraction
    v_W_per_class = [0.0] * 5
    v_b_per_class = [0.0] * 5
    try:
        opt_vars = optimizer.variables() if hasattr(optimizer, "variables") else optimizer.weights
        for v in opt_vars:
            name = v.name.lower()
            if "kernel" in name and ("rms" in name or "velocity" in name):
                arr = v.numpy()  # (1024, 5)
                v_W_per_class = [float(np.mean(arr[:, c])) for c in range(5)]
            elif "bias" in name and ("rms" in name or "velocity" in name):
                arr = v.numpy()  # (5,)
                v_b_per_class = [float(arr[c]) for c in range(5)]
    except Exception as e:
        print(f"[Warning] Could not extract optimizer variables: {e}")

    per_class_metrics: Dict[str, Any] = {}
    macro_auc_logit_list = []
    macro_auc_prob_list = []
    macro_f1_list = []

    for c, cname in enumerate(TARGET_CLASSES):
        y_true = labels[:, c]
        z_col = logits[:, c]
        p_col = probs[:, c]
        pred_col = (p_col >= 0.5).astype(int)

        # ROC-AUC from logits
        try:
            auc_logit = float(roc_auc_score(y_true, z_col))
            macro_auc_logit_list.append(auc_logit)
        except Exception:
            auc_logit = None

        # ROC-AUC from probabilities
        try:
            auc_prob = float(roc_auc_score(y_true, p_col))
            macro_auc_prob_list.append(auc_prob)
        except Exception:
            auc_prob = None

        # Binary metrics at 0.5 threshold
        f1 = float(f1_score(y_true, pred_col, zero_division=0))
        prec = float(precision_score(y_true, pred_col, zero_division=0))
        rec = float(recall_score(y_true, pred_col, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_true, pred_col, labels=[0, 1]).ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        macro_f1_list.append(f1)

        # Saturation stats
        pct_high_sat = float(np.mean(p_col >= 0.99) * 100.0)
        pct_low_sat = float(np.mean(p_col <= 0.01) * 100.0)
        pct_exact_one = float(np.mean(p_col == 1.0) * 100.0)

        # Logit distribution stats
        per_class_metrics[cname] = {
            "prevalence": float(np.mean(y_true)),
            "roc_auc_logit": auc_logit,
            "roc_auc_prob": auc_prob,
            "f1": f1,
            "precision": prec,
            "sensitivity": rec,
            "specificity": spec,
            "pct_high_saturation": pct_high_sat,
            "pct_low_saturation": pct_low_sat,
            "pct_exact_1_0": pct_exact_one,
            "logit_stats": {
                "min": float(np.min(z_col)),
                "p10": float(np.percentile(z_col, 10)),
                "median": float(np.median(z_col)),
                "mean": float(np.mean(z_col)),
                "p90": float(np.percentile(z_col, 90)),
                "max": float(np.max(z_col)),
                "std": float(np.std(z_col))
            },
            "prob_stats": {
                "min": float(np.min(p_col)),
                "median": float(np.median(p_col)),
                "mean": float(np.mean(p_col)),
                "max": float(np.max(p_col)),
                "std": float(np.std(p_col))
            },
            "optimizer_accumulators": {
                "mean_v_W": v_W_per_class[c],
                "v_b": v_b_per_class[c]
            }
        }

    macro_auc_logit = float(np.mean(macro_auc_logit_list)) if macro_auc_logit_list else None
    macro_auc_prob = float(np.mean(macro_auc_prob_list)) if macro_auc_prob_list else None
    macro_f1 = float(np.mean(macro_f1_list))

    # Demographic Subgroups
    demo_fairness = {}
    if meta and "Sex" in meta:
        sexes = np.array(meta["Sex"])
        sex_metrics = {}
        for s in ["Male", "Female"]:
            s_mask = (sexes == s)
            if np.sum(s_mask) > 10:
                s_aucs = []
                for c in range(5):
                    try:
                        s_aucs.append(roc_auc_score(labels[s_mask, c], probs[s_mask, c]))
                    except Exception:
                        pass
                sex_metrics[s] = {
                    "count": int(np.sum(s_mask)),
                    "macro_auc": float(np.mean(s_aucs)) if s_aucs else None
                }
        if "Male" in sex_metrics and "Female" in sex_metrics and sex_metrics["Male"]["macro_auc"] and sex_metrics["Female"]["macro_auc"]:
            demo_fairness["sex_auc_gap"] = abs(sex_metrics["Male"]["macro_auc"] - sex_metrics["Female"]["macro_auc"])
        demo_fairness["by_sex"] = sex_metrics

    if meta and "age_bin" in meta:
        age_bins = np.array(meta["age_bin"])
        age_metrics = {}
        for ab in ["0-40", "41-60", "61-75", ">75"]:
            ab_mask = (age_bins == ab)
            if np.sum(ab_mask) > 10:
                ab_aucs = []
                for c in range(5):
                    try:
                        ab_aucs.append(roc_auc_score(labels[ab_mask, c], probs[ab_mask, c]))
                    except Exception:
                        pass
                age_metrics[ab] = {
                    "count": int(np.sum(ab_mask)),
                    "macro_auc": float(np.mean(ab_aucs)) if ab_aucs else None
                }
        valid_aucs = [v["macro_auc"] for v in age_metrics.values() if v.get("macro_auc") is not None]
        if valid_aucs:
            demo_fairness["age_auc_gap"] = max(valid_aucs) - min(valid_aucs)
        demo_fairness["by_age_bin"] = age_metrics

    return {
        "n_samples": n_samples,
        "macro_soft_f1_cost": val_soft_f1_cost,
        "val_bce_loss": val_bce_loss,
        "macro_roc_auc_logit": macro_auc_logit,
        "macro_roc_auc_prob": macro_auc_prob,
        "macro_f1": macro_f1,
        "per_class": per_class_metrics,
        "demographic_fairness": demo_fairness
    }


# ---------------------------------------------------------------------------
# Deterministic Batch Sequence Generator
# ---------------------------------------------------------------------------
def get_batch_indices_for_step(
    step: int,
    seed: int,
    n_samples: int,
    batch_size: int,
    batches_per_epoch: int
) -> Tuple[int, int, np.ndarray]:
    """
    Deterministically computes (epoch_idx, batch_idx_in_epoch, sample_indices)
    for any global step in [0, total_steps).
    Guarantees that uninterrupted and resumed runs receive the exact same mini-batch.
    """
    epoch_idx = (step // batches_per_epoch) + 1
    batch_idx_in_epoch = step % batches_per_epoch
    epoch_rng = np.random.default_rng(seed + epoch_idx * 1000)
    shuffled_indices = epoch_rng.permutation(n_samples)
    batch_indices = shuffled_indices[batch_idx_in_epoch * batch_size : (batch_idx_in_epoch + 1) * batch_size]
    return epoch_idx, batch_idx_in_epoch, batch_indices


# ---------------------------------------------------------------------------
# Checkpoint Saving & Recovery
# ---------------------------------------------------------------------------
def compute_file_sha256(filepath: str) -> str:
    """Computes SHA256 checksum of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint_atomic(
    checkpoint_dir: str,
    arm: str,
    seed: int,
    step: int,
    epoch: float,
    model: keras.Model,
    dense_layer: keras.layers.Dense,
    optimizer: keras.optimizers.Optimizer,
    metrics: Dict[str, Any],
    batches_per_epoch: int
) -> str:
    """
    Saves weights, optimizer accumulators/iteration, and execution state
    atomically with full transactional consistency.
    Computes cryptographic SHA256 checksums of weights and optimizer state,
    and commits a verified state record as the atomic commit marker.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    base_prefix = f"{arm}_seed{seed}_step{step}"
    weights_path = os.path.join(checkpoint_dir, f"{base_prefix}.weights.h5")
    opt_path = os.path.join(checkpoint_dir, f"{base_prefix}.optimizer.npz")
    state_path = os.path.join(checkpoint_dir, f"{base_prefix}_state.json")

    tmp_weights_path = os.path.join(checkpoint_dir, f"{base_prefix}.tmp.weights.h5")
    tmp_opt_path = os.path.join(checkpoint_dir, f"{base_prefix}.tmp.optimizer.npz")
    tmp_state_path = os.path.join(checkpoint_dir, f"{base_prefix}.tmp_state.json")

    # 1. Save weights via model and atomically replace
    model.save_weights(tmp_weights_path)
    os.replace(tmp_weights_path, weights_path)
    weights_sha256 = compute_file_sha256(weights_path)

    # 2. Save full optimizer state (iteration, kernel RMS, bias RMS) and atomically replace
    kernel_rms = optimizer.get_slot(dense_layer.kernel, "rms").numpy()
    bias_rms = optimizer.get_slot(dense_layer.bias, "rms").numpy()
    iter_val = int(optimizer.iterations.numpy())

    np.savez(
        tmp_opt_path,
        iterations=iter_val,
        kernel_rms=kernel_rms,
        bias_rms=bias_rms
    )
    os.replace(tmp_opt_path, opt_path)
    opt_sha256 = compute_file_sha256(opt_path)

    # 3. Save state metadata with commit marker and SHA256 integrity manifest
    W, b = dense_layer.get_weights()
    next_epoch_idx = (step // batches_per_epoch) + 1
    next_batch_idx_in_epoch = step % batches_per_epoch
    state_data = {
        "checkpoint_version": 2,
        "commit_status": "COMMITTED",
        "arm": arm,
        "seed": seed,
        "global_step": step,  # Number of completed updates == 0-based index of next update
        "completed_updates": step,
        "next_step_index": step,
        "epoch": round(epoch, 4),
        "epoch_idx": next_epoch_idx,
        "batch_idx_in_epoch": next_batch_idx_in_epoch,
        "batches_per_epoch": batches_per_epoch,
        "optimizer_iterations": iter_val,
        "weights_file": os.path.basename(weights_path),
        "weights_sha256": weights_sha256,
        "optimizer_file": os.path.basename(opt_path),
        "optimizer_sha256": opt_sha256,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "weight_norms": {
            "kernel_norm": float(np.linalg.norm(W)),
            "bias_norm": float(np.linalg.norm(b)),
            "kernel_rms_norm": float(np.linalg.norm(kernel_rms)),
            "bias_rms_norm": float(np.linalg.norm(bias_rms))
        },
        "evaluation_summary": {
            "macro_auc_logit": metrics.get("macro_roc_auc_logit"),
            "macro_auc_prob": metrics.get("macro_roc_auc_prob"),
            "macro_f1": metrics.get("macro_f1"),
            "macro_soft_f1_cost": metrics.get("macro_soft_f1_cost"),
            "val_bce_loss": metrics.get("val_bce_loss")
        }
    }
    with open(tmp_state_path, "w") as f:
        json.dump(state_data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_state_path, state_path)

    print(f"[Checkpoint] Atomically committed complete checkpoint at step {step:,}:")
    print(f"             Weights: {weights_path} (SHA256: {weights_sha256[:12]}...)")
    print(f"             Optimizer State: {opt_path} (iterations={iter_val}, SHA256: {opt_sha256[:12]}...)")
    print(f"             Execution State: {state_path}")
    return weights_path


def load_checkpoint_if_exists(
    checkpoint_dir: str,
    arm: str,
    seed: int,
    model: keras.Model,
    dense_layer: keras.layers.Dense,
    optimizer: keras.optimizers.Optimizer
) -> Tuple[int, Optional[Dict[str, Any]]]:
    """
    Scans for the latest valid checkpoint for the given arm and seed.
    Verifies full transactional integrity across weights, optimizer state,
    and metadata manifest (including SHA256 checksums and iteration consistency).
    If a candidate checkpoint is incomplete or corrupted, logs a warning and
    safely falls back to the previous valid checkpoint (or 0 if none exist).
    Returns (latest_step, state_dict) or (0, None) if none exists.
    """
    if not os.path.exists(checkpoint_dir):
        return 0, None

    # Clean up any leftover temporary files (.tmp.*) from aborted writes
    for fname in os.listdir(checkpoint_dir):
        if fname.startswith(f"{arm}_seed{seed}") and ".tmp" in fname:
            try:
                os.remove(os.path.join(checkpoint_dir, fname))
                print(f"[Checkpoint Clean] Removed orphaned temporary file: {fname}")
            except Exception:
                pass

    matching_states = []
    prefix = f"{arm}_seed{seed}_step"
    for fname in os.listdir(checkpoint_dir):
        if fname.startswith(prefix) and fname.endswith("_state.json"):
            try:
                step_str = fname[len(prefix):-len("_state.json")]
                step_val = int(step_str)
                matching_states.append((step_val, fname))
            except ValueError:
                continue

    if not matching_states:
        return 0, None

    # Sort descending by step number: evaluate most recent candidate first
    matching_states.sort(key=lambda x: x[0], reverse=True)

    for cand_step, state_fname in matching_states:
        base_prefix = f"{arm}_seed{seed}_step{cand_step}"
        state_file = os.path.join(checkpoint_dir, state_fname)
        weights_file = os.path.join(checkpoint_dir, f"{base_prefix}.weights.h5")
        opt_file = os.path.join(checkpoint_dir, f"{base_prefix}.optimizer.npz")

        # 1. Parse and validate state JSON
        try:
            with open(state_file, "r") as f:
                state = json.load(f)
        except Exception as e:
            print(f"[Resume Warning] Corrupt state file {state_fname}: {e}. Falling back to earlier checkpoint.")
            continue

        # 2. Verify commit status and step match
        if state.get("commit_status") != "COMMITTED":
            print(f"[Resume Warning] Checkpoint {state_fname} missing COMMITTED status. Falling back.")
            continue
        if state.get("global_step") != cand_step:
            print(f"[Resume Warning] Step mismatch in {state_fname} (expected {cand_step}, found {state.get('global_step')}). Falling back.")
            continue

        # 3. Verify weights file existence and SHA256 integrity
        if not os.path.exists(weights_file):
            print(f"[Resume Warning] State {state_fname} exists but missing weights file: {weights_file}. Falling back.")
            continue
        expected_weights_sha = state.get("weights_sha256")
        if expected_weights_sha is not None:
            actual_weights_sha = compute_file_sha256(weights_file)
            if actual_weights_sha != expected_weights_sha:
                print(f"[Resume Warning] Weights SHA256 mismatch at step {cand_step} (expected {expected_weights_sha}, got {actual_weights_sha}). Falling back.")
                continue

        # 4. Verify optimizer file existence and SHA256 integrity
        if not os.path.exists(opt_file):
            print(f"[Resume Warning] State {state_fname} exists but missing optimizer file: {opt_file}. Falling back.")
            continue
        expected_opt_sha = state.get("optimizer_sha256")
        if expected_opt_sha is not None:
            actual_opt_sha = compute_file_sha256(opt_file)
            if actual_opt_sha != expected_opt_sha:
                print(f"[Resume Warning] Optimizer SHA256 mismatch at step {cand_step} (expected {expected_opt_sha}, got {actual_opt_sha}). Falling back.")
                continue

        # 5. Load and verify optimizer internal iteration counter matches step
        try:
            opt_data = np.load(opt_file)
            opt_iter = int(opt_data["iterations"])
            if opt_iter != cand_step:
                print(f"[Resume Warning] Optimizer internal iteration ({opt_iter}) != step ({cand_step}). Inconsistent checkpoint! Falling back.")
                continue
        except Exception as e:
            print(f"[Resume Warning] Failed reading optimizer file {opt_file}: {e}. Falling back.")
            continue

        # 6. Verify weight norms if present in state
        try:
            model.load_weights(weights_file)
            W_loaded, b_loaded = dense_layer.get_weights()
            if "weight_norms" in state:
                exp_knorm = state["weight_norms"]["kernel_norm"]
                actual_knorm = float(np.linalg.norm(W_loaded))
                if abs(exp_knorm - actual_knorm) > 1e-4:
                    print(f"[Resume Warning] Kernel norm mismatch at step {cand_step}. Falling back.")
                    continue
        except Exception as e:
            print(f"[Resume Warning] Failed loading model weights {weights_file}: {e}. Falling back.")
            continue

        # 7. Checkpoint is 100% verified and internally consistent!
        print(f"[Resume] Verified complete transactionally consistent checkpoint at step {cand_step:,}:")
        print(f"         Weights: {weights_file} (SHA256: {state.get('weights_sha256', 'verified')[:12]}...)")
        print(f"         Optimizer: {opt_file} (iterations={opt_iter}, SHA256: {state.get('optimizer_sha256', 'verified')[:12]}...)")
        print(f"         State: {state_file}")

        # Build optimizer variables if not already initialized
        zero_grads = [tf.zeros_like(v) for v in model.trainable_variables]
        optimizer.apply_gradients(zip(zero_grads, model.trainable_variables))

        # Restore optimizer variables
        optimizer.iterations.assign(opt_data["iterations"])
        optimizer.get_slot(dense_layer.kernel, "rms").assign(opt_data["kernel_rms"])
        optimizer.get_slot(dense_layer.bias, "rms").assign(opt_data["bias_rms"])

        print(f"[Resume] Full restoration complete. Optimizer iterations: {int(optimizer.iterations.numpy())}")
        return cand_step, state

    print(f"[Resume Notice] No valid, complete, internally consistent checkpoint found for Arm {arm} Seed {seed}. Starting from step 0.")
    return 0, None


# ---------------------------------------------------------------------------
# Training Orchestrator
# ---------------------------------------------------------------------------
def train_b2_arm(
    arm: str,
    seed: int,
    total_steps: int = TOTAL_OPTIMIZER_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    features_h5_path: str = DEFAULT_FEATURES_H5,
    split_csv_path: str = DEFAULT_SPLIT_CSV,
    train_csv_path: str = DEFAULT_TRAIN_CSV,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
    experiment_log_path: str = DEFAULT_EXPERIMENT_LOG,
    resume: bool = True,
    dry_run: bool = False
) -> Dict[str, Any]:
    """
    Executes training for a single arm (b2_a or b2_b) on a specific seed.
    """
    print("\n" + "=" * 78)
    print(f"  FARMUR-CXR: STAGE B2 TRAINING — ARM: {arm.upper()} | SEED: {seed}")
    print("=" * 78)
    print(f"Objective Formulation: {'Macro Soft-F1 Loss (p, eps=1e-16)' if arm == 'b2_a' else 'Numerically Stable BCE with Logits (z)'}")
    print(f"Optimizer Budget: {total_steps:,} updates (~{total_steps * batch_size / 162155:.3f} epochs)")
    print(f"Batch Size: {batch_size} | Learning Rate: {lr} | RMSprop (rho=0.9, eps=1e-7)")
    print(f"Output Directory: {output_dir}")
    print(f"Checkpoint Directory: {checkpoint_dir}")
    print("=" * 78 + "\n")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 1. Load Data
    data = load_dataset(features_h5_path, split_csv_path, train_csv_path)
    train_features = data["train_features"]
    train_labels = data["train_labels"]
    val_features = data["val_features"]
    val_labels = data["val_labels"]
    val_meta = data["val_meta"]
    n_train = data["n_train"]

    # 2. Build Model & Optimizer
    model, dense_layer = build_linear_head(arm=arm, seed=seed)
    optimizer = build_optimizer(lr=lr)

    # Initial weights check
    W_init, b_init = dense_layer.get_weights()
    print(f"[Model] Initialized Dense(5) with GlorotUniform(seed={seed}).")
    print(f"[Model] Kernel norm: {np.linalg.norm(W_init):.4f}, Mean: {np.mean(W_init):.6f}, Bias: {b_init}")

    # If dry-run, execute validation sanity pass and exit cleanly
    if dry_run:
        print("\n" + "#" * 78)
        print("  DRY-RUN / SMOKE TEST MODE ACTIVATED — ZERO GRADIENT UPDATES WILL BE EXECUTED")
        print("#" * 78)
        dummy_feat = tf.convert_to_tensor(train_features[:16], dtype=tf.float32)
        dummy_lbl = tf.convert_to_tensor(train_labels[:16], dtype=tf.float32)
        with tf.GradientTape() as tape:
            logits, probs = model(dummy_feat, training=True)
            if arm == "b2_a":
                loss_val = macro_soft_f1_loss(dummy_lbl, probs)
            else:
                loss_val = bce_with_logits_loss(dummy_lbl, logits)
        grads = tape.gradient(loss_val, model.trainable_variables)
        print(f"[Dry-Run] Initial Forward Pass Loss: {float(loss_val.numpy()):.4f}")
        print(f"[Dry-Run] Gradient kernel norm: {float(tf.norm(grads[0]).numpy()):.6f}, bias norm: {float(tf.norm(grads[1]).numpy()):.6f}")
        assert tf.math.is_finite(loss_val), "Loss value is not finite!"
        assert all(tf.math.reduce_all(tf.math.is_finite(g)) for g in grads), "Non-finite gradients detected!"
        print("[Dry-Run] Initial forward-backward check PASSED.")

        # Baseline evaluation on val set
        eval_init = evaluate_model(model, dense_layer, optimizer, val_features, val_labels, val_meta)
        print(f"[Dry-Run] Step 0 Internal Val Macro ROC-AUC (logits): {eval_init['macro_roc_auc_logit']:.4f}")
        print(f"[Dry-Run] Step 0 Internal Val Macro Soft-F1 Cost: {eval_init['macro_soft_f1_cost']:.4f}")
        print(f"[Dry-Run] Step 0 Internal Val BCE Loss: {eval_init['val_bce_loss']:.4f}")
        print("[Dry-Run] Smoke test completed successfully. Exiting without modifying checkpoints or logs.")
        return {"dry_run_success": True, "step_0_eval": eval_init}

    # 3. Checkpoint Resumption
    start_step = 0
    if resume:
        latest_step, latest_state = load_checkpoint_if_exists(checkpoint_dir, arm, seed, model, dense_layer, optimizer)
        if latest_step > 0 and latest_state is not None:
            start_step = latest_step
            print(f"[Resume] Resuming execution from step {start_step:,} / {total_steps:,}")

    if start_step >= total_steps:
        print(f"[Notice] Run already complete ({start_step:,} >= {total_steps:,}). Skipping training.")
        final_eval = evaluate_model(model, dense_layer, optimizer, val_features, val_labels, val_meta)
        return {"already_completed": True, "final_eval": final_eval}

    # 4. Training Step Graph Definition
    @tf.function
    def train_step_tf(x_batch: tf.Tensor, y_batch: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        with tf.GradientTape() as tape:
            logits, probs = model(x_batch, training=True)
            if arm == "b2_a":
                loss = macro_soft_f1_loss(y_batch, probs)
            else:
                loss = bce_with_logits_loss(y_batch, logits)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        grad_w_norm = tf.norm(grads[0])
        grad_b_norm = tf.norm(grads[1])
        return loss, logits, grad_w_norm, grad_b_norm

    # 5. Deterministic Batch Sequence Setup
    # 162,155 images / 16 = 10,134.68 -> 10,135 batches per epoch
    batches_per_epoch = int(np.ceil(n_train / batch_size))
    print(f"[Training] Batches per full epoch: {batches_per_epoch:,} (Remainder batch: {n_train - 10134 * batch_size} samples)")

    # Logging & Checkpoint Schedule
    # Save checkpoint at end of Epoch 1 (10,135), Epoch 2 (20,270), and Final (23,880)
    checkpoint_steps = {10135, 20270, total_steps}
    log_interval = 1000

    history_records: List[Dict[str, Any]] = []
    global_step = start_step

    t_start = time.time()
    t_last_log = t_start
    running_loss = 0.0
    running_grad_w = 0.0
    running_grad_b = 0.0
    steps_since_log = 0

    for step in range(start_step, total_steps):
        epoch_idx, batch_idx, batch_indices = get_batch_indices_for_step(
            step, seed, n_train, batch_size, batches_per_epoch
        )
        x_b = tf.convert_to_tensor(train_features[batch_indices], dtype=tf.float32)
        y_b = tf.convert_to_tensor(train_labels[batch_indices], dtype=tf.float32)

        step_loss, step_logits, step_gw, step_gb = train_step_tf(x_b, y_b)
        global_step = step + 1
        steps_since_log += 1

        loss_val = float(step_loss.numpy())
        running_loss += loss_val
        running_grad_w += float(step_gw.numpy())
        running_grad_b += float(step_gb.numpy())

        # Periodic Progress Logging
        if global_step % log_interval == 0 or global_step == total_steps:
            now = time.time()
            elapsed = now - t_last_log
            t_last_log = now
            avg_loss = running_loss / steps_since_log
            avg_gw = running_grad_w / steps_since_log
            avg_gb = running_grad_b / steps_since_log
            throughput = (steps_since_log * batch_size) / elapsed if elapsed > 0 else 0.0

            print(f"[Step {global_step:5d} / {total_steps:5d}] Epoch: {global_step / batches_per_epoch:.2f} | "
                  f"Loss: {avg_loss:.4f} | ||g_W||: {avg_gw:.4f} | ||g_b||: {avg_gb:.4f} | "
                  f"{throughput:6.1f} img/s")

            running_loss = 0.0
            running_grad_w = 0.0
            running_grad_b = 0.0
            steps_since_log = 0

        # Evaluation & Checkpointing Interval
        if global_step in checkpoint_steps:
            curr_epoch = global_step / batches_per_epoch
            print(f"\n---> Evaluating on Internal Validation Cohort (N={len(val_features):,}) at Step {global_step:,} (Epoch {curr_epoch:.2f})...")
            eval_metrics = evaluate_model(model, dense_layer, optimizer, val_features, val_labels, val_meta)

            print(f"     Val Macro ROC-AUC (Logits): {eval_metrics['macro_roc_auc_logit']:.4f} | "
                  f"Val Macro ROC-AUC (Probs): {eval_metrics['macro_roc_auc_prob']:.4f}")
            print(f"     Val Macro-F1 (0.5 th): {eval_metrics['macro_f1']:.4f} | "
                  f"Val Soft-F1 Cost: {eval_metrics['macro_soft_f1_cost']:.4f} | "
                  f"Val BCE: {eval_metrics['val_bce_loss']:.4f}")

            # Print Saturation and Accumulator diagnostics
            print("     Class Saturation & Accumulator Diagnostics:")
            for cname in TARGET_CLASSES:
                m = eval_metrics["per_class"][cname]
                z_mean = m["logit_stats"]["mean"]
                high_sat = m["pct_high_saturation"]
                v_w = m["optimizer_accumulators"]["mean_v_W"]
                print(f"       • {cname:<18} | Logit Mean: {z_mean:+6.2f} | High Sat (>=0.99): {high_sat:5.1f}% | RMS Acc (v_W): {v_w:.2e}")

            # Save Checkpoint
            save_checkpoint_atomic(
                checkpoint_dir=checkpoint_dir,
                arm=arm,
                seed=seed,
                step=global_step,
                epoch=curr_epoch,
                model=model,
                dense_layer=dense_layer,
                optimizer=optimizer,
                metrics=eval_metrics,
                batches_per_epoch=batches_per_epoch
            )

            history_records.append({
                "step": global_step,
                "epoch": round(curr_epoch, 4),
                "metrics": eval_metrics
            })
            print("-" * 78)

    total_time = time.time() - t_start
    print(f"\n[Complete] Arm {arm.upper()} (Seed {seed}) completed {total_steps:,} updates in {total_time:.2f}s ({total_time / 60:.2f} min).")

    # 6. Save Full Execution History & Predictions
    final_metrics = history_records[-1]["metrics"] if history_records else evaluate_model(model, dense_layer, optimizer, val_features, val_labels, val_meta)
    history_path = os.path.join(output_dir, f"{arm}_seed{seed}_history.json")
    with open(history_path, "w") as f:
        json.dump({
            "arm": arm,
            "seed": seed,
            "total_steps": total_steps,
            "total_wall_time_s": round(total_time, 2),
            "checkpoints": history_records
        }, f, indent=2)
    print(f"[Results] Detailed training history written to: {history_path}")

    # 7. Append Row to Master experiment_log.csv
    # Schema: run_id, date, change, group_cols, n_train, img_size, batch, train_steps, beta, eps, epochs, seed, clean_auc, robust_auc, fairness_gap, worst_group, notes
    date_str = time.strftime("%Y-%m-%d")
    run_id = f"b2_{arm}_seed{seed}"
    change_desc = "Macro Soft-F1 loss baseline" if arm == "b2_a" else "Numerically stable BCE with logits"
    clean_auc = final_metrics.get("macro_roc_auc_logit", 0.0)
    fairness_gap = final_metrics.get("demographic_fairness", {}).get("sex_auc_gap", 0.0)

    log_entry = {
        "run_id": run_id,
        "date": date_str,
        "change": change_desc,
        "group_cols": "Sex",
        "n_train": n_train,
        "img_size": 224,
        "batch": batch_size,
        "train_steps": total_steps,
        "beta": 0.0,
        "eps": 0.0,
        "epochs": round(total_steps / batches_per_epoch, 2),
        "seed": seed,
        "clean_auc": round(clean_auc, 4) if clean_auc is not None else "N/A",
        "robust_auc": "N/A",
        "fairness_gap": round(fairness_gap, 4) if fairness_gap is not None else "N/A",
        "worst_group": "Female" if fairness_gap else "N/A",
        "notes": f"Stage B2 loss comparison; features=DenseNet-121 cached; internal_val N={len(val_features)}"
    }

    cols = ["run_id", "date", "change", "group_cols", "n_train", "img_size", "batch", "train_steps",
            "beta", "eps", "epochs", "seed", "clean_auc", "robust_auc", "fairness_gap", "worst_group", "notes"]
    log_df = pd.DataFrame([log_entry], columns=cols)
    if os.path.exists(experiment_log_path):
        log_df.to_csv(experiment_log_path, mode="a", header=False, index=False)
    else:
        log_df.to_csv(experiment_log_path, mode="w", header=True, index=False)
    print(f"[Log] Master experiment row appended to: {experiment_log_path}")

    return {
        "arm": arm,
        "seed": seed,
        "total_steps": total_steps,
        "final_metrics": final_metrics,
        "total_time": total_time
    }


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="FARMUR-CXR: Stage B2 Controlled Loss Training Engine")
    parser.add_argument("--arm", type=str, required=True, choices=["b2_a", "b2_b"],
                        help="Experimental arm: 'b2_a' (Macro Soft-F1) or 'b2_b' (BCE with logits)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for weight initialization and batch shuffling (e.g. 42, 43, 44, 45, 46)")
    parser.add_argument("--total-steps", type=int, default=TOTAL_OPTIMIZER_STEPS,
                        help=f"Exact number of optimizer updates (default: {TOTAL_OPTIMIZER_STEPS})")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Mini-batch size (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR,
                        help=f"RMSprop learning rate (default: {DEFAULT_LR})")
    parser.add_argument("--features-h5", type=str, default=DEFAULT_FEATURES_H5,
                        help="Path to pre-computed DenseNet-121 features HDF5")
    parser.add_argument("--split-csv", type=str, default=DEFAULT_SPLIT_CSV,
                        help="Path to patient split CSV table")
    parser.add_argument("--train-csv", type=str, default=DEFAULT_TRAIN_CSV,
                        help="Path to CheXpert raw train.csv for demographic metadata")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="Directory to save JSON histories and prediction logs")
    parser.add_argument("--checkpoint-dir", type=str, default=DEFAULT_CHECKPOINT_DIR,
                        help="Directory to save epoch weights and state files")
    parser.add_argument("--experiment-log", type=str, default=DEFAULT_EXPERIMENT_LOG,
                        help="Path to master experiment_log.csv")
    parser.add_argument("--no-resume", action="store_true",
                        help="Do not resume from existing checkpoints")
    parser.add_argument("--dry-run", action="store_true",
                        help="Execute non-updating smoke test (verifies shapes, loss, grads, zero updates)")

    args = parser.parse_args()

    train_b2_arm(
        arm=args.arm,
        seed=args.seed,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        features_h5_path=args.features_h5,
        split_csv_path=args.split_csv,
        train_csv_path=args.train_csv,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        experiment_log_path=args.experiment_log,
        resume=(not args.no_resume),
        dry_run=args.dry_run
    )


if __name__ == "__main__":
    main()
