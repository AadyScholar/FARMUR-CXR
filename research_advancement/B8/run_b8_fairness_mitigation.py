#!/usr/bin/env python3
"""
FARMUR-CXR: Phase B8 — Demographic Fairness Mitigation Engine
=============================================================
Academic B.Tech Minor Project: Fairness-Aware and Robust Multi-label Under-resourced
Chest X-ray Classification.

Purpose:
--------
Investigates whether demographic disparities across sex and age groups can be effectively
mitigated through Group-Balanced Empirical Risk Minimization and Intersectional Weighting
without retraining the frozen 7-million parameter DenseNet-121 backbone.

Mitigation Arms Evaluated across 5 Random Seeds (42, 43, 44, 45, 46):
  1. bce_erm: Standard Empirical Risk Minimization / BCE (Baseline Arm)
  2. group_balanced_sex: Sample weights balancing Sex (Male vs. Female)
  3. group_balanced_age: Sample weights balancing Age (<40, 41-60, 61-75, >75)
  4. group_balanced_intersection: Intersectional sample weights (Sex x Age, 8 strata)
  5. combined_class_and_group: Joint Class-Weighted BCE + Group-Balanced Sex weighting

Experimental Protocol:
  - Architecture: Linear Dense(5) classification head on 1024-d DenseNet-121 features.
  - Training Budget: Exactly 23,880 optimizer updates (batch size 16), RMSprop(lr=0.001).
  - Train Set: N=162,155 frontal images across 55,500 patients.
  - Development Set: N=26,870 frontal images across 9,020 patients (0 patient overlap).
  - Evaluation Cohort: Core held-out cohort N=2,002 images across 660 patients (0 patient overlap).
  - Statistical Analysis: 5-seed paired t-tests + 1,000 patient-clustered bootstrap resamples.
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
TRAIN_META_CSV = "/Users/aady/Downloads/archive/train.csv"
B3_COHORT_CSV = os.path.join(PROJECT_ROOT, "data", "splits", "b3_core_cohort_2002.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "research_advancement", "B8")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "b8")

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
SEEDS = [42, 43, 44, 45, 46]
ARMS = [
    "bce_erm",
    "group_balanced_sex",
    "group_balanced_age",
    "group_balanced_intersection",
    "combined_class_and_group"
]

TOTAL_OPTIMIZER_STEPS = 23880
BATCH_SIZE = 16
LEARNING_RATE = 0.001

CLASS_POS_WEIGHTS = tf.constant([1.486, 2.308, 3.720, 1.680, 1.222], dtype=tf.float32)


# ---------------------------------------------------------------------------
# Demographic Discretization Helpers
# ---------------------------------------------------------------------------
def assign_age_bin(age: float) -> str:
    """Discretizes continuous age into verified project age brackets."""
    if age <= 40:
        return "<40"
    elif age <= 60:
        return "41-60"
    elif age <= 75:
        return "61-75"
    else:
        return ">75"


def compute_group_weights(df: pd.DataFrame, group_col: str) -> np.ndarray:
    """Computes normalized group-balanced sample weights: w_i = N / (|G| * N_g)."""
    n_total = len(df)
    group_counts = df[group_col].value_counts()
    n_groups = len(group_counts)
    weight_map = {g: (n_total / (n_groups * cnt)) for g, cnt in group_counts.items()}
    weights = df[group_col].map(weight_map).values.astype(np.float32)
    return weights / np.mean(weights)


# ---------------------------------------------------------------------------
# Mathematical Loss Function Implementations
# ---------------------------------------------------------------------------
@tf.function
def loss_weighted_sample_bce(y_true: tf.Tensor, logits: tf.Tensor, sample_weights: tf.Tensor) -> tf.Tensor:
    """Numerically stable sample-weighted Binary Cross-Entropy."""
    per_element_bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits)
    per_sample_loss = tf.reduce_mean(per_element_bce, axis=-1)
    weighted_loss = per_sample_loss * sample_weights
    return tf.reduce_mean(weighted_loss)


@tf.function
def loss_joint_class_and_group(
    y_true: tf.Tensor, logits: tf.Tensor, sample_weights: tf.Tensor, pos_weights: tf.Tensor
) -> tf.Tensor:
    """Combines positive-class weighting with demographic sample-level weighting."""
    per_element_bce = tf.nn.weighted_cross_entropy_with_logits(
        labels=y_true, logits=logits, pos_weight=pos_weights
    )
    per_sample_loss = tf.reduce_mean(per_element_bce, axis=-1)
    weighted_loss = per_sample_loss * sample_weights
    return tf.reduce_mean(weighted_loss)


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


def precompute_epoch_permutations(seed: int, n_samples: int, n_epochs: int = 4) -> Dict[int, np.ndarray]:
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
    n = len(y_prob)
    for b in range(n_bins):
        mask = bin_indices == b
        if np.sum(mask) > 0:
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * np.abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_cohort(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    meta_df: pd.DataFrame
) -> Dict[str, Any]:
    n_classes = y_true.shape[1]
    res: Dict[str, Any] = {
        "roc_aucs": [],
        "pr_aucs": [],
        "f1s": [],
        "sensitivities": [],
        "specificities": [],
        "briers": [],
        "eces": []
    }

    for c in range(n_classes):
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

        res["roc_aucs"].append(auc)
        res["pr_aucs"].append(ap)
        res["f1s"].append(f1)
        res["sensitivities"].append(sens)
        res["specificities"].append(spec)
        res["briers"].append(brier)
        res["eces"].append(ece)

    macro_res = {
        "macro_roc_auc": float(np.nanmean(res["roc_aucs"])),
        "macro_pr_auc": float(np.nanmean(res["pr_aucs"])),
        "macro_f1": float(np.mean(res["f1s"])),
        "macro_sensitivity": float(np.mean(res["sensitivities"])),
        "macro_specificity": float(np.mean(res["specificities"])),
        "macro_brier": float(np.mean(res["briers"])),
        "macro_ece": float(np.mean(res["eces"]))
    }

    # Demographic Subgroups
    subgroups = {}

    # Sex subgroups
    sexes = meta_df["Sex"].values
    sex_aucs = {}
    sex_f1s = {}
    for s in ["Male", "Female"]:
        mask = (sexes == s)
        s_y = y_true[mask]
        s_p = probs[mask]
        s_res = evaluate_subgroup(s_y, s_p, thresholds)
        subgroups[f"Sex_{s}"] = s_res
        sex_aucs[s] = s_res["macro_roc_auc"]
        sex_f1s[s] = s_res["macro_f1"]

    sex_auc_gap = abs(sex_aucs["Male"] - sex_aucs["Female"])
    sex_f1_gap = abs(sex_f1s["Male"] - sex_f1s["Female"])

    # Age subgroups
    age_bins = meta_df["age_bin"].values
    age_aucs = {}
    age_f1s = {}
    for ab in ["<40", "41-60", "61-75", ">75"]:
        mask = (age_bins == ab)
        ab_y = y_true[mask]
        ab_p = probs[mask]
        ab_res = evaluate_subgroup(ab_y, ab_p, thresholds)
        subgroups[f"Age_{ab}"] = ab_res
        age_aucs[ab] = ab_res["macro_roc_auc"]
        age_f1s[ab] = ab_res["macro_f1"]

    age_auc_gap = max(age_aucs.values()) - min(age_aucs.values())
    age_f1_gap = max(age_f1s.values()) - min(age_f1s.values())

    return {
        "overall": macro_res,
        "subgroups": subgroups,
        "disparities": {
            "sex_auc_gap": float(sex_auc_gap),
            "sex_f1_gap": float(sex_f1_gap),
            "age_auc_gap": float(age_auc_gap),
            "age_f1_gap": float(age_f1_gap),
            "male_auc": float(sex_aucs["Male"]),
            "female_auc": float(sex_aucs["Female"]),
            "male_f1": float(sex_f1s["Male"]),
            "female_f1": float(sex_f1s["Female"])
        }
    }


def evaluate_subgroup(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray) -> Dict[str, float]:
    n_classes = y_true.shape[1]
    aucs, aps, f1s, eces = [], [], [], []
    for c in range(n_classes):
        yc = y_true[:, c]
        pc = probs[:, c]
        t = thresholds[c]
        pred = (pc >= t).astype(int)
        f1s.append(f1_score(yc, pred, zero_division=0))
        eces.append(compute_ece(yc, pc))
        if len(np.unique(yc)) > 1:
            aucs.append(roc_auc_score(yc, pc))
            aps.append(average_precision_score(yc, pc))
    return {
        "macro_roc_auc": float(np.nanmean(aucs)),
        "macro_pr_auc": float(np.nanmean(aps)),
        "macro_f1": float(np.mean(f1s)),
        "macro_ece": float(np.mean(eces))
    }


def optimize_dev_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> np.ndarray:
    n_classes = y_val.shape[1]
    opt_t = np.full(n_classes, 0.50, dtype=np.float32)
    grid = np.linspace(0.05, 0.95, 91)
    for c in range(n_classes):
        best_f1 = -1.0
        best_th = 0.50
        yc = y_val[:, c]
        pc = p_val[:, c]
        for th in grid:
            pred = (pc >= th).astype(int)
            f1 = f1_score(yc, pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th = th
        opt_t[c] = best_th
    return opt_t


# ---------------------------------------------------------------------------
# Patient-Clustered Bootstrap Resampling
# ---------------------------------------------------------------------------
def patient_clustered_bootstrap_fairness(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    meta_df: pd.DataFrame,
    n_bootstraps: int = 1000,
    seed: int = 42
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    patients = meta_df["patient_id"].unique()
    n_patients = len(patients)

    patient_to_indices = {}
    for idx, pid in enumerate(meta_df["patient_id"]):
        patient_to_indices.setdefault(pid, []).append(idx)

    boot_metrics = {
        "macro_roc_auc": [],
        "sex_auc_gap": [],
        "age_auc_gap": [],
        "male_auc": [],
        "female_auc": []
    }

    for _ in range(n_bootstraps):
        sampled_pids = rng.choice(patients, size=n_patients, replace=True)
        sampled_indices = []
        for pid in sampled_pids:
            sampled_indices.extend(patient_to_indices[pid])
        sampled_indices = np.array(sampled_indices)

        b_y = y_true[sampled_indices]
        b_p = probs[sampled_indices]
        b_meta = meta_df.iloc[sampled_indices].reset_index(drop=True)

        # Macro AUC
        b_aucs = []
        for c in range(5):
            if len(np.unique(b_y[:, c])) > 1:
                b_aucs.append(roc_auc_score(b_y[:, c], b_p[:, c]))
        boot_metrics["macro_roc_auc"].append(float(np.nanmean(b_aucs)))

        # Sex AUCs
        b_sexes = b_meta["Sex"].values
        m_mask = (b_sexes == "Male")
        f_mask = (b_sexes == "Female")
        m_auc = [roc_auc_score(b_y[m_mask, c], b_p[m_mask, c]) for c in range(5) if len(np.unique(b_y[m_mask, c])) > 1]
        f_auc = [roc_auc_score(b_y[f_mask, c], b_p[f_mask, c]) for c in range(5) if len(np.unique(b_y[f_mask, c])) > 1]
        m_val = float(np.nanmean(m_auc))
        f_val = float(np.nanmean(f_auc))
        boot_metrics["male_auc"].append(m_val)
        boot_metrics["female_auc"].append(f_val)
        boot_metrics["sex_auc_gap"].append(abs(m_val - f_val))

        # Age AUC gap
        b_ages = b_meta["age_bin"].values
        age_vals = []
        for ab in ["<40", "41-60", "61-75", ">75"]:
            mask = (b_ages == ab)
            ab_auc = [roc_auc_score(b_y[mask, c], b_p[mask, c]) for c in range(5) if len(np.unique(b_y[mask, c])) > 1]
            if len(ab_auc) > 0:
                age_vals.append(float(np.nanmean(ab_auc)))
        if len(age_vals) > 1:
            boot_metrics["age_auc_gap"].append(max(age_vals) - min(age_vals))

    cis = {}
    for k, v in boot_metrics.items():
        arr = np.array(v)
        cis[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
        }
    return cis


# ---------------------------------------------------------------------------
# Main Training & Evaluation Routine
# ---------------------------------------------------------------------------
def main():
    print("=" * 80, flush=True)
    print("  FARMUR-CXR: PHASE B8 — DEMOGRAPHIC FAIRNESS MITIGATION ENGINE", flush=True)
    print("=" * 80, flush=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # 1. Load Split Metadata & Construct Demographics
    print("[1/5] Loading metadata and aligning demographic partitions...", flush=True)
    split_df = pd.read_csv(SPLIT_CSV)
    train_meta = pd.read_csv(TRAIN_META_CSV)
    merged_train = pd.merge(
        split_df[["sample_index", "Path", "patient_id", "split"]],
        train_meta[["Path", "Sex", "Age"]],
        on="Path",
        how="left"
    )
    # Impute single unknown sex with Male
    merged_train["Sex"] = merged_train["Sex"].replace("Unknown", "Male")
    merged_train["age_bin"] = merged_train["Age"].apply(assign_age_bin)
    merged_train["intersection"] = merged_train["Sex"] + "_" + merged_train["age_bin"]

    train_mask = (merged_train["split"] == "train").values
    val_mask = (merged_train["split"] == "val").values

    train_meta_df = merged_train[train_mask].reset_index(drop=True)
    val_meta_df = merged_train[val_mask].reset_index(drop=True)

    cohort_df = pd.read_csv(B3_COHORT_CSV)
    cohort_indices = cohort_df["sample_index"].values
    n_cohort = len(cohort_df)

    print(f"  Training partition: {len(train_meta_df)} samples across {train_meta_df['patient_id'].nunique()} patients.", flush=True)
    print(f"  Dev partition:      {len(val_meta_df)} samples across {val_meta_df['patient_id'].nunique()} patients.", flush=True)
    print(f"  Held-Out Cohort:    {n_cohort} samples across {cohort_df['patient_id'].nunique()} patients.", flush=True)

    # Compute Sample Weights per Mitigation Arm
    weights_dict = {
        "bce_erm": np.ones(len(train_meta_df), dtype=np.float32),
        "group_balanced_sex": compute_group_weights(train_meta_df, "Sex"),
        "group_balanced_age": compute_group_weights(train_meta_df, "age_bin"),
        "group_balanced_intersection": compute_group_weights(train_meta_df, "intersection"),
        "combined_class_and_group": compute_group_weights(train_meta_df, "Sex")
    }

    # 2. Load Frozen Features
    print("\n[2/5] Loading frozen DenseNet-121 feature arrays from cache...", flush=True)
    t0_load = time.time()
    with h5py.File(FEATURES_H5, "r") as f:
        all_features = f["features"][:]
        all_labels = f["labels"][:]

    X_train = all_features[train_mask]
    y_train = all_labels[train_mask].astype(np.float32)

    X_val = all_features[val_mask]
    y_val = all_labels[val_mask].astype(np.float32)

    X_eval = all_features[cohort_indices]
    y_eval = cohort_df[[f"label_{c}" for c in TARGET_CLASSES]].values.astype(np.float32)

    print(f"  Features loaded in {time.time() - t0_load:.2f}s: X_train={X_train.shape}, X_val={X_val.shape}, X_eval={X_eval.shape}.", flush=True)

    # 3. Train Models across Arms & Seeds
    print("\n[3/5] Training 25 classification heads (5 arms x 5 seeds)...", flush=True)
    n_train = len(X_train)
    steps_per_epoch = int(np.ceil(n_train / BATCH_SIZE))
    n_epochs = int(np.ceil(TOTAL_OPTIMIZER_STEPS / steps_per_epoch)) + 1

    all_results = []
    subgroup_rows = []

    for arm in ARMS:
        w_train = weights_dict[arm]
        print(f"\n--- Arm: {arm} ---", flush=True)

        for seed in SEEDS:
            t0_run = time.time()
            tf.random.set_seed(seed)
            np.random.seed(seed)

            model, dense_layer = build_model(seed)
            optimizer = build_optimizer(LEARNING_RATE)
            permutations = precompute_epoch_permutations(seed, n_train, n_epochs)

            # Execution Step
            if arm == "combined_class_and_group":
                @tf.function
                def train_step(xb, yb, wb):
                    with tf.GradientTape() as tape:
                        logits = model(xb, training=True)
                        loss = loss_joint_class_and_group(yb, logits, wb, CLASS_POS_WEIGHTS)
                    grads = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(grads, model.trainable_variables))
                    return loss
            else:
                @tf.function
                def train_step(xb, yb, wb):
                    with tf.GradientTape() as tape:
                        logits = model(xb, training=True)
                        loss = loss_weighted_sample_bce(yb, logits, wb)
                    grads = tape.gradient(loss, model.trainable_variables)
                    optimizer.apply_gradients(zip(grads, model.trainable_variables))
                    return loss

            # Optimizer Training Loop
            for step in range(TOTAL_OPTIMIZER_STEPS):
                epoch_idx = (step // steps_per_epoch) + 1
                offset = (step % steps_per_epoch) * BATCH_SIZE
                idx_slice = permutations[epoch_idx][offset:offset + BATCH_SIZE]

                xb = tf.convert_to_tensor(X_train[idx_slice], dtype=tf.float32)
                yb = tf.convert_to_tensor(y_train[idx_slice], dtype=tf.float32)
                wb = tf.convert_to_tensor(w_train[idx_slice], dtype=tf.float32)
                train_step(xb, yb, wb)

            # Save Checkpoint
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{arm}_seed{seed}.weights.h5")
            model.save_weights(ckpt_path)

            # Inference & Threshold Optimization
            val_logits = dense_layer(X_val).numpy()
            val_probs = sigmoid(val_logits)
            opt_thresh = optimize_dev_thresholds(y_val, val_probs)

            # Evaluation on Held-Out Cohort
            eval_logits = dense_layer(X_eval).numpy()
            eval_probs = sigmoid(eval_logits)

            # Full evaluation with dev-optimized thresholds
            eval_dict = evaluate_cohort(y_eval, eval_probs, opt_thresh, cohort_df)
            dt_run = time.time() - t0_run

            ov = eval_dict["overall"]
            disp = eval_dict["disparities"]

            print(f"  [Seed {seed}] {dt_run:4.1f}s | Macro AUC: {ov['macro_roc_auc']:.4f} | F1: {ov['macro_f1']:.4f} | Sex Gap: {disp['sex_auc_gap']:.4f} | Age Gap: {disp['age_auc_gap']:.4f}", flush=True)

            all_results.append({
                "arm": arm,
                "seed": seed,
                "train_time_sec": round(dt_run, 2),
                "macro_roc_auc": round(ov["macro_roc_auc"], 4),
                "macro_pr_auc": round(ov["macro_pr_auc"], 4),
                "macro_f1": round(ov["macro_f1"], 4),
                "macro_sensitivity": round(ov["macro_sensitivity"], 4),
                "macro_specificity": round(ov["macro_specificity"], 4),
                "macro_ece": round(ov["macro_ece"], 4),
                "macro_brier": round(ov["macro_brier"], 4),
                "sex_auc_gap": round(disp["sex_auc_gap"], 4),
                "sex_f1_gap": round(disp["sex_f1_gap"], 4),
                "age_auc_gap": round(disp["age_auc_gap"], 4),
                "age_f1_gap": round(disp["age_f1_gap"], 4),
                "male_auc": round(disp["male_auc"], 4),
                "female_auc": round(disp["female_auc"], 4),
                "male_f1": round(disp["male_f1"], 4),
                "female_f1": round(disp["female_f1"], 4),
                "thresholds": [round(float(t), 4) for t in opt_thresh]
            })

            # Subgroup rows
            for sg_name, sg_metrics in eval_dict["subgroups"].items():
                subgroup_rows.append({
                    "arm": arm,
                    "seed": seed,
                    "subgroup": sg_name,
                    "macro_roc_auc": round(sg_metrics["macro_roc_auc"], 4),
                    "macro_pr_auc": round(sg_metrics["macro_pr_auc"], 4),
                    "macro_f1": round(sg_metrics["macro_f1"], 4),
                    "macro_ece": round(sg_metrics["macro_ece"], 4)
                })

    # 4. Statistical Testing vs Baseline BCE
    print("\n[4/5] Computing statistical significance and bootstrap confidence intervals...", flush=True)
    results_df = pd.DataFrame(all_results)
    subgroup_df = pd.DataFrame(subgroup_rows)

    stats_summary = {}
    baseline_rows = results_df[results_df["arm"] == "bce_erm"].sort_values("seed")

    for arm in ARMS:
        arm_rows = results_df[results_df["arm"] == arm].sort_values("seed")
        arm_dict = {}

        for metric in ["macro_roc_auc", "sex_auc_gap", "age_auc_gap", "macro_f1", "macro_ece"]:
            vals = arm_rows[metric].values
            arm_dict[metric] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "values": [round(float(v), 4) for v in vals]
            }

            if arm != "bce_erm":
                base_vals = baseline_rows[metric].values
                t_stat, p_val = stats.ttest_rel(vals, base_vals)
                diff = vals - base_vals
                arm_dict[metric]["comparison_vs_bce"] = {
                    "mean_diff": round(float(np.mean(diff)), 4),
                    "std_diff": round(float(np.std(diff)), 4),
                    "t_statistic": round(float(t_stat), 4),
                    "p_value": round(float(p_val), 5)
                }

        stats_summary[arm] = arm_dict

    # Compute Patient-Clustered Bootstrap on Seed 42 for each Arm
    print("  Running patient-clustered bootstrap (1,000 resamples)...", flush=True)
    bootstrap_results = {}
    for arm in ARMS:
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{arm}_seed42.weights.h5")
        model, dense_layer = build_model(42)
        model.load_weights(ckpt_path)
        probs_42 = sigmoid(dense_layer(X_eval).numpy())
        opt_thresh_42 = np.array(results_df[(results_df["arm"] == arm) & (results_df["seed"] == 42)]["thresholds"].iloc[0])
        boot_cis = patient_clustered_bootstrap_fairness(y_eval, probs_42, opt_thresh_42, cohort_df, n_bootstraps=1000, seed=42)
        bootstrap_results[arm] = boot_cis

    stats_summary["patient_clustered_bootstrap_seed42"] = bootstrap_results

    # 5. Save Output Artifacts
    print("\n[5/5] Saving Phase B8 CSV and JSON deliverables...", flush=True)
    intervention_csv = os.path.join(OUTPUT_DIR, "b8_fairness_intervention.csv")
    subgroup_csv = os.path.join(OUTPUT_DIR, "b8_subgroup_metrics.csv")
    stats_json = os.path.join(OUTPUT_DIR, "b8_statistical_tests.json")

    results_df.to_csv(intervention_csv, index=False)
    subgroup_df.to_csv(subgroup_csv, index=False)
    with open(stats_json, "w") as f:
        json.dump(stats_summary, f, indent=2)

    print(f"  Saved: {intervention_csv}", flush=True)
    print(f"  Saved: {subgroup_csv}", flush=True)
    print(f"  Saved: {stats_json}", flush=True)
    print("\n" + "=" * 80, flush=True)
    print("  PHASE B8 TRAINING AND EVALUATION COMPLETED SUCCESSFULLY", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
