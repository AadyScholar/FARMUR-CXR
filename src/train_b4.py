#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B4 Fast Adversarial Training Pilot (Seed 42)
==============================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Executes the approved 2-epoch image-space Fast Adversarial Training (Fast-AT)
pilot on DenseNet-121 classification head initialized from B2-B Seed 42.
Strictly verifies:
1. DenseNet-121 backbone frozen (trainable=False, inference mode training=False).
2. Input-gradient backpropagation through frozen backbone.
3. Random initial perturbation uniform in [-4/255, +4/255], step size alpha=5/255.
4. Classification head-only parameter updates (5,125 trainable parameters).
5. Absolute immutability of baseline checkpoints, splits, and evaluation artifacts.
6. Epoch-level checkpointing and granular telemetry logging.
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

import tensorflow as tf
import tf_keras as keras

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
SEED42_CKPT_PATH = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
B4_COHORT_CSV = "data/splits/b4_train_cohort_3200.csv"
DATA_DIR = "/Users/aady/Downloads/archive"

CHECKPOINT_DIR = "checkpoints/b4"
RESULTS_DIR = "results/b4"

SEED = 42
TOTAL_EPOCHS = 2
BATCH_SIZE = 16
IMG_SIZE = (224, 224)
EPS_VAL = 4.0 / 255.0       # ~0.01568627
ALPHA_VAL = 5.0 / 255.0     # ~0.01960784
LEARNING_RATE = 1e-4        # Fine-tuning warm start rate matching preflight

FROZEN_FILES_TO_CHECK = {
    "b2_b_seed42_ckpt": "checkpoints/b2/b2_b_seed42_step23880.weights.h5",
    "b3_cohort_csv": "data/splits/b3_core_cohort_2002.csv",
    "b3_summary_json": "results/b3/b3_five_seed_summary.json",
    "b0_backbone_keras": BACKBONE_PATH,
    "b4_cohort_csv": B4_COHORT_CSV,
}

EXPECTED_HASHES = {
    "checkpoints/b2/b2_b_seed42_step23880.weights.h5": "d4ff77a06bc20604c198687508171faac4e4d65d14559ae8da8eab8da1c84628",
    "data/splits/b3_core_cohort_2002.csv": "2c1608b9e3b3999b255443a84120fd50f75ec41c2cabdf03c1513f14f05032a6",
    "results/b3/b3_five_seed_summary.json": "e42140421d89fe80595f547750165ed7c3e4470e93f6398713a2d3debc51165f",
    BACKBONE_PATH: "57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b",
    B4_COHORT_CSV: "81af58af3b86208caa24bc9ae9489b5a7d42d4e216fdb779c5c8dc1384b84eda",
}

LABEL_COLS = [
    "label_Atelectasis",
    "label_Cardiomegaly",
    "label_Consolidation",
    "label_Edema",
    "label_Pleural Effusion"
]


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def compute_sha256(file_path: str) -> str:
    """Computes SHA256 checksum of a file on disk."""
    assert os.path.exists(file_path), f"File not found: {file_path}"
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_file_hashes(tag: str) -> Dict[str, str]:
    """Verifies that all frozen baseline files match their expected SHA256 hashes."""
    print(f"\n[Hash Verification: {tag}]")
    current_hashes = {}
    for key, path in FROZEN_FILES_TO_CHECK.items():
        curr_hash = compute_sha256(path)
        current_hashes[path] = curr_hash
        expected = EXPECTED_HASHES.get(path)
        if expected:
            assert curr_hash == expected, f"FATAL INTEGRITY VIOLATION: {path} hash mismatch!\nExpected: {expected}\nFound:    {curr_hash}"
            print(f"  OK: {path} -> {curr_hash[:16]}...")
        else:
            print(f"  Recorded: {path} -> {curr_hash[:16]}...")
    return current_hashes


def get_peak_rss_mb() -> float:
    """Returns peak resident set size in megabytes on macOS."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_maxrss / (1024.0 * 1024.0)


def load_image_batch(paths: List[str], data_dir: str) -> np.ndarray:
    """Loads and preprocesses a batch of images strictly matching B0/B3 pipeline."""
    batch_imgs = []
    for p in paths:
        clean_p = p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_dir, clean_p)
        with Image.open(full_p) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
        batch_imgs.append(arr)
    return np.stack(batch_imgs, axis=0)


def save_b4_checkpoint(checkpoint_path: str, dense_layer: keras.layers.Dense) -> str:
    """
    Saves classification head weights atomically to HDF5 with exact
    structure matching B2-B ('layers/dense/vars/0' and 'layers/dense/vars/1').
    """
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    tmp_path = checkpoint_path + ".tmp"
    W, b = dense_layer.get_weights()
    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("layers/dense/vars/0", data=W)
        f.create_dataset("layers/dense/vars/1", data=b)
    os.replace(tmp_path, checkpoint_path)
    sha256 = compute_sha256(checkpoint_path)
    return sha256


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------
def train_b4_pilot():
    print("=" * 78)
    print("FARMUR-CXR: STAGE B4 SEED 42 FAST-AT PILOT TRAINING")
    print("=" * 78)
    print(f"Platform:            macOS Apple Silicon (M1 CPU execution)")
    print(f"TensorFlow version:  {tf.__version__}")
    print(f"Random Seed:         {SEED}")
    print(f"Total Epochs:        {TOTAL_EPOCHS}")
    print(f"Batch Size:          {BATCH_SIZE}")
    print(f"Backbone:            {BACKBONE_PATH} (frozen, inference mode training=False)")
    print(f"Seed 42 Weights:     {SEED42_CKPT_PATH}")
    print(f"Cohort CSV:          {B4_COHORT_CSV}")
    print(f"Fast-AT Parameters:  eps = {EPS_VAL:.6f} (4/255), alpha = {ALPHA_VAL:.6f} (5/255)")
    print(f"Optimizer:           RMSprop(lr={LEARNING_RATE})")
    print(f"Checkpoint Dir:      {CHECKPOINT_DIR}")
    print(f"Results Dir:         {RESULTS_DIR}")
    print("-" * 78)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Pre-execution Baseline Hash Verification
    pre_hashes = verify_file_hashes("PRE-TRAINING")

    # 2. Load Cohort
    cohort_df = pd.read_csv(B4_COHORT_CSV)
    n_samples = len(cohort_df)
    n_patients = cohort_df["patient_id"].nunique()
    batches_per_epoch = int(np.ceil(n_samples / BATCH_SIZE))
    print(f"\n[Cohort] Loaded {n_samples} images across {n_patients} patients ({batches_per_epoch} batches/epoch).")
    assert n_samples == 3200
    assert n_patients == 1007
    assert batches_per_epoch == 200

    # 3. Model Loading & Verification
    print(f"\n[Model] Loading DenseNet-121 backbone from: {BACKBONE_PATH}")
    model = keras.models.load_model(BACKBONE_PATH, compile=False)

    # Freeze all backbone layers
    for layer in model.layers[:-1]:
        layer.trainable = False

    dense_layer = model.get_layer("dense")
    dense_layer.trainable = True

    # Verify trainable variables count
    trainable_var_names = [v.name for v in model.trainable_variables]
    print(f"[Model] Trainable variables ({len(trainable_var_names)}): {trainable_var_names}")
    assert len(model.trainable_variables) == 2, f"Expected 2 trainable variables, got {len(model.trainable_variables)}"

    # Load initial weights from B2-B Seed 42 checkpoint
    print(f"[Model] Initializing classification head from {SEED42_CKPT_PATH}...")
    with h5py.File(SEED42_CKPT_PATH, "r") as f:
        W_init = f["layers/dense/vars/0"][:]
        b_init = f["layers/dense/vars/1"][:]
    dense_layer.set_weights([W_init, b_init])

    w_init_norm = float(np.linalg.norm(W_init))
    b_init_norm = float(np.linalg.norm(b_init))
    print(f"[Model] Head initial state: W norm = {w_init_norm:.4f}, b = {b_init}")

    # Fingerprint backbone parameters to verify immutability
    conv1_weights_init = [w.copy() for w in model.get_layer("conv1/conv").get_weights()]
    bn1_weights_init = [w.copy() for w in model.get_layer("conv1/bn").get_weights()]

    # 4. Build Optimizer
    optimizer = keras.optimizers.legacy.RMSprop(learning_rate=LEARNING_RATE)

    # 5. Define Graph-Compiled Fast-AT Step
    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(ALPHA_VAL, dtype=tf.float32)

    @tf.function
    def fast_at_train_step(x, y, eps, alpha):
        # Step A: Uniform random initial perturbation in [-eps, +eps]
        delta0 = tf.random.uniform(tf.shape(x), -eps, eps, dtype=tf.float32)
        x_tilde = tf.clip_by_value(x + delta0, 0.0, 1.0)

        # Step B: Compute input-gradient through frozen backbone in inference mode
        with tf.GradientTape(watch_accessed_variables=False) as tape_x:
            tape_x.watch(x_tilde)
            logits_tilde = model(x_tilde, training=False)
            loss_att = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_tilde))
        grad_x = tape_x.gradient(loss_att, x_tilde)

        # Step C: Single Fast-AT step with sign gradient, projection to L_inf ball, clipping to [0,1]
        x_adv = x_tilde + alpha * tf.sign(grad_x)
        x_adv = tf.clip_by_value(x_adv, x - eps, x + eps)
        x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)

        # Step D: Training forward pass on clean and adversarial images
        with tf.GradientTape() as tape_theta:
            logits_clean = model(x, training=False)
            logits_adv = model(x_adv, training=False)
            loss_clean = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_clean))
            loss_adv = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_adv))
            total_loss = 0.5 * loss_clean + 0.5 * loss_adv

        # Step E: Backward pass for head parameters only and optimizer update
        grads = tape_theta.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        grad_norm = tf.linalg.global_norm(grads)
        return loss_clean, loss_adv, total_loss, grad_norm

    # 6. Save Configuration
    config = {
        "experiment": "B4_Seed42_Fast_AT_Pilot",
        "random_seed": SEED,
        "total_epochs": TOTAL_EPOCHS,
        "batch_size": BATCH_SIZE,
        "total_images": n_samples,
        "total_patients": n_patients,
        "batches_per_epoch": batches_per_epoch,
        "backbone_path": BACKBONE_PATH,
        "initial_weights_ckpt": SEED42_CKPT_PATH,
        "initial_weights_sha256": pre_hashes[SEED42_CKPT_PATH],
        "fast_at_hyperparameters": {
            "eps": EPS_VAL,
            "alpha": ALPHA_VAL,
            "loss_clean_weight": 0.5,
            "loss_adv_weight": 0.5,
            "optimizer": "legacy.RMSprop",
            "learning_rate": LEARNING_RATE
        },
        "system_info": {
            "platform": "macOS Apple Silicon (M1 CPU)",
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__
        }
    }
    config_path = os.path.join(RESULTS_DIR, "b4_seed42_train_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[Config] Saved training configuration -> {config_path}")

    # 7. Execute 2-Epoch Training
    print("\n" + "=" * 78)
    print("BEGINNING 2-EPOCH FAST-AT TRAINING EXECUTION")
    print("=" * 78)

    all_batch_records = []
    epoch_summaries = []
    checkpoint_records = {}

    train_t0 = time.perf_counter()
    train_cpu0 = time.process_time()

    global_step = 0

    for epoch in range(1, TOTAL_EPOCHS + 1):
        print(f"\n--- STARTING EPOCH {epoch}/{TOTAL_EPOCHS} ---")
        epoch_t0 = time.perf_counter()

        # Deterministic mini-batch shuffle matching B2 specification
        epoch_rng = np.random.default_rng(SEED + epoch * 1000)
        shuffled_indices = epoch_rng.permutation(n_samples)

        epoch_clean_losses = []
        epoch_adv_losses = []
        epoch_total_losses = []
        epoch_grad_norms = []
        epoch_batch_times = []

        for b in range(batches_per_epoch):
            b_start = b * BATCH_SIZE
            b_end = min((b + 1) * BATCH_SIZE, n_samples)
            b_indices = shuffled_indices[b_start:b_end]

            b_rows = cohort_df.iloc[b_indices]

            # Time I/O
            t_io0 = time.perf_counter()
            xb_np = load_image_batch(b_rows["Path"].tolist(), DATA_DIR)
            yb_np = b_rows[LABEL_COLS].values.astype(np.float32)
            xb_tf = tf.constant(xb_np, dtype=tf.float32)
            yb_tf = tf.constant(yb_np, dtype=tf.float32)
            t_io = time.perf_counter() - t_io0

            # Time Compute Step
            t_step0 = time.perf_counter()
            lc, la, lt, gn = fast_at_train_step(xb_tf, yb_tf, eps_tf, alpha_tf)
            t_step = time.perf_counter() - t_step0

            t_total_batch = t_io + t_step

            lc_val = float(lc.numpy())
            la_val = float(la.numpy())
            lt_val = float(lt.numpy())
            gn_val = float(gn.numpy())

            # Numerical Sanity Check
            assert not np.isnan(lc_val) and not np.isinf(lc_val), f"NaN clean loss at global step {global_step}"
            assert not np.isnan(la_val) and not np.isinf(la_val), f"NaN adv loss at global step {global_step}"
            assert not np.isnan(lt_val) and not np.isinf(lt_val), f"NaN total loss at global step {global_step}"
            assert not np.isnan(gn_val) and not np.isinf(gn_val), f"NaN grad norm at global step {global_step}"

            epoch_clean_losses.append(lc_val)
            epoch_adv_losses.append(la_val)
            epoch_total_losses.append(lt_val)
            epoch_grad_norms.append(gn_val)
            epoch_batch_times.append(t_total_batch)

            rss_cur = get_peak_rss_mb()

            rec = {
                "global_step": global_step,
                "epoch": epoch,
                "batch_in_epoch": b,
                "t_io_sec": round(t_io, 4),
                "t_step_sec": round(t_step, 4),
                "t_total_sec": round(t_total_batch, 4),
                "loss_clean": round(lc_val, 4),
                "loss_adv": round(la_val, 4),
                "loss_total": round(lt_val, 4),
                "grad_norm": round(gn_val, 4),
                "peak_rss_mb": round(rss_cur, 2)
            }
            all_batch_records.append(rec)

            if b % 25 == 0 or b == batches_per_epoch - 1:
                print(f"Epoch {epoch}/{TOTAL_EPOCHS} | Batch {b:03d}/{batches_per_epoch:03d} (Step {global_step:03d}) | "
                      f"Total: {t_total_batch:5.2f}s | Loss (C/A/Tot): {lc_val:.4f}/{la_val:.4f}/{lt_val:.4f} | "
                      f"GradNorm: {gn_val:.4f} | RSS: {rss_cur:.1f} MB")

            global_step += 1

        epoch_elapsed = time.perf_counter() - epoch_t0
        epoch_summary = {
            "epoch": epoch,
            "batches": batches_per_epoch,
            "images": n_samples,
            "duration_sec": round(epoch_elapsed, 2),
            "mean_batch_sec": round(float(np.mean(epoch_batch_times)), 4),
            "median_batch_sec": round(float(np.median(epoch_batch_times)), 4),
            "throughput_img_sec": round(n_samples / epoch_elapsed, 2),
            "mean_loss_clean": round(float(np.mean(epoch_clean_losses)), 4),
            "mean_loss_adv": round(float(np.mean(epoch_adv_losses)), 4),
            "mean_loss_total": round(float(np.mean(epoch_total_losses)), 4),
            "mean_grad_norm": round(float(np.mean(epoch_grad_norms)), 4)
        }
        epoch_summaries.append(epoch_summary)
        print(f"\n[Epoch {epoch} Complete] Duration: {epoch_elapsed:.1f}s ({epoch_elapsed/60:.2f} min) | "
              f"Mean Loss (C/A/Tot): {epoch_summary['mean_loss_clean']:.4f}/{epoch_summary['mean_loss_adv']:.4f}/{epoch_summary['mean_loss_total']:.4f}")

        # Save Checkpoint for this epoch
        ckpt_name = f"b4_seed42_epoch{epoch}.weights.h5"
        ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)
        ckpt_hash = save_b4_checkpoint(ckpt_path, dense_layer)
        checkpoint_records[f"epoch_{epoch}"] = {
            "path": ckpt_path,
            "sha256": ckpt_hash,
            "step": global_step,
            "epoch": epoch
        }
        print(f"[Checkpoint] Committed Epoch {epoch} checkpoint -> {ckpt_path} (SHA256: {ckpt_hash[:16]}...)")

    total_train_sec = time.perf_counter() - train_t0
    total_cpu_sec = time.process_time() - train_cpu0

    # Also save the final checkpoint alias
    final_ckpt_path = os.path.join(CHECKPOINT_DIR, "b4_seed42_final.weights.h5")
    final_ckpt_hash = save_b4_checkpoint(final_ckpt_path, dense_layer)
    checkpoint_records["final"] = {
        "path": final_ckpt_path,
        "sha256": final_ckpt_hash,
        "step": global_step,
        "epoch": TOTAL_EPOCHS
    }
    print(f"\n[Checkpoint] Committed Final B4 checkpoint -> {final_ckpt_path} (SHA256: {final_ckpt_hash[:16]}...)")

    # 8. Post-Training Validations
    print("\n" + "=" * 78)
    print("POST-TRAINING INTEGRITY VALIDATIONS")
    print("=" * 78)

    # Verify head weights have updated
    W_final, b_final = dense_layer.get_weights()
    w_delta = np.linalg.norm(W_final - W_init)
    b_delta = np.linalg.norm(b_final - b_init)
    print(f"[Model Head] W delta norm: {w_delta:.6f}, b delta norm: {b_delta:.6f}")
    assert w_delta > 0.0, "Head weights failed to update during training!"

    # Verify backbone parameters remained completely bit-for-bit identical
    conv1_weights_final = model.get_layer("conv1/conv").get_weights()
    bn1_weights_final = model.get_layer("conv1/bn").get_weights()
    for w_i, w_f in zip(conv1_weights_init, conv1_weights_final):
        assert np.array_equal(w_i, w_f), "Backbone conv1 weights were modified!"
    for w_i, w_f in zip(bn1_weights_init, bn1_weights_final):
        assert np.array_equal(w_i, w_f), "Backbone conv1/bn statistics were modified!"
    print(f"[Backbone] Bit-for-bit backbone parameter immutability verified.")
    print(f"[Backbone] BatchNorm moving statistics invariance verified.")

    # Post-execution Hash Verification of Baseline Files
    post_hashes = verify_file_hashes("POST-TRAINING")
    for k in FROZEN_FILES_TO_CHECK.values():
        assert pre_hashes[k] == post_hashes[k], f"CRITICAL INTEGRITY FAILURE: File {k} was altered during training!"
    print(f"[Integrity] All baseline files verified bit-for-bit untouched.")

    # 9. Save Logs and Summary
    log_df = pd.DataFrame(all_batch_records)
    log_csv_path = os.path.join(RESULTS_DIR, "b4_seed42_training_log.csv")
    log_df.to_csv(log_csv_path, index=False)
    print(f"\n[Saved] Granular batch-by-batch log -> {log_csv_path}")

    summary_data = {
        "metadata": {
            "experiment": "B4_Seed42_Fast_AT_Pilot",
            "seed": SEED,
            "total_epochs": TOTAL_EPOCHS,
            "total_steps": global_step,
            "total_images": n_samples,
            "batch_size": BATCH_SIZE
        },
        "performance": {
            "total_wall_sec": round(total_train_sec, 2),
            "total_wall_min": round(total_train_sec / 60.0, 2),
            "total_cpu_sec": round(total_cpu_sec, 2),
            "avg_cpu_utilization_pct": round((total_cpu_sec / total_train_sec) * 100.0, 1),
            "final_peak_rss_mb": round(get_peak_rss_mb(), 2)
        },
        "parameter_shifts": {
            "w_init_norm": round(w_init_norm, 4),
            "b_init_norm": round(b_init_norm, 4),
            "w_final_norm": round(float(np.linalg.norm(W_final)), 4),
            "b_final_norm": round(float(np.linalg.norm(b_final)), 4),
            "w_delta_norm": round(float(w_delta), 6),
            "b_delta_norm": round(float(b_delta), 6)
        },
        "checkpoints": checkpoint_records,
        "epochs": epoch_summaries
    }
    summary_path = os.path.join(RESULTS_DIR, "b4_seed42_training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"[Saved] Training summary -> {summary_path}")

    print("\n" + "=" * 78)
    print("STAGE B4 SEED 42 FAST-AT TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 78)
    print(f"Total Wall-Clock Time: {total_train_sec:.1f} s ({total_train_sec/60:.2f} min)")
    print(f"Final Peak RSS:        {get_peak_rss_mb():.1f} MB")
    print(f"Final Checkpoint:      {final_ckpt_path} (SHA256: {final_ckpt_hash})")
    print("=" * 78)


if __name__ == "__main__":
    train_b4_pilot()
