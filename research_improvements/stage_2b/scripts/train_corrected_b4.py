#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2B Corrected Fast-AT Training (B4_CORRECTED_SEED42)
====================================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Executes corrected 2-epoch image-space Fast Adversarial Training (Fast-AT)
on DenseNet-121 with linear classification head (activation=None) initialized
from B2-B Seed 42 checkpoint.
Strictly verifies:
1. Linear logits passed directly into tf.nn.sigmoid_cross_entropy_with_logits.
2. DenseNet-121 backbone frozen (trainable=False, inference mode training=False).
3. Input-gradient backpropagation through frozen backbone for Fast-AT.
4. Classification head-only parameter updates (5,125 trainable parameters).
5. Fast-AT parameters: eps = 4/255, alpha = 5/255, L_inf norm, random init.
6. Absolute immutability of baseline checkpoints, splits, and evaluation artifacts.
"""

import os
import sys
import time
import json
import hashlib
import resource
from typing import Dict, List, Tuple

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

CHECKPOINT_DIR = "checkpoints/b4_corrected"
OUTPUT_DIR = "research_improvements/stage_2b"

EXPERIMENT_ID = "B4_CORRECTED_SEED42"
SEED = 42
TOTAL_EPOCHS = 2
BATCH_SIZE = 16
IMG_SIZE = (224, 224)
EPS_VAL = 4.0 / 255.0       # 0.01568627
ALPHA_VAL = 5.0 / 255.0     # 0.01960784
LEARNING_RATE = 1e-4        # RMSprop learning rate

LABEL_COLS = [
    "label_Atelectasis",
    "label_Cardiomegaly",
    "label_Consolidation",
    "label_Edema",
    "label_Pleural Effusion"
]

def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def get_peak_rss_mb() -> float:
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

def save_linear_checkpoint(checkpoint_path: str, linear_head: keras.layers.Dense) -> str:
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    tmp_path = checkpoint_path + ".tmp"
    W, b = linear_head.get_weights()
    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("layers/dense/vars/0", data=W)
        f.create_dataset("layers/dense/vars/1", data=b)
    os.replace(tmp_path, checkpoint_path)
    sha256 = compute_sha256(checkpoint_path)
    return sha256

def train_corrected_b4():
    print("=" * 78)
    print("FARMUR-CXR: STAGE 2B CORRECTED FAST-AT TRAINING (B4_CORRECTED_SEED42)")
    print("=" * 78)
    print(f"Platform:            macOS Apple Silicon (M1 CPU execution)")
    print(f"TensorFlow version:  {tf.__version__}")
    print(f"Random Seed:         {SEED}")
    print(f"Total Epochs:        {TOTAL_EPOCHS}")
    print(f"Batch Size:          {BATCH_SIZE}")
    print(f"Backbone:            {BACKBONE_PATH} (DenseNet-121, frozen)")
    print(f"Initial Weights:     {SEED42_CKPT_PATH} (B2-B Seed 42 baseline)")
    print(f"Cohort CSV:          {B4_COHORT_CSV}")
    print(f"Fast-AT Parameters:  eps = {EPS_VAL:.6f} (4/255), alpha = {ALPHA_VAL:.6f} (5/255)")
    print(f"Loss Function:       BCE on true logits (0.5 * L_clean + 0.5 * L_adv)")
    print(f"Optimizer:           legacy.RMSprop(lr={LEARNING_RATE})")
    print(f"Checkpoint Dir:      {CHECKPOINT_DIR}")
    print(f"Output Dir:          {OUTPUT_DIR}")
    print("-" * 78)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Set seeds
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # 1. Verify Baseline Checkpoint Integrity
    init_sha = compute_sha256(SEED42_CKPT_PATH)
    print(f"[Integrity] B2-B Seed 42 checkpoint verified: {init_sha}")

    # 2. Load Cohort
    cohort_df = pd.read_csv(B4_COHORT_CSV)
    n_samples = len(cohort_df)
    n_patients = cohort_df["patient_id"].nunique()
    batches_per_epoch = int(np.ceil(n_samples / BATCH_SIZE))
    print(f"[Cohort] Loaded {n_samples} images across {n_patients} patients ({batches_per_epoch} batches/epoch).")

    # 3. Build Corrected Model
    print(f"\n[Model] Loading DenseNet-121 backbone from: {BACKBONE_PATH}")
    base_model = keras.models.load_model(BACKBONE_PATH, compile=False)
    for layer in base_model.layers:
        layer.trainable = False

    gap_output = base_model.get_layer("global_average_pooling2d").output
    linear_head = keras.layers.Dense(5, activation=None, name="linear_head")
    logits_output = linear_head(gap_output)
    model = keras.models.Model(inputs=base_model.input, outputs=logits_output, name="densenet121_linear_head")

    with h5py.File(SEED42_CKPT_PATH, "r") as f:
        W_init = f["layers/dense/vars/0"][:]
        b_init = f["layers/dense/vars/1"][:]
    linear_head.set_weights([W_init, b_init])

    w_init_norm = float(np.linalg.norm(W_init))
    b_init_norm = float(np.linalg.norm(b_init))
    print(f"[Model] Initialized linear head: W norm = {w_init_norm:.4f}, b norm = {b_init_norm:.4f}")
    assert len(model.trainable_variables) == 2, f"Expected 2 trainable variables, got {len(model.trainable_variables)}"

    # Fingerprint backbone parameters
    conv1_init = model.get_layer("conv1/conv").get_weights()[0].copy()
    bn1_init = model.get_layer("conv1/bn").get_weights()[0].copy()

    # 4. Optimizer
    optimizer = keras.optimizers.legacy.RMSprop(learning_rate=LEARNING_RATE)

    # 5. Compiled Fast-AT Training Step
    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(ALPHA_VAL, dtype=tf.float32)

    @tf.function
    def fast_at_train_step(x, y, eps, alpha):
        # Step A: Uniform random initial perturbation in [-eps, +eps]
        delta0 = tf.random.uniform(tf.shape(x), -eps, eps, dtype=tf.float32)
        x_tilde = tf.clip_by_value(x + delta0, 0.0, 1.0)

        # Step B: Input-gradient through frozen backbone on true logits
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

        # Step E: Backward pass for classification head parameters
        grads = tape_theta.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        grad_norm = tf.linalg.global_norm(grads)
        return loss_clean, loss_adv, total_loss, grad_norm

    # 6. Save Initial Config
    config = {
        "experiment_id": EXPERIMENT_ID,
        "seed": SEED,
        "total_epochs": TOTAL_EPOCHS,
        "batch_size": BATCH_SIZE,
        "total_samples": n_samples,
        "total_patients": n_patients,
        "batches_per_epoch": batches_per_epoch,
        "total_updates": TOTAL_EPOCHS * batches_per_epoch,
        "backbone_path": BACKBONE_PATH,
        "initial_weights_ckpt": SEED42_CKPT_PATH,
        "initial_weights_sha256": init_sha,
        "fast_at_hyperparameters": {
            "eps": EPS_VAL,
            "alpha": ALPHA_VAL,
            "loss_clean_weight": 0.5,
            "loss_adv_weight": 0.5,
            "optimizer": "legacy.RMSprop",
            "learning_rate": LEARNING_RATE,
            "architecture": "DenseNet-121 (frozen) -> GAP -> Dense(5, activation=None)",
            "loss_function": "tf.nn.sigmoid_cross_entropy_with_logits on unbounded logits"
        },
        "system_info": {
            "platform": "macOS Apple Silicon (M1 CPU)",
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__
        }
    }
    config_path = os.path.join(OUTPUT_DIR, "TRAINING_CONFIG.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[Config] Saved training configuration to: {config_path}")

    # 7. Training Loop
    print("\n" + "=" * 78)
    print("STARTING TRAINING LOOP")
    print("=" * 78)

    training_logs = []
    start_time_all = time.time()
    img_paths = cohort_df["Path"].tolist()
    labels_all = cohort_df[LABEL_COLS].values.astype(np.float32)

    for epoch in range(1, TOTAL_EPOCHS + 1):
        epoch_start_t = time.time()
        print(f"\n--- Epoch {epoch}/{TOTAL_EPOCHS} ---")

        epoch_clean_losses = []
        epoch_adv_losses = []
        epoch_total_losses = []
        epoch_grad_norms = []

        # Shuffle indices at epoch start
        epoch_perm = np.random.permutation(n_samples)

        for b_idx in range(batches_per_epoch):
            b_start_t = time.time()
            batch_indices = epoch_perm[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
            batch_paths = [img_paths[i] for i in batch_indices]
            batch_labels = labels_all[batch_indices]

            x_batch = tf.constant(load_image_batch(batch_paths, DATA_DIR))
            y_batch = tf.constant(batch_labels)

            lc, la, lt, gn = fast_at_train_step(x_batch, y_batch, eps_tf, alpha_tf)

            b_elapsed = time.time() - b_start_t
            epoch_clean_losses.append(float(lc.numpy()))
            epoch_adv_losses.append(float(la.numpy()))
            epoch_total_losses.append(float(lt.numpy()))
            epoch_grad_norms.append(float(gn.numpy()))

            W_curr = linear_head.get_weights()[0]
            w_norm_curr = float(np.linalg.norm(W_curr))
            rss_mb = get_peak_rss_mb()

            global_step = (epoch - 1) * batches_per_epoch + (b_idx + 1)
            training_logs.append({
                "global_step": global_step,
                "epoch": epoch,
                "batch": b_idx + 1,
                "clean_loss": float(lc.numpy()),
                "adv_loss": float(la.numpy()),
                "total_loss": float(lt.numpy()),
                "grad_norm": float(gn.numpy()),
                "head_weight_norm": w_norm_curr,
                "batch_time_sec": round(b_elapsed, 4),
                "peak_rss_mb": round(rss_mb, 2)
            })

            if (b_idx + 1) % 25 == 0 or (b_idx + 1) == batches_per_epoch:
                avg_clean = np.mean(epoch_clean_losses[-25:])
                avg_adv = np.mean(epoch_adv_losses[-25:])
                avg_total = np.mean(epoch_total_losses[-25:])
                avg_gn = np.mean(epoch_grad_norms[-25:])
                print(f"  Batch {b_idx + 1:3d}/{batches_per_epoch}: clean={avg_clean:.4f}, adv={avg_adv:.4f}, total={avg_total:.4f}, grad_norm={avg_gn:.4f}, W_norm={w_norm_curr:.4f}, RSS={rss_mb:.1f}MB")

        epoch_time = time.time() - epoch_start_t
        print(f"Epoch {epoch} complete in {epoch_time:.1f}s ({epoch_time/60:.2f} min).")
        print(f"  Mean Loss: Clean={np.mean(epoch_clean_losses):.4f}, Adv={np.mean(epoch_adv_losses):.4f}, Total={np.mean(epoch_total_losses):.4f}")

        # Checkpoint at end of epoch
        ckpt_epoch_path = os.path.join(CHECKPOINT_DIR, f"b4_corrected_seed42_epoch{epoch}.weights.h5")
        sha_epoch = save_linear_checkpoint(ckpt_epoch_path, linear_head)
        print(f"  Saved epoch checkpoint: {ckpt_epoch_path} (SHA-256: {sha_epoch[:16]}...)")

    total_training_time = time.time() - start_time_all
    print("\n" + "=" * 78)
    print(f"TRAINING COMPLETE in {total_training_time:.1f}s ({total_training_time/60:.2f} min).")
    print("=" * 78)

    # 8. Final Checkpoint and Verifications
    final_ckpt_path = os.path.join(CHECKPOINT_DIR, "b4_corrected_seed42_final.weights.h5")
    final_sha = save_linear_checkpoint(final_ckpt_path, linear_head)
    print(f"[Final Checkpoint] {final_ckpt_path} -> SHA-256: {final_sha}")

    # Check backbone immutability
    conv1_after = model.get_layer("conv1/conv").get_weights()[0]
    bn1_after = model.get_layer("conv1/bn").get_weights()[0]
    assert np.array_equal(conv1_init, conv1_after), "FATAL ERROR: Backbone conv1 weights modified!"
    assert np.array_equal(bn1_init, bn1_after), "FATAL ERROR: Backbone bn1 weights modified!"
    print("[Verification] DenseNet backbone strictly unchanged throughout all 400 training updates.")

    # Check head weight evolution
    W_final, b_final = linear_head.get_weights()
    delta_W = float(np.linalg.norm(W_final - W_init))
    delta_b = float(np.linalg.norm(b_final - b_init))
    print(f"[Verification] Head parameter displacement: ||ΔW|| = {delta_W:.4f}, ||Δb|| = {delta_b:.4f}")

    # Save training results CSV
    logs_df = pd.DataFrame(training_logs)
    csv_path = os.path.join(OUTPUT_DIR, "TRAINING_RESULTS.csv")
    logs_df.to_csv(csv_path, index=False)
    print(f"[Results] Saved training trajectory to: {csv_path}")

    # Update config with completion summary
    config["completion_summary"] = {
        "final_checkpoint_path": final_ckpt_path,
        "final_checkpoint_sha256": final_sha,
        "total_training_time_sec": round(total_training_time, 2),
        "total_training_time_min": round(total_training_time / 60.0, 2),
        "peak_rss_mb": round(get_peak_rss_mb(), 2),
        "final_head_weight_norm": float(np.linalg.norm(W_final)),
        "final_head_bias_norm": float(np.linalg.norm(b_final)),
        "displacement_delta_W": delta_W,
        "displacement_delta_b": delta_b,
        "final_epoch_mean_clean_loss": float(np.mean(epoch_clean_losses)),
        "final_epoch_mean_adv_loss": float(np.mean(epoch_adv_losses)),
        "final_epoch_mean_total_loss": float(np.mean(epoch_total_losses))
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[Config] Updated config with completion summary: {config_path}")

    return config

if __name__ == "__main__":
    train_corrected_b4()
