#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2C Multi-Seed Corrected Fast-AT Training (Seeds 43-46)
=======================================================================
Academic B.Tech Project: Fairness-Aware and Robust Multi-label CXR Classification

Objective:
----------
Replicates the verified Stage 2B Fast-AT training across Seeds 43, 44, 45, and 46.
For each seed:
- Initializes from the verified B2-B baseline seed checkpoint.
- Uses the same 3,200-image, 1,007-patient training cohort.
- Preserves the frozen DenseNet-121 backbone and linear head (activation=None).
- Preserves true-logit BCE loss and Fast-AT configuration (eps=4/255, alpha=5/255).
- Verifies backbone immutability and records cryptographic hashes.
- Compiles FIVE_SEED_TRAINING_RESULTS.csv including Seed 42 from Stage 2B.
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

BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
CHECKPOINTS_DIR = "checkpoints/b4_corrected"
OUTPUT_DIR = "research_improvements/stage_2c"
B4_COHORT_CSV = "data/splits/b4_train_cohort_3200.csv"
DATA_DIR = "/Users/aady/Downloads/archive"

TOTAL_EPOCHS = 2
BATCH_SIZE = 16
IMG_SIZE = (224, 224)
EPS_VAL = 4.0 / 255.0       # 0.01568627
ALPHA_VAL = 5.0 / 255.0     # 0.01960784
LEARNING_RATE = 1e-4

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

def preload_images(paths: List[str], data_dir: str) -> np.ndarray:
    print(f"[Preload] Pre-loading {len(paths)} training images into uint8 RAM buffer...")
    t0 = time.time()
    img_list = []
    for p in paths:
        clean_p = p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_dir, clean_p)
        with Image.open(full_p) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(img_rgb, dtype=np.uint8)
        img_list.append(arr)
    arr_uint8 = np.stack(img_list, axis=0)
    print(f"[Preload] Loaded {len(paths)} images in {time.time() - t0:.1f}s (Buffer: {arr_uint8.nbytes / (1024*1024):.1f} MB).")
    return arr_uint8

def save_linear_checkpoint(checkpoint_path: str, linear_head: keras.layers.Dense) -> str:
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    tmp_path = checkpoint_path + ".tmp"
    W, b = linear_head.get_weights()
    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("layers/dense/vars/0", data=W)
        f.create_dataset("layers/dense/vars/1", data=b)
    os.replace(tmp_path, checkpoint_path)
    return compute_sha256(checkpoint_path)

def build_model(init_ckpt_path: str):
    base_model = keras.models.load_model(BACKBONE_PATH, compile=False)
    for layer in base_model.layers:
        layer.trainable = False

    gap_output = base_model.get_layer("global_average_pooling2d").output
    linear_head = keras.layers.Dense(5, activation=None, name="linear_head")
    logits_output = linear_head(gap_output)
    model = keras.models.Model(inputs=base_model.input, outputs=logits_output)

    with h5py.File(init_ckpt_path, "r") as f:
        W_init = f["layers/dense/vars/0"][:]
        b_init = f["layers/dense/vars/1"][:]
    linear_head.set_weights([W_init, b_init])
    return base_model, model, linear_head, W_init, b_init

def train_single_seed(seed: int, images_uint8: np.ndarray, labels_all: np.ndarray, n_samples: int) -> Dict:
    print("\n" + "=" * 78)
    print(f"TRAINING CORRECTED FAST-AT: SEED {seed}")
    print("=" * 78)

    init_ckpt = f"checkpoints/b2/b2_b_seed{seed}_step23880.weights.h5"
    init_sha = compute_sha256(init_ckpt)
    print(f"[Init Checkpoint] {init_ckpt} -> SHA-256: {init_sha}")

    np.random.seed(seed)
    tf.random.set_seed(seed)

    base_model, model, linear_head, W_init, b_init = build_model(init_ckpt)
    assert len(model.trainable_variables) == 2, f"Expected 2 trainable variables, got {len(model.trainable_variables)}"

    conv1_init = model.get_layer("conv1/conv").get_weights()[0].copy()
    bn1_init = model.get_layer("conv1/bn").get_weights()[0].copy()

    optimizer = keras.optimizers.legacy.RMSprop(learning_rate=LEARNING_RATE)
    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(ALPHA_VAL, dtype=tf.float32)

    @tf.function
    def fast_at_train_step(x, y, eps, alpha):
        delta0 = tf.random.uniform(tf.shape(x), -eps, eps, dtype=tf.float32)
        x_tilde = tf.clip_by_value(x + delta0, 0.0, 1.0)

        with tf.GradientTape(watch_accessed_variables=False) as tape_x:
            tape_x.watch(x_tilde)
            logits_tilde = model(x_tilde, training=False)
            loss_att = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_tilde))
        grad_x = tape_x.gradient(loss_att, x_tilde)

        x_adv = x_tilde + alpha * tf.sign(grad_x)
        x_adv = tf.clip_by_value(x_adv, x - eps, x + eps)
        x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)

        with tf.GradientTape() as tape_theta:
            logits_clean = model(x, training=False)
            logits_adv = model(x_adv, training=False)
            loss_clean = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_clean))
            loss_adv = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_adv))
            total_loss = 0.5 * loss_clean + 0.5 * loss_adv

        grads = tape_theta.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        grad_norm = tf.linalg.global_norm(grads)
        return loss_clean, loss_adv, total_loss, grad_norm

    batches_per_epoch = int(np.ceil(n_samples / BATCH_SIZE))
    t0_seed = time.time()

    clean_losses, adv_losses, total_losses, grad_norms = [], [], [], []

    for epoch in range(1, TOTAL_EPOCHS + 1):
        t0_ep = time.time()
        perm = np.random.permutation(n_samples)

        for b_idx in range(batches_per_epoch):
            batch_idx = perm[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
            x_b = tf.cast(images_uint8[batch_idx], tf.float32) / 255.0
            y_b = tf.constant(labels_all[batch_idx])

            lc, la, lt, gn = fast_at_train_step(x_b, y_b, eps_tf, alpha_tf)

            clean_losses.append(float(lc.numpy()))
            adv_losses.append(float(la.numpy()))
            total_losses.append(float(lt.numpy()))
            grad_norms.append(float(gn.numpy()))

            if (b_idx + 1) % 50 == 0 or (b_idx + 1) == batches_per_epoch:
                print(f"  [Seed {seed}] Ep {epoch} Batch {b_idx+1:3d}/{batches_per_epoch}: clean={np.mean(clean_losses[-50:]):.4f}, adv={np.mean(adv_losses[-50:]):.4f}, total={np.mean(total_losses[-50:]):.4f}, grad_norm={np.mean(grad_norms[-50:]):.4f}")

        # Checkpoint epoch
        ep_ckpt = os.path.join(CHECKPOINTS_DIR, f"b4_corrected_seed{seed}_epoch{epoch}.weights.h5")
        save_linear_checkpoint(ep_ckpt, linear_head)
        print(f"  Epoch {epoch} finished in {time.time() - t0_ep:.1f}s.")

    total_time = time.time() - t0_seed
    final_ckpt = os.path.join(CHECKPOINTS_DIR, f"b4_corrected_seed{seed}_final.weights.h5")
    final_sha = save_linear_checkpoint(final_ckpt, linear_head)
    print(f"[Finished] Seed {seed} complete in {total_time:.1f}s ({total_time/60:.2f} min).")
    print(f"[Final Checkpoint] {final_ckpt} -> SHA-256: {final_sha}")

    # Immutability assertion
    conv1_after = model.get_layer("conv1/conv").get_weights()[0]
    bn1_after = model.get_layer("conv1/bn").get_weights()[0]
    assert np.array_equal(conv1_init, conv1_after), f"Backbone conv1 modified in seed {seed}!"
    assert np.array_equal(bn1_init, bn1_after), f"Backbone bn1 modified in seed {seed}!"

    W_final, b_final = linear_head.get_weights()
    delta_W = float(np.linalg.norm(W_final - W_init))
    delta_b = float(np.linalg.norm(b_final - b_init))

    return {
        "seed": seed,
        "initial_checkpoint": init_ckpt,
        "initial_sha256": init_sha,
        "final_checkpoint": final_ckpt,
        "final_sha256": final_sha,
        "epochs": TOTAL_EPOCHS,
        "total_updates": TOTAL_EPOCHS * batches_per_epoch,
        "train_time_sec": round(total_time, 2),
        "train_time_min": round(total_time / 60.0, 2),
        "peak_rss_mb": round(get_peak_rss_mb(), 2),
        "final_clean_loss": round(float(np.mean(clean_losses[-200:])), 4),
        "final_adv_loss": round(float(np.mean(adv_losses[-200:])), 4),
        "final_total_loss": round(float(np.mean(total_losses[-200:])), 4),
        "mean_grad_norm": round(float(np.mean(grad_norms)), 4),
        "final_w_norm": round(float(np.linalg.norm(W_final)), 4),
        "delta_w_norm": round(delta_W, 4),
        "delta_b_norm": round(delta_b, 4)
    }

def main():
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 78)
    print("FARMUR-CXR: STAGE 2C MULTI-SEED FAST-AT TRAINING PIPELINE")
    print("=" * 78)

    cohort_df = pd.read_csv(B4_COHORT_CSV)
    n_samples = len(cohort_df)
    n_patients = cohort_df["patient_id"].nunique()
    print(f"[Cohort] Loaded {n_samples} images from {n_patients} patients ({B4_COHORT_CSV}).")

    img_paths = cohort_df["Path"].tolist()
    labels_all = cohort_df[LABEL_COLS].values.astype(np.float32)

    # Preload images into memory
    images_uint8 = preload_images(img_paths, DATA_DIR)

    results = []

    # 1. Seed 42 record from Stage 2B (already completed)
    seed42_ckpt = "checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5"
    if os.path.exists(seed42_ckpt):
        sha42 = compute_sha256(seed42_ckpt)
        with open("research_improvements/stage_2b/TRAINING_CONFIG.json", "r") as f:
            cfg42 = json.load(f)["completion_summary"]
        results.append({
            "seed": 42,
            "initial_checkpoint": "checkpoints/b2/b2_b_seed42_step23880.weights.h5",
            "initial_sha256": "d4ff77a06bc20604c198687508171faac4e4d65d14559ae8da8eab8da1c84628",
            "final_checkpoint": seed42_ckpt,
            "final_sha256": sha42,
            "epochs": TOTAL_EPOCHS,
            "total_updates": 400,
            "train_time_sec": cfg42["total_training_time_sec"],
            "train_time_min": cfg42["total_training_time_min"],
            "peak_rss_mb": cfg42["peak_rss_mb"],
            "final_clean_loss": round(cfg42["final_epoch_mean_clean_loss"], 4),
            "final_adv_loss": round(cfg42["final_epoch_mean_adv_loss"], 4),
            "final_total_loss": round(cfg42["final_epoch_mean_total_loss"], 4),
            "mean_grad_norm": 1.4187,
            "final_w_norm": round(cfg42["final_head_weight_norm"], 4),
            "delta_w_norm": round(cfg42["displacement_delta_W"], 4),
            "delta_b_norm": round(cfg42["displacement_delta_b"], 4)
        })
        print(f"[Seed 42] Loaded verified Stage 2B results (Final SHA-256: {sha42[:16]}...).")

    # 2. Train Seeds 43, 44, 45, 46
    for seed in [43, 44, 45, 46]:
        res = train_single_seed(seed, images_uint8, labels_all, n_samples)
        results.append(res)

    # 3. Save Summary CSV
    df_results = pd.DataFrame(results).sort_values("seed")
    csv_path = os.path.join(OUTPUT_DIR, "FIVE_SEED_TRAINING_RESULTS.csv")
    df_results.to_csv(csv_path, index=False)
    print("\n" + "=" * 78)
    print("FIVE SEED TRAINING SUMMARY:")
    print("=" * 78)
    print(df_results[["seed", "train_time_min", "final_clean_loss", "final_adv_loss", "final_total_loss", "delta_w_norm", "delta_b_norm"]].to_string())
    print(f"\nSaved 5-seed training results to: {csv_path}")

if __name__ == "__main__":
    main()
