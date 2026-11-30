#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A Partial Backbone Pilot Training Script
===========================================================
Trains Model C (Standard BCE) or Model D (Corrected Fast-AT) on Seed 42:
- Backbone: DenseNet-121 initialized from B0 with B2-B Seed 42 head weights.
- Trainable: 4 Conv2D layers (conv5_block15_1_conv, conv5_block15_2_conv,
             conv5_block16_1_conv, conv5_block16_2_conv) + linear head (dense).
- Frozen: All other 424 layers, including all BatchNorm layers (training=False).
- Training Cohort: 3,200 images from b4_train_cohort_3200.csv.
- Batch Size: 16 (200 batches/epoch, 2 epochs = 400 optimizer steps).
- Head LR: 1e-4, Backbone LR: 1e-5 (RMSprop rho=0.9, eps=1e-7).
"""

import os
import sys
import time
import json
import resource
import argparse
from typing import Tuple, List, Dict, Any

import numpy as np
import pandas as pd
from PIL import Image
import h5py

import tensorflow as tf
import tf_keras as keras

MODEL_B0_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
B2_SEED42_CKPT = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
DATA_DIR = "/Users/aady/Downloads/archive"
TRAIN_COHORT_CSV = "data/splits/b4_train_cohort_3200.csv"
DEV_SUBSET_CSV = "data/splits/b3_core_subset_500.csv"

EPS_VAL = 4.0 / 255.0
IMG_SIZE = (224, 224)

LABEL_COLS = [
    "label_Atelectasis",
    "label_Cardiomegaly",
    "label_Consolidation",
    "label_Edema",
    "label_Pleural Effusion"
]

UNFROZEN_CONV_NAMES = [
    "conv5_block15_1_conv",
    "conv5_block15_2_conv",
    "conv5_block16_1_conv",
    "conv5_block16_2_conv"
]

def load_image(path: str) -> np.ndarray:
    clean_p = path.replace("CheXpert-v1.0-small/", "")
    full_p = os.path.join(DATA_DIR, clean_p)
    with Image.open(full_p) as img:
        img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
        arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    return arr

def build_model(seed: int) -> Tuple[keras.Model, List[tf.Variable], List[tf.Variable]]:
    print(f"[Model] Loading base DenseNet-121 from {MODEL_B0_PATH}...")
    model = keras.models.load_model(MODEL_B0_PATH, compile=False)
    dense_layer = model.get_layer("dense")

    # Load B2-B Seed 42 initial weights
    print(f"[Model] Initializing classification head from {B2_SEED42_CKPT}...")
    with h5py.File(B2_SEED42_CKPT, "r") as f:
        W = f["layers/dense/vars/0"][:]
        b = f["layers/dense/vars/1"][:]
    dense_layer.set_weights([W, b])

    # Explicit layer unfreezing
    target_trainable = set(UNFROZEN_CONV_NAMES + ["dense"])
    for layer in model.layers:
        if layer.name in target_trainable:
            layer.trainable = True
        else:
            layer.trainable = False

    # Assert BN layers are strictly non-trainable
    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            assert layer.trainable is False, f"BN layer {layer.name} is trainable!"

    conv_vars = [w for w in model.trainable_weights if "dense" not in w.name]
    head_vars = [w for w in model.trainable_weights if "dense" in w.name]

    print(f"[Model] Trainable setup complete:")
    print(f"  Backbone trainable conv vars: {len(conv_vars)} ({[v.name for v in conv_vars]})")
    print(f"  Head trainable vars:          {len(head_vars)} ({[v.name for v in head_vars]})")
    print(f"  Total trainable params:       {sum(int(np.prod(v.shape)) for v in conv_vars + head_vars):,}")

    return model, conv_vars, head_vars

def train_model(
    model_type: str,
    seed: int = 42,
    epochs: int = 2,
    batch_size: int = 16,
    head_lr: float = 1e-4,
    backbone_lr: float = 1e-5,
    output_dir: str = "research_improvements/stage_3a"
):
    assert model_type in ["C", "D"], f"Invalid model_type: {model_type}"
    print("=" * 80)
    print(f"FARMUR-CXR: Training Model {model_type} (Seed {seed})")
    print(f"Type: {'Standard BCE' if model_type == 'C' else 'Corrected Fast-AT'}")
    print(f"Epochs: {epochs} | Batch size: {batch_size} | Head LR: {head_lr} | Backbone LR: {backbone_lr}")
    print("=" * 80)

    ckpt_dir = os.path.join(output_dir, "checkpoints")
    manifests_dir = os.path.join(output_dir, "manifests")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(manifests_dir, exist_ok=True)

    # Set seeds
    np.random.seed(seed)
    tf.random.set_seed(seed)

    model, conv_vars, head_vars = build_model(seed)
    all_trainable_vars = conv_vars + head_vars
    n_conv = len(conv_vars)

    opt_head = keras.optimizers.legacy.RMSprop(learning_rate=head_lr, rho=0.9, epsilon=1e-7)
    opt_backbone = keras.optimizers.legacy.RMSprop(learning_rate=backbone_lr, rho=0.9, epsilon=1e-7)

    # Step functions
    @tf.function
    def train_step_c(x, y):
        with tf.GradientTape() as tape:
            logits = model(x, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
        grads = tape.gradient(loss, all_trainable_vars)
        opt_backbone.apply_gradients(zip(grads[:n_conv], conv_vars))
        opt_head.apply_gradients(zip(grads[n_conv:], head_vars))
        return loss, loss, tf.constant(0.0, dtype=tf.float32)

    @tf.function
    def train_step_d(x, y):
        # Step 1: Input gradient
        with tf.GradientTape() as tape_in:
            tape_in.watch(x)
            logits_clean = model(x, training=False)
            loss_clean = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_clean))
        grad_x = tape_in.gradient(loss_clean, x)
        x_adv = tf.clip_by_value(x + EPS_VAL * tf.sign(grad_x), 0.0, 1.0)

        # Step 2: Combined update
        with tf.GradientTape() as tape_train:
            l_clean = model(x, training=False)
            l_adv = model(x_adv, training=False)
            loss_c = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=l_clean))
            loss_a = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=l_adv))
            total_loss = 0.5 * loss_c + 0.5 * loss_a
        grads = tape_train.gradient(total_loss, all_trainable_vars)
        opt_backbone.apply_gradients(zip(grads[:n_conv], conv_vars))
        opt_head.apply_gradients(zip(grads[n_conv:], head_vars))
        return total_loss, loss_c, loss_a

    train_step_fn = train_step_c if model_type == "C" else train_step_d

    # Load Training Cohort
    df_train = pd.read_csv(TRAIN_COHORT_CSV)
    n_samples = len(df_train)
    n_batches = int(np.ceil(n_samples / batch_size))
    print(f"[Data] Training cohort loaded: {n_samples} images ({n_batches} batches per epoch).")

    log_records = []
    global_step = 0
    t_start_training = time.perf_counter()

    for epoch in range(1, epochs + 1):
        print(f"\n>>> Starting Epoch {epoch}/{epochs} (Seed {seed}, Model {model_type})")
        # Shuffle deterministically per epoch
        epoch_rng = np.random.RandomState(seed + epoch * 1000)
        shuffled_indices = epoch_rng.permutation(n_samples)
        epoch_df = df_train.iloc[shuffled_indices].reset_index(drop=True)

        epoch_loss_total = 0.0
        epoch_loss_clean = 0.0
        epoch_loss_adv = 0.0
        t_epoch_start = time.perf_counter()

        for b in range(n_batches):
            b_start = b * batch_size
            b_end = min((b + 1) * batch_size, n_samples)
            sub_b = epoch_df.iloc[b_start:b_end]

            # Load images
            imgs = [load_image(p) for p in sub_b["Path"]]
            xb = tf.constant(np.stack(imgs, axis=0), dtype=tf.float32)
            yb = tf.constant(sub_b[LABEL_COLS].values.astype(np.float32), dtype=tf.float32)

            t_step_0 = time.perf_counter()
            tot_l, clean_l, adv_l = train_step_fn(xb, yb)
            t_step_1 = time.perf_counter()

            global_step += 1
            l_tot_val = float(tot_l)
            l_cln_val = float(clean_l)
            l_adv_val = float(adv_l)

            epoch_loss_total += l_tot_val
            epoch_loss_clean += l_cln_val
            epoch_loss_adv += l_adv_val

            log_records.append({
                "global_step": global_step,
                "epoch": epoch,
                "batch": b + 1,
                "batch_samples": len(sub_b),
                "total_loss": round(l_tot_val, 6),
                "clean_loss": round(l_cln_val, 6),
                "adv_loss": round(l_adv_val, 6) if model_type == "D" else None,
                "step_time_sec": round(t_step_1 - t_step_0, 4)
            })

            if (b + 1) % 25 == 0 or (b + 1) == n_batches:
                elapsed = time.perf_counter() - t_epoch_start
                avg_b_loss = epoch_loss_total / (b + 1)
                print(f"  Epoch {epoch} | Batch {b+1:3d}/{n_batches} | Avg Loss: {avg_b_loss:.5f} | Step Time: {t_step_1 - t_step_0:.3f}s | Elapsed: {elapsed:.1f}s")

        t_epoch_end = time.perf_counter()
        mean_epoch_loss = epoch_loss_total / n_batches
        print(f"--- Epoch {epoch} Complete --- Mean Loss: {mean_epoch_loss:.5f} | Time: {t_epoch_end - t_epoch_start:.1f}s ({ (t_epoch_end - t_epoch_start)/60:.2f} min)")

        # Save Epoch Checkpoint
        epoch_ckpt_path = os.path.join(ckpt_dir, f"model_{model_type}_seed{seed}_epoch{epoch}.weights.h5")
        model.save_weights(epoch_ckpt_path)
        print(f"[Checkpoint] Saved Epoch {epoch} weights -> {epoch_ckpt_path}")

    t_total_training = time.perf_counter() - t_start_training

    # Save Final Checkpoint
    final_ckpt_path = os.path.join(ckpt_dir, f"model_{model_type}_seed{seed}_final.weights.h5")
    model.save_weights(final_ckpt_path)
    print(f"\n[Final Checkpoint] Saved final weights -> {final_ckpt_path}")
    print(f"[Complete] Total training time: {t_total_training:.1f}s ({t_total_training/60:.2f} minutes).")

    # Save Training Log CSV
    log_df = pd.DataFrame(log_records)
    log_csv_path = os.path.join(manifests_dir, f"model_{model_type}_seed{seed}_training_log.csv")
    log_df.to_csv(log_csv_path, index=False)
    print(f"[Saved] Training log CSV -> {log_csv_path}")

    return {
        "model_type": model_type,
        "seed": seed,
        "total_steps": global_step,
        "total_runtime_sec": round(t_total_training, 2),
        "total_runtime_min": round(t_total_training / 60.0, 2),
        "final_loss": round(float(log_records[-1]["total_loss"]), 6),
        "final_checkpoint": final_ckpt_path,
        "log_csv": log_csv_path
    }

def main():
    parser = argparse.ArgumentParser(description="Stage 3A Partial Backbone Training")
    parser.add_argument("--model-type", type=str, required=True, choices=["C", "D"],
                        help="Model type: C (Standard BCE) or D (Fast-AT)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs (default: 2)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--head-lr", type=float, default=1e-4, help="Classifier head learning rate")
    parser.add_argument("--backbone-lr", type=float, default=1e-5, help="Backbone conv learning rate")
    parser.add_argument("--output-dir", type=str, default="research_improvements/stage_3a")
    args = parser.parse_args()

    res = train_model(
        model_type=args.model_type,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        output_dir=args.output_dir
    )
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
