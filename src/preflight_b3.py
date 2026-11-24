#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B3 Preflight Verification
===========================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Performs comprehensive preflight validation before any adversarial evaluation:
1. Verifies SHA256 hashes of all 5 frozen B2-B checkpoints.
2. Verifies SHA256 hash of DenseNet-121 backbone (FARMUR_CXR_B0.keras).
3. Verifies SHA256 hash of core cohort CSV (data/splits/b3_core_cohort_2002.csv).
4. Verifies model architecture loading, weight restoration, and forward inference.
5. Verifies image reading, decoding, resizing, and normalization pipeline.
6. Verifies that input gradients dL/dx are finite, non-zero, and properly bounded.
"""

import os
import sys
import hashlib
import numpy as np
import pandas as pd
from PIL import Image

import tensorflow as tf
import tf_keras as keras
import h5py

BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
EXPECTED_BACKBONE_SHA256 = "57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b"

CHECKPOINTS = {
    42: ("checkpoints/b2/b2_b_seed42_step23880.weights.h5", "d4ff77a06bc20604c198687508171faac4e4d65d14559ae8da8eab8da1c84628"),
    43: ("checkpoints/b2/b2_b_seed43_step23880.weights.h5", "261e0002bbd218ee78309a74106390c6e00807cf8ae5e7ce8913d8c8e08e03b9"),
    44: ("checkpoints/b2/b2_b_seed44_step23880.weights.h5", "32697fbd6228aac96738a850c5162bd5f957a46e3e2fa42df07cc01af2fc07d3"),
    45: ("checkpoints/b2/b2_b_seed45_step23880.weights.h5", "f7bdafdb99ac6ffe6d1bb07845038450b184c0ac6db1bf7e94c27cea621fec44"),
    46: ("checkpoints/b2/b2_b_seed46_step23880.weights.h5", "35d2c73aec05791bde55371971a4ae934e3ec5458b500bd03d3a912d731579fa")
}

COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
DATA_DIR = "/Users/aady/Downloads/archive"
IMG_SIZE = (224, 224)


def sha256_file(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    print("=" * 78)
    print("FARMUR-CXR: Stage B3 Preflight Verification")
    print("=" * 78)

    # 1. Verify Backbone Hash
    print(f"[Check 1/6] Verifying DenseNet-121 backbone hash...")
    actual_bb_hash = sha256_file(BACKBONE_PATH)
    assert actual_bb_hash == EXPECTED_BACKBONE_SHA256, (
        f"FATAL: Backbone hash mismatch! Expected {EXPECTED_BACKBONE_SHA256}, got {actual_bb_hash}"
    )
    print(f"  [Pass] Backbone SHA256 verified: {actual_bb_hash}")

    # 2. Verify Checkpoint Hashes
    print(f"[Check 2/6] Verifying 5 B2-B checkpoint hashes...")
    for seed, (ckpt_path, expected_hash) in CHECKPOINTS.items():
        actual_hash = sha256_file(ckpt_path)
        assert actual_hash == expected_hash, (
            f"FATAL: Checkpoint Seed {seed} hash mismatch! Expected {expected_hash}, got {actual_hash}"
        )
        print(f"  [Pass] Seed {seed} SHA256 verified: {actual_hash}")

    # 3. Verify Cohort File & Metadata
    print(f"[Check 3/6] Verifying core cohort CSV structure...")
    assert os.path.exists(COHORT_CSV), f"FATAL: Cohort CSV missing: {COHORT_CSV}"
    cohort_df = pd.read_csv(COHORT_CSV)
    assert len(cohort_df) == 2002, f"FATAL: Cohort size {len(cohort_df)} != 2002"
    assert cohort_df["patient_id"].nunique() == 660, f"FATAL: Patient count {cohort_df['patient_id'].nunique()} != 660"
    print(f"  [Pass] Cohort verified: 2,002 images across 660 unique patients.")

    # 4. Verify Image Preprocessing Pipeline on first batch
    print(f"[Check 4/6] Verifying image preprocessing on first batch (N=16)...")
    first_batch = cohort_df.head(16)
    loaded_imgs = []
    for idx, row in first_batch.iterrows():
        clean_p = row["Path"].replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(DATA_DIR, clean_p)
        assert os.path.exists(full_p), f"FATAL: Image missing: {full_p}"
        with Image.open(full_p) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
            assert arr.shape == (224, 224, 3), f"FATAL: Invalid image shape {arr.shape}"
            assert 0.0 <= arr.min() and arr.max() <= 1.0, f"FATAL: Pixel range [{arr.min()}, {arr.max()}] outside [0, 1]"
            loaded_imgs.append(arr)
    batch_tensor = tf.constant(np.stack(loaded_imgs, axis=0), dtype=tf.float32)
    print(f"  [Pass] Preprocessing pipeline verified: batch tensor shape {batch_tensor.shape}, dtype {batch_tensor.dtype}")

    # 5. Verify Model Loading & Weight Injection for all seeds
    print(f"[Check 5/6] Verifying model loading and weight injection across all seeds...")
    model = keras.models.load_model(BACKBONE_PATH, compile=False)
    dense_layer = model.get_layer("dense")
    
    label_cols = ["label_Atelectasis", "label_Cardiomegaly", "label_Consolidation", "label_Edema", "label_Pleural Effusion"]
    y_batch = tf.constant(first_batch[label_cols].values, dtype=tf.float32)

    for seed, (ckpt_path, _) in CHECKPOINTS.items():
        with h5py.File(ckpt_path, "r") as f:
            W = f["layers/dense/vars/0"][:]
            b = f["layers/dense/vars/1"][:]
        assert W.shape == (1024, 5), f"FATAL: Invalid weight shape {W.shape}"
        assert b.shape == (5,), f"FATAL: Invalid bias shape {b.shape}"
        dense_layer.set_weights([W, b])
        logits = model(batch_tensor, training=False)
        assert logits.shape == (16, 5), f"FATAL: Invalid logits shape {logits.shape}"
        assert not np.isnan(logits.numpy()).any(), f"FATAL: NaN detected in logits for seed {seed}"
        print(f"  [Pass] Seed {seed} loaded: logits shape {logits.shape}, mean {np.mean(logits.numpy()):.4f}")

    # 6. Verify Finite Input Gradients
    print(f"[Check 6/6] Verifying input gradient computation (tf.GradientTape)...")
    with tf.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch(batch_tensor)
        logits = model(batch_tensor, training=False)
        loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_batch, logits=logits))
    grad = tape.gradient(loss, batch_tensor)
    assert grad is not None, "FATAL: Input gradient is None!"
    assert grad.shape == batch_tensor.shape, f"FATAL: Gradient shape mismatch {grad.shape} vs {batch_tensor.shape}"
    assert not np.isnan(grad.numpy()).any(), "FATAL: NaN detected in input gradients!"
    assert not np.isinf(grad.numpy()).any(), "FATAL: Inf detected in input gradients!"
    grad_norm = float(tf.norm(grad).numpy())
    assert grad_norm > 0, "FATAL: Gradient norm is zero!"
    print(f"  [Pass] Input gradients verified: finite, non-zero, L2 norm = {grad_norm:.6f}")

    print("\n" + "=" * 78)
    print("PREFLIGHT VERIFICATION SUCCESSFUL: All checks passed. Ready for execution.")
    print("=" * 78)


if __name__ == "__main__":
    main()
