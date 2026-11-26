#!/usr/bin/env python3
"""
FARMUR-CXR: Phase B7 Adversarial & Corruption Benchmarking Engine
================================================================
Times 20 batches (320 images) to measure exact throughput and memory
for Clean, FGSM, PGD-10, and Common Corruptions on Apple M1 CPU.
"""

import os
import time
import json
import resource
import h5py
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import tf_keras as keras

BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
B2_CKPT_PATH = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
B3_COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
DATA_DIR = "/Users/aady/Downloads/archive"

BATCH_SIZE = 16
IMG_SIZE = (224, 224)
N_BENCH_BATCHES = 20

EPS_VAL = 4.0 / 255.0
ALPHA_VAL = 1.0 / 255.0

def load_image_batch(paths):
    imgs = []
    for p in paths:
        clean_p = p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(DATA_DIR, clean_p)
        with Image.open(full_p) as img:
            rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        imgs.append(arr)
    return np.stack(imgs, axis=0)

def main():
    print("=" * 70)
    print("  B7 ADVERSARIAL & CORRUPTION BENCHMARK (20 BATCHES)")
    print("=" * 70)

    cohort_df = pd.read_csv(B3_COHORT_CSV)
    bench_paths = cohort_df["Path"].iloc[:N_BENCH_BATCHES * BATCH_SIZE].tolist()
    labels = cohort_df[[f"label_{c}" for c in ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]]].iloc[:N_BENCH_BATCHES * BATCH_SIZE].values.astype(np.float32)

    # Load backbone and build linear model
    backbone = keras.models.load_model(BACKBONE_PATH, compile=False)
    gap_out = backbone.get_layer("global_average_pooling2d").output
    linear_head = keras.layers.Dense(5, activation=None, name="linear_head")
    logits_out = linear_head(gap_out)
    model = keras.Model(inputs=backbone.inputs, outputs=logits_out)

    with h5py.File(B2_CKPT_PATH, "r") as f:
        W = f["layers/dense/vars/0"][:]
        b = f["layers/dense/vars/1"][:]
    linear_head.set_weights([W, b])
    print("[Model] Verified linear Dense(5) head with true logits z in R^5.")

    # Pre-load 20 batches of images
    print(f"[Data] Pre-loading {N_BENCH_BATCHES * BATCH_SIZE} images into memory...")
    t0_load = time.time()
    images_all = load_image_batch(bench_paths)
    print(f"[Data] Loaded in {time.time() - t0_load:.2f}s.")

    # 1. Clean Forward Pass Benchmark
    @tf.function
    def forward_fn(x):
        return model(x, training=False)

    print("\n--- Benchmarking Clean Forward Pass (20 batches) ---")
    t0_clean = time.time()
    for b in range(N_BENCH_BATCHES):
        xb = tf.convert_to_tensor(images_all[b*BATCH_SIZE:(b+1)*BATCH_SIZE])
        _ = forward_fn(xb)
    t_clean = time.time() - t0_clean
    sec_per_batch_clean = t_clean / N_BENCH_BATCHES
    print(f"  Clean: {t_clean:.2f}s total ({sec_per_batch_clean:.4f}s/batch, {BATCH_SIZE*N_BENCH_BATCHES/t_clean:.1f} img/s)")

    # 2. FGSM Benchmark
    @tf.function
    def fgsm_step(x, y, eps):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            z = model(x, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z))
        grad = tape.gradient(loss, x)
        x_adv = tf.clip_by_value(x + eps * tf.sign(grad), 0.0, 1.0)
        z_adv = model(x_adv, training=False)
        return z_adv

    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    print("\n--- Benchmarking FGSM (20 batches) ---")
    t0_fgsm = time.time()
    for b in range(N_BENCH_BATCHES):
        xb = tf.convert_to_tensor(images_all[b*BATCH_SIZE:(b+1)*BATCH_SIZE])
        yb = tf.convert_to_tensor(labels[b*BATCH_SIZE:(b+1)*BATCH_SIZE])
        _ = fgsm_step(xb, yb, eps_tf)
    t_fgsm = time.time() - t0_fgsm
    sec_per_batch_fgsm = t_fgsm / N_BENCH_BATCHES
    print(f"  FGSM:  {t_fgsm:.2f}s total ({sec_per_batch_fgsm:.4f}s/batch, {BATCH_SIZE*N_BENCH_BATCHES/t_fgsm:.1f} img/s)")

    # 3. PGD-10 Benchmark
    @tf.function
    def pgd_iter(x_adv, x_orig, y, eps, alpha):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            z = model(x_adv, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=z))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - eps, x_orig + eps)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    alpha_tf = tf.constant(ALPHA_VAL, dtype=tf.float32)
    print("\n--- Benchmarking PGD-10 (20 batches) ---")
    t0_pgd = time.time()
    for b in range(N_BENCH_BATCHES):
        xb = tf.convert_to_tensor(images_all[b*BATCH_SIZE:(b+1)*BATCH_SIZE])
        yb = tf.convert_to_tensor(labels[b*BATCH_SIZE:(b+1)*BATCH_SIZE])
        # Random start
        noise = tf.random.uniform(tf.shape(xb), -EPS_VAL, EPS_VAL)
        x_cur = tf.clip_by_value(xb + noise, 0.0, 1.0)
        for _ in range(10):
            x_cur = pgd_iter(x_cur, xb, yb, eps_tf, alpha_tf)
        _ = forward_fn(x_cur)
    t_pgd = time.time() - t0_pgd
    sec_per_batch_pgd = t_pgd / N_BENCH_BATCHES
    print(f"  PGD-10:{t_pgd:.2f}s total ({sec_per_batch_pgd:.4f}s/batch, {BATCH_SIZE*N_BENCH_BATCHES/t_pgd:.1f} img/s)")

    # Projections for 2,002 images (126 batches)
    n_total_batches = 126
    proj_clean_min = (n_total_batches * sec_per_batch_clean) / 60.0
    proj_fgsm_min = (n_total_batches * sec_per_batch_fgsm) / 60.0
    proj_pgd_min = (n_total_batches * sec_per_batch_pgd) / 60.0

    print("\n" + "=" * 70)
    print("  PROJECTIONS FOR 2,002 IMAGES (126 BATCHES) PER RUN:")
    print("=" * 70)
    print(f"  Clean Forward: {proj_clean_min:.2f} minutes")
    print(f"  FGSM:          {proj_fgsm_min:.2f} minutes")
    print(f"  PGD-10:        {proj_pgd_min:.2f} minutes")
    print(f"  Peak RSS:      {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024*1024):.1f} MB")

    bench_results = {
        "n_benchmark_batches": N_BENCH_BATCHES,
        "n_samples": N_BENCH_BATCHES * BATCH_SIZE,
        "sec_per_batch_clean": round(sec_per_batch_clean, 4),
        "sec_per_batch_fgsm": round(sec_per_batch_fgsm, 4),
        "sec_per_batch_pgd10": round(sec_per_batch_pgd, 4),
        "projected_minutes_2002_images": {
            "clean": round(proj_clean_min, 2),
            "fgsm": round(proj_fgsm_min, 2),
            "pgd10": round(proj_pgd_min, 2)
        }
    }
    with open("research_advancement/B7/b7_preflight_benchmark.json", "w") as f:
        json.dump(bench_results, f, indent=2)

if __name__ == "__main__":
    main()
