#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B3 Adversarial Computational Benchmark (M1 CPU)
================================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Measure empirical computational throughput (images/sec) and latency (ms/image)
on the local Apple M1 CPU (no GPU / Metal acceleration) across:
  1. Standard Clean Forward Inference
  2. Single FGSM Step (1 input gradient step + adversarial evaluation)
  3. PGD-10 Step (10 projected gradient steps + adversarial evaluation)

Strict Controls:
----------------
  - Non-training: NO optimizer, NO weight updates, NO checkpoint modifications.
  - Exactly 20 benchmark batches (batch size 16 = 320 validation images)
    following the standing 20-batch empirical timing rule.
  - Real CheXpert validation images loaded and preprocessed from disk.
  - Frozen DenseNet-121 backbone + audited B2-B Seed 42 classification head.
"""

import os
import sys
import time
import json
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
MODEL_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
WEIGHTS_PATH = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
SPLIT_CSV = "data/splits/b2_train_val_split.csv"
DATA_DIR = "/Users/aady/Downloads/archive"
OUTPUT_JSON = "results/b3_benchmark_cpu.json"

BATCH_SIZE = 16
N_BENCHMARK_BATCHES = 20
IMG_SIZE = (224, 224)

# Attack parameters (matching SPEC.md)
EPS_VAL = 4.0 / 255.0   # ~0.015686
ALPHA_VAL = 1.0 / 255.0 # ~0.003922
PGD_STEPS = 10

LABEL_COLS = [
    "label_Atelectasis",
    "label_Cardiomegaly",
    "label_Consolidation",
    "label_Edema",
    "label_Pleural Effusion"
]


def get_peak_memory_mb() -> float:
    """Returns peak resident set size (RSS) in MB for macOS."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    # On macOS, ru_maxrss is in bytes
    return ru.ru_maxrss / (1024.0 * 1024.0)


def load_validation_batches(split_csv: str, data_dir: str, n_batches: int, batch_size: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Loads and preprocesses real validation images from disk."""
    total_needed = (n_batches + 1) * batch_size  # +1 for warmup
    df = pd.read_csv(split_csv)
    val_df = df[df["split"] == "val"].copy()
    
    images = []
    labels = []
    paths = []
    
    for idx, row in val_df.iterrows():
        p = row["Path"].replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_dir, p)
        if not os.path.exists(full_p):
            continue
        try:
            with Image.open(full_p) as img:
                img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
                arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
            images.append(arr)
            labels.append(row[LABEL_COLS].values.astype(np.float32))
            paths.append(full_p)
        except Exception as e:
            continue
        
        if len(images) >= total_needed:
            break
            
    if len(images) < total_needed:
        raise RuntimeError(f"Could not load required {total_needed} images; loaded {len(images)}.")
        
    return np.stack(images, axis=0), np.stack(labels, axis=0), paths


def main():
    print("=" * 78)
    print("FARMUR-CXR: Stage B3 Adversarial Computational Benchmark (M1 CPU)")
    print("=" * 78)
    
    # 1. Environment Inspection
    py_ver = sys.version.split()[0]
    tf_ver = tf.__version__
    devices = [d.name for d in tf.config.list_physical_devices()]
    gpu_available = len(tf.config.list_physical_devices("GPU")) > 0
    try:
        import tensorflow_metal
        metal_installed = True
    except ImportError:
        metal_installed = False

    print(f"Python: {py_ver}")
    print(f"TensorFlow: {tf_ver}")
    print(f"Physical Devices: {devices}")
    print(f"GPU Available: {gpu_available}")
    print(f"tensorflow-metal Installed: {metal_installed}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Benchmark Batches: {N_BENCHMARK_BATCHES} (N = {BATCH_SIZE * N_BENCHMARK_BATCHES} images)")
    print(f"Attack Settings: eps = {EPS_VAL:.6f} (4/255), alpha = {ALPHA_VAL:.6f} (1/255), steps = {PGD_STEPS}")
    print("-" * 78)

    # 2. Model Loading & Weight Injection
    t0_load = time.perf_counter()
    print(f"Loading DenseNet-121 backbone from: {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH, compile=False)
    
    print(f"Injecting B2-B Seed 42 weights from: {WEIGHTS_PATH}")
    with h5py.File(WEIGHTS_PATH, "r") as f:
        W = f["layers/dense/vars/0"][:]
        b = f["layers/dense/vars/1"][:]
    dense_layer = model.get_layer("dense")
    dense_layer.set_weights([W, b])
    t_load = time.perf_counter() - t0_load
    print(f"Model loaded and weights restored in {t_load:.2f} s")
    
    # 3. Data Loading
    t0_data = time.perf_counter()
    print(f"Loading { (N_BENCHMARK_BATCHES + 1) * BATCH_SIZE } real validation images from disk...")
    all_images, all_labels, all_paths = load_validation_batches(
        SPLIT_CSV, DATA_DIR, N_BENCHMARK_BATCHES, BATCH_SIZE
    )
    t_data = time.perf_counter() - t0_data
    print(f"Loaded {len(all_images)} images in {t_data:.2f} s ({len(all_images)/t_data:.1f} img/s)")
    
    # Slice warmup batch and benchmark batches
    warmup_x = tf.constant(all_images[:BATCH_SIZE], dtype=tf.float32)
    warmup_y = tf.constant(all_labels[:BATCH_SIZE], dtype=tf.float32)
    
    bench_x = all_images[BATCH_SIZE:]
    bench_y = all_labels[BATCH_SIZE:]
    
    # 4. Define Compiled Attack Operators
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
        return logits_clean, logits_adv, x_adv

    @tf.function
    def pgd_inner_step(x_adv, x_orig, y, eps, alpha):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            logits = model(x_adv, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - eps, x_orig + eps)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    # 5. Warmup
    print("\nExecuting graph compilation warmup passes...")
    _ = forward_fn(warmup_x)
    _ = fgsm_eval_fn(warmup_x, warmup_y, tf.constant(EPS_VAL, dtype=tf.float32))
    w_x_adv = tf.identity(warmup_x)
    _ = pgd_inner_step(w_x_adv, warmup_x, warmup_y, tf.constant(EPS_VAL, dtype=tf.float32), tf.constant(ALPHA_VAL, dtype=tf.float32))
    print("Graph warmup completed successfully.")

    # 6. Benchmark 1: Clean Forward Inference
    print("\n" + "=" * 50)
    print("Mode 1: Clean Forward Inference (20 batches)")
    print("=" * 50)
    fwd_batch_times = []
    for b in range(N_BENCHMARK_BATCHES):
        xb = tf.constant(bench_x[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        t0 = time.perf_counter()
        _ = forward_fn(xb)
        dt = time.perf_counter() - t0
        fwd_batch_times.append(dt)
        print(f"  Batch {b+1:02d}/20: {dt:.4f} s | {BATCH_SIZE/dt:6.2f} img/s | {dt*1000/BATCH_SIZE:6.2f} ms/img")

    # 7. Benchmark 2: FGSM Step
    print("\n" + "=" * 50)
    print("Mode 2: Single FGSM Step (20 batches)")
    print("=" * 50)
    fgsm_batch_times = []
    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    for b in range(N_BENCHMARK_BATCHES):
        xb = tf.constant(bench_x[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        yb = tf.constant(bench_y[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        t0 = time.perf_counter()
        _ = fgsm_eval_fn(xb, yb, eps_tf)
        dt = time.perf_counter() - t0
        fgsm_batch_times.append(dt)
        print(f"  Batch {b+1:02d}/20: {dt:.4f} s | {BATCH_SIZE/dt:6.2f} img/s | {dt*1000/BATCH_SIZE:6.2f} ms/img")

    # 8. Benchmark 3: PGD-10 Step
    print("\n" + "=" * 50)
    print("Mode 3: PGD-10 Attack Step (20 batches)")
    print("=" * 50)
    pgd_batch_times = []
    alpha_tf = tf.constant(ALPHA_VAL, dtype=tf.float32)
    for b in range(N_BENCHMARK_BATCHES):
        xb = tf.constant(bench_x[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        yb = tf.constant(bench_y[b*BATCH_SIZE:(b+1)*BATCH_SIZE], dtype=tf.float32)
        t0 = time.perf_counter()
        # Clean logits
        _ = forward_fn(xb)
        # 10 iterative gradient steps
        x_adv = tf.identity(xb)
        for _ in range(PGD_STEPS):
            x_adv = pgd_inner_step(x_adv, xb, yb, eps_tf, alpha_tf)
        # Final evaluation pass
        _ = forward_fn(x_adv)
        dt = time.perf_counter() - t0
        pgd_batch_times.append(dt)
        print(f"  Batch {b+1:02d}/20: {dt:.4f} s | {BATCH_SIZE/dt:6.2f} img/s | {dt*1000/BATCH_SIZE:6.2f} ms/img")

    # 9. Compute Statistics
    def compute_stats(times: List[float], batch_size: int) -> Dict[str, Any]:
        arr = np.array(times)
        throughput = batch_size / arr
        latency = arr * 1000.0 / batch_size
        return {
            "total_time_s": float(np.sum(arr)),
            "mean_batch_s": float(np.mean(arr)),
            "std_batch_s": float(np.std(arr)),
            "median_batch_s": float(np.median(arr)),
            "min_batch_s": float(np.min(arr)),
            "max_batch_s": float(np.max(arr)),
            "mean_throughput_img_s": float(np.mean(throughput)),
            "effective_throughput_img_s": float(len(arr) * batch_size / np.sum(arr)),
            "mean_latency_ms_per_img": float(np.mean(latency)),
            "median_latency_ms_per_img": float(np.median(latency)),
            "min_latency_ms_per_img": float(np.min(latency)),
            "max_latency_ms_per_img": float(np.max(latency)),
            "raw_batch_times_s": [float(x) for x in arr]
        }

    fwd_stats = compute_stats(fwd_batch_times, BATCH_SIZE)
    fgsm_stats = compute_stats(fgsm_batch_times, BATCH_SIZE)
    pgd_stats = compute_stats(pgd_batch_times, BATCH_SIZE)

    peak_rss_mb = get_peak_memory_mb()

    results = {
        "benchmark_metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "environment": {
                "python_version": py_ver,
                "tensorflow_version": tf_ver,
                "physical_devices": devices,
                "gpu_available": gpu_available,
                "metal_installed": metal_installed,
                "platform": "Darwin (Apple Silicon M1, 8 GB Unified Memory)",
                "device_used": "/physical_device:CPU:0"
            },
            "parameters": {
                "batch_size": BATCH_SIZE,
                "n_benchmark_batches": N_BENCHMARK_BATCHES,
                "total_benchmark_images": BATCH_SIZE * N_BENCHMARK_BATCHES,
                "img_size": list(IMG_SIZE),
                "eps": EPS_VAL,
                "alpha": ALPHA_VAL,
                "pgd_steps": PGD_STEPS,
                "backbone": "DenseNet-121",
                "checkpoint": WEIGHTS_PATH
            },
            "peak_memory_mb": round(peak_rss_mb, 2)
        },
        "results": {
            "clean_forward": fwd_stats,
            "fgsm": fgsm_stats,
            "pgd10": pgd_stats
        }
    }

    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 78)
    print("BENCHMARK SUMMARY & EMPIRICAL THROUGHPUT (M1 CPU)")
    print("=" * 78)
    print(f"Clean Forward: {fwd_stats['effective_throughput_img_s']:6.2f} img/s | Latency: {fwd_stats['mean_latency_ms_per_img']:6.2f} ms/img | Batch: {fwd_stats['mean_batch_s']:.3f} s")
    print(f"FGSM Step:     {fgsm_stats['effective_throughput_img_s']:6.2f} img/s | Latency: {fgsm_stats['mean_latency_ms_per_img']:6.2f} ms/img | Batch: {fgsm_stats['mean_batch_s']:.3f} s")
    print(f"PGD-10 Step:   {pgd_stats['effective_throughput_img_s']:6.2f} img/s | Latency: {pgd_stats['mean_latency_ms_per_img']:6.2f} ms/img | Batch: {pgd_stats['mean_batch_s']:.3f} s")
    print(f"Peak RSS Memory: {peak_rss_mb:.2f} MB")
    print(f"Telemetry saved to: {OUTPUT_JSON}")
    print("=" * 78)


if __name__ == "__main__":
    main()
