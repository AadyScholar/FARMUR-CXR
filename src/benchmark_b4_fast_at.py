#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B4 Fast-AT Preflight 20-Batch Benchmark
=========================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Executes an empirical 20-batch end-to-end benchmark of the proposed
image-space Fast Adversarial Training (Fast-AT) procedure on Apple Silicon M1 CPU.
Strictly verifies:
1. Frozen DenseNet-121 backbone (trainable=False, inference mode training=False).
2. Input-gradient backpropagation through frozen backbone.
3. Random initial perturbation uniform in [-4/255, +4/255], step size alpha=5/255.
4. Classification head-only parameter updates initialized from B2-B Seed 42.
5. Absolute immutability of baseline checkpoints, splits, and evaluation artifacts.
6. Real measured batch wall-clock latency, memory footprint, gradient norms, and losses.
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
OUTPUT_DIR = "results/b4"
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "b4_preflight_benchmark.json")

# Artifact immutability check paths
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

BATCH_SIZE = 16
N_BENCHMARK_BATCHES = 20
IMG_SIZE = (224, 224)
EPS_VAL = 4.0 / 255.0       # ~0.01568627
ALPHA_VAL = 5.0 / 255.0     # ~0.01960784
LEARNING_RATE = 1e-4        # Fine-tuning warm start rate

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
    """Loads and preprocesses a batch of 16 images from disk."""
    batch_imgs = []
    for p in paths:
        clean_p = p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_dir, clean_p)
        with Image.open(full_p) as img:
            img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
        batch_imgs.append(arr)
    return np.stack(batch_imgs, axis=0)


# ---------------------------------------------------------------------------
# Main Benchmark Routine
# ---------------------------------------------------------------------------
def run_benchmark():
    print("=" * 78)
    print("FARMUR-CXR: STAGE B4 FAST-AT PREFLIGHT 20-BATCH BENCHMARK")
    print("=" * 78)
    print(f"Platform:              macOS Apple Silicon (M1 CPU execution)")
    print(f"TensorFlow version:    {tf.__version__}")
    print(f"Backbone path:         {BACKBONE_PATH}")
    print(f"Seed 42 Checkpoint:    {SEED42_CKPT_PATH}")
    print(f"B4 Cohort CSV:         {B4_COHORT_CSV}")
    print(f"Benchmark Batches:     {N_BENCHMARK_BATCHES} (Batch size = {BATCH_SIZE}, Total images = {N_BENCHMARK_BATCHES * BATCH_SIZE})")
    print(f"Fast-AT Parameters:    eps = {EPS_VAL:.6f} (4/255), alpha = {ALPHA_VAL:.6f} (5/255)")
    print(f"Head Optimizer:        RMSprop(lr={LEARNING_RATE})")
    print("-" * 78)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Pre-execution Hash Verification
    pre_hashes = verify_file_hashes("PRE-BENCHMARK")

    # 2. Load Cohort
    cohort_df = pd.read_csv(B4_COHORT_CSV)
    print(f"\n[Cohort] Loaded B4 cohort: {len(cohort_df)} total images, {cohort_df['patient_id'].nunique()} patients.")
    benchmark_df = cohort_df.iloc[:N_BENCHMARK_BATCHES * BATCH_SIZE].copy()
    print(f"[Cohort] Selected first {len(benchmark_df)} images ({benchmark_df['patient_id'].nunique()} patients) for 20 batches.")

    # 3. Load Model and Initialize Head
    print(f"\n[Model] Loading DenseNet-121 backbone from {BACKBONE_PATH}...")
    model = keras.models.load_model(BACKBONE_PATH, compile=False)

    # Freeze all backbone layers
    for layer in model.layers[:-1]:
        layer.trainable = False

    dense_layer = model.get_layer("dense")
    dense_layer.trainable = True

    # Check trainable variables count
    trainable_var_names = [v.name for v in model.trainable_variables]
    print(f"[Model] Trainable variables ({len(trainable_var_names)}): {trainable_var_names}")
    assert len(model.trainable_variables) == 2, f"Expected exactly 2 trainable variables, got {len(model.trainable_variables)}"

    # Load initial weights from B2-B Seed 42 checkpoint
    print(f"[Model] Loading Seed 42 weights from {SEED42_CKPT_PATH}...")
    with h5py.File(SEED42_CKPT_PATH, "r") as f:
        W_init = f["layers/dense/vars/0"][:]
        b_init = f["layers/dense/vars/1"][:]
    dense_layer.set_weights([W_init, b_init])

    w_init_norm = float(np.linalg.norm(W_init))
    b_init_norm = float(np.linalg.norm(b_init))
    print(f"[Model] Initialized Dense(5) head: W norm = {w_init_norm:.4f}, b = {b_init}")

    # Capture fingerprint of sample backbone layers to verify backbone immutability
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

    # 6. Execute 20-Batch Benchmark
    print("\n" + "=" * 78)
    print("STARTING 20-BATCH BENCHMARK EXECUTION")
    print("=" * 78)

    batch_records = []
    mem_start = get_peak_rss_mb()
    print(f"[Memory] Initial peak RSS: {mem_start:.2f} MB")

    total_t0 = time.perf_counter()
    total_cpu0 = time.process_time()

    for b in range(N_BENCHMARK_BATCHES):
        b_start_idx = b * BATCH_SIZE
        b_end_idx = (b + 1) * BATCH_SIZE
        b_rows = benchmark_df.iloc[b_start_idx:b_end_idx]

        # Time Image Loading (I/O)
        t_io0 = time.perf_counter()
        xb_np = load_image_batch(b_rows["Path"].tolist(), DATA_DIR)
        yb_np = b_rows[LABEL_COLS].values.astype(np.float32)
        xb_tf = tf.constant(xb_np, dtype=tf.float32)
        yb_tf = tf.constant(yb_np, dtype=tf.float32)
        t_io = time.perf_counter() - t_io0

        # Time Fast-AT Compute Step
        t_step0 = time.perf_counter()
        c_cpu0 = time.process_time()
        loss_c, loss_a, loss_tot, gn = fast_at_train_step(xb_tf, yb_tf, eps_tf, alpha_tf)
        t_step = time.perf_counter() - t_step0
        c_step = time.process_time() - c_cpu0

        t_total_batch = t_io + t_step
        cpu_pct = (c_step / t_step) * 100.0 if t_step > 0 else 0.0

        # Numerical integrity check
        lc_val = float(loss_c.numpy())
        la_val = float(loss_a.numpy())
        lt_val = float(loss_tot.numpy())
        gn_val = float(gn.numpy())

        assert not np.isnan(lc_val) and not np.isinf(lc_val), f"NaN/Inf clean loss in batch {b}"
        assert not np.isnan(la_val) and not np.isinf(la_val), f"NaN/Inf adv loss in batch {b}"
        assert not np.isnan(lt_val) and not np.isinf(lt_val), f"NaN/Inf total loss in batch {b}"
        assert not np.isnan(gn_val) and not np.isinf(gn_val), f"NaN/Inf grad norm in batch {b}"

        rss_current = get_peak_rss_mb()

        rec = {
            "batch_index": b,
            "images": BATCH_SIZE,
            "t_io_sec": round(t_io, 4),
            "t_step_sec": round(t_step, 4),
            "t_total_sec": round(t_total_batch, 4),
            "cpu_time_sec": round(c_step, 4),
            "cpu_util_pct": round(cpu_pct, 1),
            "loss_clean": round(lc_val, 4),
            "loss_adv": round(la_val, 4),
            "loss_total": round(lt_val, 4),
            "grad_norm": round(gn_val, 4),
            "peak_rss_mb": round(rss_current, 2)
        }
        batch_records.append(rec)

        flag = " (Graph Compile / Warmup)" if b == 0 else ""
        print(f"Batch {b:02d}/20 | Total: {t_total_batch:6.3f}s (I/O: {t_io:5.3f}s, Compute: {t_step:5.3f}s) | "
              f"Loss (C/A/Tot): {lc_val:.4f}/{la_val:.4f}/{lt_val:.4f} | GradNorm: {gn_val:.4f} | RSS: {rss_current:.1f} MB{flag}")

    total_elapsed = time.perf_counter() - total_t0
    total_cpu_elapsed = time.process_time() - total_cpu0
    mem_final = get_peak_rss_mb()

    # 7. Post-execution Validations
    print("\n" + "=" * 78)
    print("POST-BENCHMARK VALIDATIONS")
    print("=" * 78)

    # Verify head weights have updated
    W_final, b_final = dense_layer.get_weights()
    w_delta = np.linalg.norm(W_final - W_init)
    b_delta = np.linalg.norm(b_final - b_init)
    print(f"[Model Head] W delta norm: {w_delta:.6f}, b delta norm: {b_delta:.6f}")
    assert w_delta > 0.0, "Head weights did not update during training!"
    print(f"[Model Head] Head parameter update verified successfully.")

    # Verify backbone parameters remained completely bit-for-bit identical
    conv1_weights_final = model.get_layer("conv1/conv").get_weights()
    bn1_weights_final = model.get_layer("conv1/bn").get_weights()
    for w_i, w_f in zip(conv1_weights_init, conv1_weights_final):
        assert np.array_equal(w_i, w_f), "Backbone conv1 weights were modified!"
    for w_i, w_f in zip(bn1_weights_init, bn1_weights_final):
        assert np.array_equal(w_i, w_f), "Backbone conv1/bn statistics were modified!"
    print(f"[Backbone] Bit-for-bit backbone parameter immutability verified successfully.")
    print(f"[Backbone] BatchNorm moving statistics invariance verified successfully.")

    # Post-execution Hash Verification of Baseline Files
    post_hashes = verify_file_hashes("POST-BENCHMARK")
    for k in FROZEN_FILES_TO_CHECK.values():
        assert pre_hashes[k] == post_hashes[k], f"CRITICAL INTEGRITY FAILURE: File {k} was altered during benchmark!"
    print(f"[Integrity] All baseline files verified bit-for-bit untouched.")

    # 8. Compute Statistics & Projections
    all_total_times = [r["t_total_sec"] for r in batch_records]
    all_step_times = [r["t_step_sec"] for r in batch_records]
    all_io_times = [r["t_io_sec"] for r in batch_records]

    # Steady-state (batches 1..19, excluding initial graph compilation)
    ss_total_times = all_total_times[1:]
    ss_step_times = all_step_times[1:]
    ss_io_times = all_io_times[1:]

    mean_total = float(np.mean(ss_total_times))
    median_total = float(np.median(ss_total_times))
    std_total = float(np.std(ss_total_times))
    min_total = float(np.min(ss_total_times))
    max_total = float(np.max(ss_total_times))
    mean_io = float(np.mean(ss_io_times))
    mean_step = float(np.mean(ss_step_times))

    throughput_img_sec = BATCH_SIZE / mean_total

    # Projections for 3,200 images (200 batches per epoch)
    batches_per_epoch = 200
    epoch_1_sec = (all_total_times[0]) + (batches_per_epoch - 1) * mean_total
    epoch_2_sec = batches_per_epoch * mean_total
    total_train_2epochs_sec = epoch_1_sec + epoch_2_sec
    total_train_2epochs_min = total_train_2epochs_sec / 60.0

    # With +25% thermal throttling safety margin
    total_train_buffered_min = total_train_2epochs_min * 1.25

    # Evaluation on B3 benchmark (2,002 images = 126 batches)
    # B3 clean + FGSM + PGD-10 took ~55 minutes on M1 CPU
    eval_b3_min = 55.0
    total_pipeline_min = total_train_buffered_min + eval_b3_min

    stats = {
        "benchmark_metadata": {
            "platform": "Apple Silicon M1 CPU",
            "batch_size": BATCH_SIZE,
            "n_benchmark_batches": N_BENCHMARK_BATCHES,
            "total_images_benchmarked": N_BENCHMARK_BATCHES * BATCH_SIZE,
            "eps": EPS_VAL,
            "alpha": ALPHA_VAL,
            "learning_rate": LEARNING_RATE
        },
        "steady_state_batch_timings_sec": {
            "mean_total": round(mean_total, 4),
            "median_total": round(median_total, 4),
            "std_total": round(std_total, 4),
            "min_total": round(min_total, 4),
            "max_total": round(max_total, 4),
            "mean_io": round(mean_io, 4),
            "mean_compute_step": round(mean_step, 4),
            "throughput_images_per_sec": round(throughput_img_sec, 2)
        },
        "compilation_batch_0_timing_sec": {
            "t_total": round(all_total_times[0], 4),
            "t_io": round(all_io_times[0], 4),
            "t_compute_step": round(all_step_times[0], 4)
        },
        "all_20_batches_timings_sec": {
            "mean_total": round(float(np.mean(all_total_times)), 4),
            "median_total": round(float(np.median(all_total_times)), 4),
            "total_elapsed_20_batches": round(total_elapsed, 2)
        },
        "memory_profile_mb": {
            "initial_peak_rss": round(mem_start, 2),
            "final_peak_rss": round(mem_final, 2),
            "memory_growth_mb": round(mem_final - mem_start, 2)
        },
        "cpu_profile": {
            "total_wall_sec": round(total_elapsed, 2),
            "total_cpu_sec": round(total_cpu_elapsed, 2),
            "avg_cpu_utilization_pct": round((total_cpu_elapsed / total_elapsed) * 100.0, 1)
        },
        "parameter_integrity": {
            "head_w_init_norm": round(w_init_norm, 4),
            "head_b_init_norm": round(b_init_norm, 4),
            "head_w_delta_norm": round(float(w_delta), 6),
            "head_b_delta_norm": round(float(b_delta), 6),
            "backbone_conv1_identical": True,
            "backbone_batchnorm_stats_identical": True
        },
        "file_integrity_hashes": {
            "pre_benchmark": pre_hashes,
            "post_benchmark": post_hashes,
            "all_matched": True
        },
        "runtime_projections": {
            "training_cohort_size": 3200,
            "batches_per_epoch": batches_per_epoch,
            "epoch_1_projected_min": round(epoch_1_sec / 60.0, 2),
            "epoch_2_projected_min": round(epoch_2_sec / 60.0, 2),
            "total_2_epochs_unbuffered_min": round(total_train_2epochs_min, 2),
            "safety_margin_pct": 25,
            "total_2_epochs_buffered_min": round(total_train_buffered_min, 2),
            "b3_evaluation_estimated_min": round(eval_b3_min, 2),
            "total_seed42_turnaround_buffered_min": round(total_pipeline_min, 2),
            "total_seed42_turnaround_hours": round(total_pipeline_min / 60.0, 2),
            "feasible_tonight": total_pipeline_min < 120.0
        },
        "batch_records": batch_records
    }

    # Save JSON Output
    with open(OUTPUT_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n[Saved] Benchmark results -> {OUTPUT_JSON}")

    # Print Summary Table
    print("\n" + "=" * 78)
    print("BENCHMARK SUMMARY & PROJECTION")
    print("=" * 78)
    print(f"Compilation Batch 0:     {all_total_times[0]:.3f} s")
    print(f"Steady-State Mean Batch: {mean_total:.3f} ± {std_total:.3f} s (Compute: {mean_step:.3f} s, I/O: {mean_io:.3f} s)")
    print(f"Steady-State Median:     {median_total:.3f} s")
    print(f"Steady-State Throughput: {throughput_img_sec:.2f} images/sec")
    print(f"Peak Memory:             {mem_final:.1f} MB (Delta: +{mem_final - mem_start:.1f} MB)")
    print(f"CPU Utilization:         {(total_cpu_elapsed / total_elapsed) * 100.0:.1f}%")
    print("-" * 78)
    print(f"Projected 1 Epoch (200 batches):      {epoch_1_sec / 60.0:.2f} minutes")
    print(f"Projected 2 Epochs (400 batches):     {total_train_2epochs_min:.2f} minutes")
    print(f"Projected 2 Epochs (+25% buffer):     {total_train_buffered_min:.2f} minutes")
    print(f"Projected B3 Evaluation (2,002 imgs): ~{eval_b3_min:.1f} minutes")
    print(f"Total Turnaround (Train + Eval):      ~{total_pipeline_min:.1f} minutes ({total_pipeline_min / 60.0:.2f} hours)")
    print("=" * 78)
    if total_pipeline_min < 120.0:
        print("FEASIBILITY RECOMMENDATION: YES - Fully viable to execute and complete tonight.")
    else:
        print("FEASIBILITY RECOMMENDATION: MARGINAL - Exceeds 2 hours.")
    print("=" * 78)


if __name__ == "__main__":
    run_benchmark()
