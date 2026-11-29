#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2B Preflight Verification Suite
=================================================
Validates the corrected B4 linear head architecture, gradient propagation,
finite-difference compliance, perturbation constraints, and backbone freezing.
"""

import os
import sys
import time
import json
import hashlib
import numpy as np
import pandas as pd
import h5py
from PIL import Image

import tensorflow as tf
import tf_keras as keras

BACKBONE_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
SEED42_CKPT_PATH = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
DATA_DIR = "/Users/aady/Downloads/archive"
B4_COHORT_CSV = "data/splits/b4_train_cohort_3200.csv"

EPS_VAL = 4.0 / 255.0       # 0.01568627
ALPHA_VAL = 5.0 / 255.0     # 0.01960784
IMG_SIZE = (224, 224)

def compute_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def build_corrected_model():
    """
    Constructs:
    Chest X-ray -> Frozen DenseNet-121 -> Global Average Pooling -> Dense(5, activation=None) -> True logits
    """
    base_model = keras.models.load_model(BACKBONE_PATH, compile=False)
    for layer in base_model.layers:
        layer.trainable = False

    gap_layer = base_model.get_layer("global_average_pooling2d")
    gap_output = gap_layer.output

    # New linear classification head with no activation
    linear_head = keras.layers.Dense(5, activation=None, name="linear_head")
    logits_output = linear_head(gap_output)

    corrected_model = keras.models.Model(inputs=base_model.input, outputs=logits_output, name="densenet121_linear_head")

    # Load B2-B Seed 42 weights into both the base model and the new linear head
    with h5py.File(SEED42_CKPT_PATH, "r") as f:
        W_init = f["layers/dense/vars/0"][:]
        b_init = f["layers/dense/vars/1"][:]
    base_model.get_layer("dense").set_weights([W_init, b_init])
    linear_head.set_weights([W_init, b_init])

    return base_model, corrected_model, linear_head, W_init, b_init

def run_preflight_checks():
    print("=" * 78)
    print("FARMUR-CXR: STAGE 2B PREFLIGHT VERIFICATION CHECKS")
    print("=" * 78)

    test_results = []

    def record_test(test_id, name, status, details, tolerance=None, max_error=None):
        test_results.append({
            "test_id": test_id,
            "test_name": name,
            "status": status,
            "details": details,
            "tolerance": tolerance,
            "max_error": max_error
        })
        print(f"[{status}] {test_id}: {name}")
        print(f"       Details: {details}")

    # Check 0: Checkpoint file integrity
    sha = compute_sha256(SEED42_CKPT_PATH)
    expected_sha = "d4ff77a06bc20604c198687508171faac4e4d65d14559ae8da8eab8da1c84628"
    if sha == expected_sha:
        record_test("TEST-00-CKPT-INTEGRITY", "B2-B Seed 42 Checkpoint SHA-256", "PASS", f"SHA-256 verified: {sha[:16]}...")
    else:
        record_test("TEST-00-CKPT-INTEGRITY", "B2-B Seed 42 Checkpoint SHA-256", "FAIL", f"Mismatch: expected {expected_sha}, got {sha}")

    # Build model
    base_model, corrected_model, linear_head, W_init, b_init = build_corrected_model()

    # Check 1: Input and output tensor shapes
    in_shape = corrected_model.input_shape
    out_shape = corrected_model.output_shape
    if in_shape == (None, 224, 224, 3) and out_shape == (None, 5):
        record_test("TEST-01-TENSOR-SHAPES", "Model Input/Output Tensor Shapes", "PASS",
                    f"Input: {in_shape}, Output: {out_shape}")
    else:
        record_test("TEST-01-TENSOR-SHAPES", "Model Input/Output Tensor Shapes", "FAIL",
                    f"Unexpected shapes: in={in_shape}, out={out_shape}")

    # Check 2: Head activation check (strictly None or linear)
    act = linear_head.activation
    act_name = getattr(act, "__name__", str(act))
    if act is None or act_name == "linear":
        record_test("TEST-02-NO-SIGMOID-HEAD", "Classification Head Activation is None", "PASS",
                    f"Head activation is '{act_name}' (True unbounded logits)")
    else:
        record_test("TEST-02-NO-SIGMOID-HEAD", "Classification Head Activation is None", "FAIL",
                    f"Head has unexpected activation: {act_name}")

    # Check 2b: Equivalence check: tf.sigmoid(corrected_model(x)) == base_model(x)
    dummy_x = tf.random.uniform((4, 224, 224, 3), 0.0, 1.0)
    base_probs = base_model(dummy_x, training=False).numpy()
    corrected_logits = corrected_model(dummy_x, training=False).numpy()
    corrected_probs = tf.sigmoid(corrected_logits).numpy()
    max_equiv_err = float(np.max(np.abs(base_probs - corrected_probs)))
    if max_equiv_err < 1e-5:
        record_test("TEST-02B-LOGIT-EQUIV", "Equivalence with Original B2-B Probabilities", "PASS",
                    f"Max absolute discrepancy = {max_equiv_err:.2e} < 1e-5", tolerance=1e-5, max_error=max_equiv_err)
    else:
        record_test("TEST-02B-LOGIT-EQUIV", "Equivalence with Original B2-B Probabilities", "FAIL",
                    f"Max discrepancy = {max_equiv_err:.2e} exceeds tolerance", tolerance=1e-5, max_error=max_equiv_err)

    # Check 3: Implemented BCE vs Reference Analytical Calculation
    test_logits = tf.constant([[-2.5, 0.0, 1.5, 3.0, -0.5]], dtype=tf.float32)
    test_labels = tf.constant([[0.0, 1.0, 1.0, 0.0, 1.0]], dtype=tf.float32)
    tf_bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=test_labels, logits=test_logits).numpy()

    # Analytical: max(z, 0) - z*y + log(1 + exp(-|z|))
    z = test_logits.numpy()
    y = test_labels.numpy()
    ref_bce = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    bce_err = float(np.max(np.abs(tf_bce - ref_bce)))
    if bce_err < 1e-6:
        record_test("TEST-03-BCE-NUMERICAL", "BCE Implementation vs Analytical Reference", "PASS",
                    f"Max discrepancy = {bce_err:.2e} < 1e-6", tolerance=1e-6, max_error=bce_err)
    else:
        record_test("TEST-03-BCE-NUMERICAL", "BCE Implementation vs Analytical Reference", "FAIL",
                    f"Discrepancy = {bce_err:.2e}", tolerance=1e-6, max_error=bce_err)

    # Check 4: Analytical Gradients vs Finite Difference on Classification Head
    # Test in float64 for exact machine precision verification without float32 truncation noise
    h = 1e-5
    features_64 = tf.random.normal((2, 1024), dtype=tf.float64)
    labels_64 = tf.constant([[1.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 1.0]], dtype=tf.float64)

    W_64 = tf.Variable(W_init.astype(np.float64))
    b_64 = tf.Variable(b_init.astype(np.float64))

    with tf.GradientTape() as tape:
        logits_64 = tf.matmul(features_64, W_64) + b_64
        loss_64 = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=labels_64, logits=logits_64))
    grad_W_analytical, grad_b_analytical = tape.gradient(loss_64, [W_64, b_64])

    # Numerical gradient check on 10 random weight entries
    np.random.seed(42)
    sample_indices = [tuple(idx) for idx in np.random.randint(0, [1024, 5], size=(10, 2))]
    max_fd_rel_err = 0.0

    for i, j in sample_indices:
        W_plus = W_64.numpy().copy()
        W_plus[i, j] += h
        loss_plus = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
            labels=labels_64, logits=tf.matmul(features_64, tf.constant(W_plus)) + b_64)).numpy()

        W_minus = W_64.numpy().copy()
        W_minus[i, j] -= h
        loss_minus = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
            labels=labels_64, logits=tf.matmul(features_64, tf.constant(W_minus)) + b_64)).numpy()

        grad_num = (loss_plus - loss_minus) / (2 * h)
        grad_ana = grad_W_analytical.numpy()[i, j]
        rel_err = abs(grad_ana - grad_num) / (abs(grad_ana) + abs(grad_num) + 1e-8)
        if rel_err > max_fd_rel_err:
            max_fd_rel_err = rel_err

    if max_fd_rel_err < 1e-3:
        record_test("TEST-04-FINITE-DIFF", "Head Analytical Gradients vs Finite Difference", "PASS",
                    f"Max relative finite-difference error = {max_fd_rel_err:.2e} < 1e-3", tolerance=1e-3, max_error=max_fd_rel_err)
    else:
        record_test("TEST-04-FINITE-DIFF", "Head Analytical Gradients vs Finite Difference", "FAIL",
                    f"Relative error = {max_fd_rel_err:.2e}", tolerance=1e-3, max_error=max_fd_rel_err)

    # Check 5: Input Gradient Backpropagation through Frozen Backbone
    x_test = tf.random.uniform((2, 224, 224, 3), 0.0, 1.0)
    y_test = tf.constant([[1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 1.0]], dtype=tf.float32)

    with tf.GradientTape() as tape_x:
        tape_x.watch(x_test)
        logits_x = corrected_model(x_test, training=False)
        loss_x = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_test, logits=logits_x))
    grad_x = tape_x.gradient(loss_x, x_test)

    is_finite = tf.reduce_all(tf.math.is_finite(grad_x)).numpy()
    grad_norm = tf.norm(grad_x).numpy()
    grad_mean_abs = tf.reduce_mean(tf.abs(grad_x)).numpy()

    if is_finite and grad_norm > 0 and grad_mean_abs > 1e-6:
        record_test("TEST-05-INPUT-GRADIENTS", "Input Gradients Nonzero & Finite through Backbone", "PASS",
                    f"Input grad norm = {grad_norm:.4f}, mean abs = {grad_mean_abs:.6f}, all finite = {is_finite}")
    else:
        record_test("TEST-05-INPUT-GRADIENTS", "Input Gradients Nonzero & Finite through Backbone", "FAIL",
                    f"Failed: norm={grad_norm}, mean={grad_mean_abs}, is_finite={is_finite}")

    # Check 6: Fast-AT Perturbation Budget Satisfaction
    # Step A: random init in [-eps, eps]
    delta0 = tf.random.uniform(tf.shape(x_test), -EPS_VAL, EPS_VAL, dtype=tf.float32)
    x_tilde = tf.clip_by_value(x_test + delta0, 0.0, 1.0)

    # Step B: single Fast-AT step
    with tf.GradientTape() as tape_at:
        tape_at.watch(x_tilde)
        l_tilde = corrected_model(x_tilde, training=False)
        loss_at = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_test, logits=l_tilde))
    g_x = tape_at.gradient(loss_at, x_tilde)
    x_adv = x_tilde + ALPHA_VAL * tf.sign(g_x)
    x_adv = tf.clip_by_value(x_adv, x_test - EPS_VAL, x_test + EPS_VAL)
    x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)

    # Check L_inf norm constraint
    linf_pert = tf.reduce_max(tf.abs(x_adv - x_test)).numpy()
    pixel_min = tf.reduce_min(x_adv).numpy()
    pixel_max = tf.reduce_max(x_adv).numpy()

    if linf_pert <= EPS_VAL + 1e-7 and pixel_min >= 0.0 and pixel_max <= 1.0:
        record_test("TEST-06-PERTURBATION-BUDGET", "Fast-AT Perturbation Budget L_inf <= 4/255 and [0,1] Clipping", "PASS",
                    f"Max perturbation = {linf_pert:.8f} <= {EPS_VAL:.8f}, pixel range = [{pixel_min:.4f}, {pixel_max:.4f}]",
                    tolerance=EPS_VAL, max_error=float(linf_pert))
    else:
        record_test("TEST-06-PERTURBATION-BUDGET", "Fast-AT Perturbation Budget L_inf <= 4/255 and [0,1] Clipping", "FAIL",
                    f"Violation: linf={linf_pert}, bounds=[{pixel_min}, {pixel_max}]")

    # Check 7 & 8: Trainable variables and Backbone Parameter Immutability
    trainable_vars = corrected_model.trainable_variables
    var_names = [v.name for v in trainable_vars]
    expected_names = ["linear_head/kernel:0", "linear_head/bias:0"]

    # Fingerprint initial conv1 weights
    conv1_init = corrected_model.get_layer("conv1/conv").get_weights()[0].copy()
    bn1_init = corrected_model.get_layer("conv1/bn").get_weights()[0].copy()

    # Run optimizer step on a dummy batch
    optimizer = keras.optimizers.legacy.RMSprop(learning_rate=1e-4)
    with tf.GradientTape() as tape_opt:
        clean_out = corrected_model(x_test, training=False)
        adv_out = corrected_model(x_adv, training=False)
        loss_clean = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_test, logits=clean_out))
        loss_adv = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_test, logits=adv_out))
        total_loss = 0.5 * loss_clean + 0.5 * loss_adv

    grads = tape_opt.gradient(total_loss, trainable_vars)
    optimizer.apply_gradients(zip(grads, trainable_vars))

    # Check that head updated
    W_after = linear_head.get_weights()[0]
    head_updated = not np.allclose(W_init, W_after)

    # Check that backbone did NOT update
    conv1_after = corrected_model.get_layer("conv1/conv").get_weights()[0]
    bn1_after = corrected_model.get_layer("conv1/bn").get_weights()[0]
    conv1_unchanged = np.array_equal(conv1_init, conv1_after)
    bn1_unchanged = np.array_equal(bn1_init, bn1_after)

    if var_names == expected_names and head_updated:
        record_test("TEST-07-HEAD-UPDATES", "Only Classification Head Variables Receive Updates", "PASS",
                    f"Trainable variables ({len(trainable_vars)}): {var_names}. Weights successfully updated.")
    else:
        record_test("TEST-07-HEAD-UPDATES", "Only Classification Head Variables Receive Updates", "FAIL",
                    f"Unexpected trainable vars: {var_names}, updated={head_updated}")

    if conv1_unchanged and bn1_unchanged:
        record_test("TEST-08-BACKBONE-IMMUTABLE", "DenseNet Backbone Parameters Strictly Frozen", "PASS",
                    "conv1/conv and conv1/bn weights identical before and after optimizer step.")
    else:
        record_test("TEST-08-BACKBONE-IMMUTABLE", "DenseNet Backbone Parameters Strictly Frozen", "FAIL",
                    "Backbone weights were modified during training step!")

    # Check 9: Small batch execution timing test (5 real batches)
    print("\n[Check 9] Running 5-batch pilot execution on cohort subset...")
    cohort_df = pd.read_csv(B4_COHORT_CSV).head(16 * 5)
    img_paths = cohort_df["Path"].tolist()
    label_cols = ["label_Atelectasis", "label_Cardiomegaly", "label_Consolidation", "label_Edema", "label_Pleural Effusion"]
    labels_subset = cohort_df[label_cols].values.astype(np.float32)

    batch_times = []
    for b_idx in range(5):
        t0 = time.time()
        batch_paths = img_paths[b_idx*16:(b_idx+1)*16]
        batch_labels = labels_subset[b_idx*16:(b_idx+1)*16]

        batch_imgs = []
        for p in batch_paths:
            clean_p = p.replace("CheXpert-v1.0-small/", "")
            full_p = os.path.join(DATA_DIR, clean_p)
            with Image.open(full_p) as img:
                img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
                arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
            batch_imgs.append(arr)
        x_b = tf.constant(np.stack(batch_imgs, axis=0))
        y_b = tf.constant(batch_labels)

        # Fast-AT step
        delta_b = tf.random.uniform(tf.shape(x_b), -EPS_VAL, EPS_VAL, dtype=tf.float32)
        x_tilde_b = tf.clip_by_value(x_b + delta_b, 0.0, 1.0)
        with tf.GradientTape() as tape_xb:
            tape_xb.watch(x_tilde_b)
            l_tilde_b = corrected_model(x_tilde_b, training=False)
            loss_at_b = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_b, logits=l_tilde_b))
        g_xb = tape_xb.gradient(loss_at_b, x_tilde_b)
        x_adv_b = x_tilde_b + ALPHA_VAL * tf.sign(g_xb)
        x_adv_b = tf.clip_by_value(x_adv_b, x_b - EPS_VAL, x_b + EPS_VAL)
        x_adv_b = tf.clip_by_value(x_adv_b, 0.0, 1.0)

        with tf.GradientTape() as tape_tb:
            l_clean_b = corrected_model(x_b, training=False)
            l_adv_b = corrected_model(x_adv_b, training=False)
            lc_b = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_b, logits=l_clean_b))
            la_b = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y_b, logits=l_adv_b))
            ltot_b = 0.5 * lc_b + 0.5 * la_b

        grads_b = tape_tb.gradient(ltot_b, corrected_model.trainable_variables)
        optimizer.apply_gradients(zip(grads_b, corrected_model.trainable_variables))

        elapsed = time.time() - t0
        batch_times.append(elapsed)
        print(f"  Batch {b_idx+1}/5: clean_loss={lc_b.numpy():.4f}, adv_loss={la_b.numpy():.4f}, total={ltot_b.numpy():.4f}, time={elapsed:.2f}s")

    avg_batch_time = np.mean(batch_times[1:])  # exclude first batch warmup
    est_epoch_time_min = (avg_batch_time * 200) / 60.0
    est_total_time_min = est_epoch_time_min * 2.0

    record_test("TEST-09-PILOT-BATCH-TIMING", "5-Batch Pilot Execution & Runtime Estimation", "PASS",
                f"Avg batch time = {avg_batch_time:.2f}s, Estimated 2-epoch training time = {est_total_time_min:.1f} minutes")

    print("=" * 78)
    all_pass = all(t["status"] == "PASS" for t in test_results)
    print(f"PREFLIGHT SUMMARY: {'ALL TESTS PASSED' if all_pass else 'FAILURES DETECTED'}")
    print(f"Total Tests: {len(test_results)}, Passed: {sum(1 for t in test_results if t['status'] == 'PASS')}, Failed: {sum(1 for t in test_results if t['status'] == 'FAIL')}")
    print("=" * 78)

    df_results = pd.DataFrame(test_results)
    out_csv = "research_improvements/stage_2b/GRADIENT_AND_ATTACK_TESTS.csv"
    df_results.to_csv(out_csv, index=False)
    print(f"Saved preflight test results to: {out_csv}")

    return all_pass

if __name__ == "__main__":
    success = run_preflight_checks()
    sys.exit(0 if success else 1)
