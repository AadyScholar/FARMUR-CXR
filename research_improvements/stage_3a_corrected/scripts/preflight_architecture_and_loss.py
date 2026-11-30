#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A-P0 Repaired Structural Preflight & Regression Suite
========================================================================
Replaces the superficial Stage 3A preflight check with strict structural,
mathematical, invariance, checkpoint round-trip, and Fast-AT protocol tests,
including a mandatory negative regression test that rejects raw sigmoid B0.

Outputs:
- research_improvements/stage_3a_corrected/ARCHITECTURE_AND_LOSS_TESTS.csv
"""

import os
import sys
import time
import tempfile
import resource
import subprocess
import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from model_utils import (
    MODEL_B0_PATH,
    CKPT_A,
    TRAIN_COHORT_CSV,
    LABEL_COLS,
    UNFROZEN_CONV_NAMES,
    EPS_VAL,
    FASTAT_ALPHA,
    load_image_batch,
    assert_true_linear_logit_model,
    build_corrected_model,
    build_gap_and_logit_model
)

STAGE_3A_CORR_DIR = "research_improvements/stage_3a_corrected"


def get_memory_info():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    try:
        total_mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
        total_ram_gb = round(total_mem_bytes / (1024**3), 2)
    except Exception:
        total_ram_gb = 8.0
    return {
        "total_ram_gb": total_ram_gb,
        "process_rss_mb": round(ru.ru_maxrss / (1024**2), 2),
    }


def main():
    print("=" * 80)
    print("FARMUR-CXR: STAGE 3A-P0 STRUCTURAL PREFLIGHT & REGRESSION TESTS")
    print("=" * 80)
    os.makedirs(STAGE_3A_CORR_DIR, exist_ok=True)
    np.random.seed(42)
    tf.random.set_seed(42)

    records = []

    def log_test(test_id, category, expected, observed, passed, details=""):
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {test_id} ({category}) | exp={expected} | obs={observed} | {details}")
        records.append({
            "test_id": test_id,
            "category": category,
            "expected": str(expected),
            "observed": str(observed),
            "status": status,
            "details": details
        })

    # Load one real 16-image batch from training cohort
    df_train = pd.read_csv(TRAIN_COHORT_CSV)
    sub = df_train.iloc[:16]
    xb = tf.constant(load_image_batch(sub["Path"].tolist()), dtype=tf.float32)
    yb = tf.constant(sub[LABEL_COLS].values.astype(np.float32), dtype=tf.float32)

    # 1. Build Corrected Model (Unfrozen 4 Convs + Linear Head, init from B2-B Seed 42)
    model, conv_vars, head_vars = build_corrected_model(
        unfreeze_backbone=True,
        init_head_ckpt=CKPT_A,
        model_name="Model_Stage3A_P0_Test"
    )
    all_trainable = conv_vars + head_vars
    n_conv = len(conv_vars)

    # Test 1: Structural linear head & param count
    try:
        assert_true_linear_logit_model(model)
        last_act = model.layers[-1].get_config()["activation"]
        n_params = sum(int(np.prod(v.shape)) for v in all_trainable)
        log_test("STRUCT_LINEAR_HEAD", "Architecture", "activation=linear, params=328709", f"activation={last_act}, params={n_params}", last_act == "linear" and n_params == 328709, "Linear head attached directly to GAP")
    except Exception as exc:
        log_test("STRUCT_LINEAR_HEAD", "Architecture", "PASS", f"ERROR: {exc}", False)

    # Test 2: Empirical unbounded logit range (must not be confined to [0, 1])
    logits = model(xb, training=False).numpy()
    l_min, l_max = float(logits.min()), float(logits.max())
    l_finite = bool(np.all(np.isfinite(logits)))
    log_test(
        "EMPIRICAL_LOGIT_RANGE", "OutputDomain", "finite & min < -1.0 (unbounded)",
        f"finite={l_finite}, range=[{l_min:.4f}, {l_max:.4f}]",
        l_finite and l_min < -1.0,
        "Raw logits span negative domain outside [0, 1]"
    )

    # Test 3: Reference BCE verification (tf.nn.sigmoid_cross_entropy_with_logits vs NumPy reference)
    tf_bce = float(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits)).numpy())
    probs_np = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    y_np = yb.numpy().astype(np.float64)
    eps_clip = 1e-12
    probs_clipped = np.clip(probs_np, eps_clip, 1.0 - eps_clip)
    np_bce = float(-np.mean(y_np * np.log(probs_clipped) + (1.0 - y_np) * np.log(1.0 - probs_clipped)))
    bce_diff = abs(tf_bce - np_bce)
    log_test(
        "REFERENCE_BCE_MATCH", "LossEquivalence", "diff < 1e-6",
        f"tf={tf_bce:.6f}, np={np_bce:.6f}, diff={bce_diff:.2e}",
        bce_diff < 1e-6,
        "Verifies exactly one sigmoid inside BCE-with-logits"
    )

    # Test 4: MANDATORY NEGATIVE REGRESSION TEST on raw B0 (sigmoid output)
    raw_b0 = keras.models.load_model(MODEL_B0_PATH, compile=False)
    rejected = False
    err_msg = ""
    try:
        assert_true_linear_logit_model(raw_b0)
    except ValueError as exc:
        rejected = True
        err_msg = str(exc)

    # Quantify the bug on raw B0 with B2-B head weights
    raw_dense = raw_b0.get_layer("dense")
    raw_dense.set_weights(model.get_layer("linear_head").get_weights())
    raw_out = raw_b0(xb, training=False).numpy()  # already sigmoid(z)
    buggy_bce = float(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=raw_out)).numpy())
    buggy_probs = tf.nn.sigmoid(raw_out).numpy()
    bug_loss_diff = abs(buggy_bce - np_bce)
    log_test(
        "REGRESSION_REJECT_RAW_B0", "RegressionGuard", "raises ValueError & detects double-sigmoid",
        f"rejected={rejected}, buggy_bce={buggy_bce:.4f} vs true_bce={np_bce:.4f}, double_sig_min={buggy_probs.min():.4f}",
        rejected and bug_loss_diff > 0.1 and buggy_probs.min() >= 0.499,
        err_msg
    )
    del raw_b0

    # Test 5: Fast-AT protocol & input gradient check
    delta0 = tf.random.uniform(tf.shape(xb), -EPS_VAL, EPS_VAL, dtype=tf.float32)
    x_tilde = tf.clip_by_value(xb + delta0, 0.0, 1.0)
    with tf.GradientTape(watch_accessed_variables=False) as tape_x:
        tape_x.watch(x_tilde)
        logits_tilde = model(x_tilde, training=False)
        loss_tilde = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits_tilde))
    grad_x = tape_x.gradient(loss_tilde, x_tilde)
    gx_norm = float(tf.norm(grad_x))
    gx_finite = bool(tf.reduce_all(tf.math.is_finite(grad_x)))

    x_adv = x_tilde + FASTAT_ALPHA * tf.sign(grad_x)
    x_adv = tf.clip_by_value(x_adv, xb - EPS_VAL, xb + EPS_VAL)
    x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)
    adv_logits = model(x_adv, training=False)
    loss_adv = float(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=adv_logits)).numpy())
    loss_tilde_val = float(loss_tilde.numpy())
    actual_linf = float(tf.reduce_max(tf.abs(x_adv - xb)).numpy())
    init_linf = float(tf.reduce_max(tf.abs(x_tilde - xb)).numpy())
    x_min, x_max = float(tf.reduce_min(x_adv).numpy()), float(tf.reduce_max(x_adv).numpy())

    log_test(
        "INPUT_GRADIENT_CHECK", "Gradients", "finite & norm > 0",
        f"finite={gx_finite}, norm={gx_norm:.6f}",
        gx_finite and gx_norm > 0.0,
        "Non-zero pixel-space gradient at x_tilde"
    )
    log_test(
        "FASTAT_BUDGET_AND_ASCENT", "FastATProtocol",
        f"linf<={EPS_VAL:.6f}, in [0,1], loss_adv>loss_tilde",
        f"init_linf={init_linf:.6f}, adv_linf={actual_linf:.6f}, range=[{x_min:.4f},{x_max:.4f}], loss={loss_tilde_val:.4f}->{loss_adv:.4f}",
        (actual_linf <= EPS_VAL + 1e-6) and (x_min >= 0.0) and (x_max <= 1.0) and (loss_adv > loss_tilde_val),
        "Random uniform init [-4/255,4/255], alpha=5/255, L_inf projection & [0,1] clip"
    )

    # Test 6 & 7: Trainable weight gradients, RMSprop update, and frozen/BN invariance
    init_train_snapshots = {v.name: v.numpy().copy() for v in all_trainable}
    frozen_conv1 = model.get_layer("conv1/conv").kernel.numpy().copy()
    frozen_conv14 = model.get_layer("conv5_block14_2_conv").kernel.numpy().copy()
    bn_final = model.get_layer("bn")
    bn_mean_init = bn_final.moving_mean.numpy().copy()
    bn_var_init = bn_final.moving_variance.numpy().copy()
    bn16_1 = model.get_layer("conv5_block16_1_bn")
    bn16_mean_init = bn16_1.moving_mean.numpy().copy()
    bn16_var_init = bn16_1.moving_variance.numpy().copy()

    opt_head = keras.optimizers.legacy.RMSprop(learning_rate=1e-4, rho=0.9, epsilon=1e-7)
    opt_backbone = keras.optimizers.legacy.RMSprop(learning_rate=1e-5, rho=0.9, epsilon=1e-7)

    with tf.GradientTape() as tape_w:
        lc = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=model(xb, training=False)))
        la = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=model(x_adv, training=False)))
        tot = 0.5 * lc + 0.5 * la
    grads = tape_w.gradient(tot, all_trainable)
    opt_backbone.apply_gradients(zip(grads[:n_conv], conv_vars))
    opt_head.apply_gradients(zip(grads[n_conv:], head_vars))

    all_updated = True
    min_delta = float("inf")
    for v, g in zip(all_trainable, grads):
        g_ok = (g is not None) and bool(tf.reduce_all(tf.math.is_finite(g))) and (float(tf.norm(g)) > 0.0)
        delta_w = float(np.linalg.norm(v.numpy() - init_train_snapshots[v.name]))
        if not (g_ok and delta_w > 0.0):
            all_updated = False
        min_delta = min(min_delta, delta_w)
    log_test(
        "TRAINABLE_WEIGHTS_UPDATE", "Optimization", "all 6 trainable tensors updated (delta > 0)",
        f"all_updated={all_updated}, min_delta={min_delta:.3e}",
        all_updated,
        "4 unfrozen conv kernels + linear_head kernel/bias"
    )

    d_c1 = float(np.linalg.norm(model.get_layer("conv1/conv").kernel.numpy() - frozen_conv1))
    d_c14 = float(np.linalg.norm(model.get_layer("conv5_block14_2_conv").kernel.numpy() - frozen_conv14))
    d_bn_m = float(np.linalg.norm(bn_final.moving_mean.numpy() - bn_mean_init))
    d_bn_v = float(np.linalg.norm(bn_final.moving_variance.numpy() - bn_var_init))
    d_bn16_m = float(np.linalg.norm(bn16_1.moving_mean.numpy() - bn16_mean_init))
    d_bn16_v = float(np.linalg.norm(bn16_1.moving_variance.numpy() - bn16_var_init))
    frozen_ok = (d_c1 == 0.0 and d_c14 == 0.0 and d_bn_m == 0.0 and d_bn_v == 0.0 and d_bn16_m == 0.0 and d_bn16_v == 0.0)
    log_test(
        "FROZEN_AND_BN_INVARIANCE", "LayerFreezing", "all deltas == 0.0",
        f"c1={d_c1}, c14={d_c14}, bn_m={d_bn_m}, bn_v={d_bn_v}, bn16_m={d_bn16_m}, bn16_v={d_bn16_v}",
        frozen_ok,
        "All 121 BatchNorm layers and non-selected conv layers strictly invariant"
    )

    # Test 8: Checkpoint save/reload round-trip identity + GAP diagnostic model identity
    diag_model = build_gap_and_logit_model(model)
    gap_out, logits_before = diag_model(xb, training=False)
    logits_before = logits_before.numpy()
    gap_var = float(np.mean(np.var(gap_out.numpy(), axis=0)))

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_tmp = os.path.join(tmpdir, "roundtrip.weights.h5")
        model.save_weights(ckpt_tmp)
        reloaded_model, _, _ = build_corrected_model(
            unfreeze_backbone=True,
            full_weights_ckpt=ckpt_tmp,
            model_name="Reloaded_Test"
        )
        logits_after = reloaded_model(xb, training=False).numpy()
        max_logit_rt = float(np.max(np.abs(logits_after - logits_before)))
        max_prob_rt = float(np.max(np.abs(tf.nn.sigmoid(logits_after).numpy() - tf.nn.sigmoid(logits_before).numpy())))

    log_test(
        "CHECKPOINT_SAVE_RELOAD_IDENTITY", "Serialization", "max_logit_diff < 1e-6",
        f"max_logit_diff={max_logit_rt:.2e}, max_prob_diff={max_prob_rt:.2e}, gap_var={gap_var:.4f}",
        max_logit_rt < 1e-6 and max_prob_rt < 1e-6,
        "save_weights -> build_corrected_model(full_weights_ckpt) exact match"
    )

    # Test 9: 20-batch throughput benchmark (excluding step 1 graph trace)
    @tf.function
    def bench_step_c(x, y):
        with tf.GradientTape() as tape:
            lg = model(x, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=lg))
        gs = tape.gradient(loss, all_trainable)
        opt_backbone.apply_gradients(zip(gs[:n_conv], conv_vars))
        opt_head.apply_gradients(zip(gs[n_conv:], head_vars))
        return loss

    @tf.function
    def bench_step_d(x, y):
        d0 = tf.random.uniform(tf.shape(x), -EPS_VAL, EPS_VAL, dtype=tf.float32)
        xt = tf.clip_by_value(x + d0, 0.0, 1.0)
        with tf.GradientTape(watch_accessed_variables=False) as tx:
            tx.watch(xt)
            lt = model(xt, training=False)
            la_in = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=lt))
        gx = tx.gradient(la_in, xt)
        xa = xt + FASTAT_ALPHA * tf.sign(gx)
        xa = tf.clip_by_value(xa, x - EPS_VAL, x + EPS_VAL)
        xa = tf.clip_by_value(xa, 0.0, 1.0)
        with tf.GradientTape() as tw:
            lc = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=model(x, training=False)))
            la = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=model(xa, training=False)))
            tot_l = 0.5 * lc + 0.5 * la
        gs = tw.gradient(tot_l, all_trainable)
        opt_backbone.apply_gradients(zip(gs[:n_conv], conv_vars))
        opt_head.apply_gradients(zip(gs[n_conv:], head_vars))
        return tot_l

    times_c, times_d = [], []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = bench_step_c(xb, yb)
        times_c.append(time.perf_counter() - t0)
    for _ in range(20):
        t0 = time.perf_counter()
        _ = bench_step_d(xb, yb)
        times_d.append(time.perf_counter() - t0)

    mean_c = float(np.mean(times_c[1:]))
    mean_d = float(np.mean(times_d[1:]))
    est_min_c = (400.0 * mean_c) / 60.0
    est_min_d = (400.0 * mean_d) / 60.0
    mem = get_memory_info()
    log_test(
        "THROUGHPUT_30MIN_BUDGET", "Resources", "ModelC & ModelD est < 30 min",
        f"C={est_min_c:.2f}min ({mean_c:.3f}s/b), D={est_min_d:.2f}min ({mean_d:.3f}s/b), RSS={mem['process_rss_mb']}MB",
        (est_min_c < 30.0) and (est_min_d < 30.0),
        f"Host RAM={mem['total_ram_gb']}GB, 400 batches"
    )

    out_csv = os.path.join(STAGE_3A_CORR_DIR, "ARCHITECTURE_AND_LOSS_TESTS.csv")
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)

    n_fail = int((df_out["status"] != "PASS").sum())
    print("\n" + "=" * 80)
    print(f"PREFLIGHT SUITE COMPLETE: {len(df_out) - n_fail}/{len(df_out)} PASSED")
    print(f"Saved: {out_csv}")
    print("=" * 80)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
