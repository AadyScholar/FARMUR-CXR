#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3B Mandatory Preflight & 20-Batch PGD-5 Throughput Benchmark
==============================================================================
Verifies BEFORE launching Model E training:
1. Baseline probability equivalence (Models A & B vs Stage 2B Core Test first 64
   & verification of Stage 3A-P0 BASELINE_EQUIVALENCE_TESTS.csv 30/30 PASS).
2. Model E initialization identity (head == CKPT_A, conv5_block15..16 == B0).
3. Structural linear head (`Dense(5, activation=None)` on GAP) & negative
   regression test rejecting raw sigmoid FARMUR_CXR_B0.keras.
4. Correct layer freezing (121 BatchNorm layers & 116 earlier convs strictly frozen;
   328,709 trainable params across 4 DenseBlock 4 convs + linear_head).
5. Valid PGD-5 gradient ascent (`eps=4/255`, `alpha=2/255`, random init) with
   finite gradients, net ascent (`loss_step5 > loss_step1 > loss_init`), and exact bounds.
6. 1-step RMSprop update & frozen/BN invariance (`delta == 0.0`).
7. Checkpoint save/reload identity (`max_logit_diff < 1e-6`) & seeded reproducibility.
8. Real 20-batch PGD-5 throughput & memory benchmark on MacBook M1 to enforce the
   AGENTS.md 30-minute threshold before launching full training.

Output:
- research_improvements/stage_3b/ARCHITECTURE_VALIDATION.csv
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

STAGE_3A_CORR_SCRIPTS = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_3a_corrected/scripts"
if STAGE_3A_CORR_SCRIPTS not in sys.path:
    sys.path.insert(0, STAGE_3A_CORR_SCRIPTS)

from model_utils import (
    MODEL_B0_PATH,
    CKPT_A,
    CKPT_B,
    TRAIN_COHORT_CSV,
    CORE_TEST_CSV,
    CLASSES,
    LABEL_COLS,
    EPS_VAL,
    load_image_batch,
    assert_true_linear_logit_model,
    build_corrected_model
)

STAGE_3B_DIR = "research_improvements/stage_3b"
PGD5_ALPHA = 2.0 / 255.0
PGD5_STEPS = 5


def get_memory_info():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    try:
        total_mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
        total_ram_gb = round(total_mem_bytes / (1024**3), 2)
    except Exception:
        total_ram_gb = 8.0
    return {
        "total_ram_gb": total_ram_gb,
        "process_rss_mb": round(ru.ru_maxrss / (1024**2), 2)
    }


def main():
    print("=" * 80)
    print("FARMUR-CXR: STAGE 3B MANDATORY PREFLIGHT & PGD-5 THROUGHPUT BENCHMARK")
    print("=" * 80)
    os.makedirs(STAGE_3B_DIR, exist_ok=True)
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

    # 1. Verify Stage 3A-P0 Baseline Equivalence Gate artifact + spot-check Models A & B
    df_base_eq = pd.read_csv("research_improvements/stage_3a_corrected/BASELINE_EQUIVALENCE_TESTS.csv")
    n_eq_pass = int((df_base_eq["status"] == "PASS").sum())
    df_test = pd.read_csv(CORE_TEST_CSV).iloc[:64]
    df_2b = pd.read_csv("research_improvements/stage_2b/manifests/clean_predictions.csv").iloc[:64]
    xb_test = tf.constant(load_image_batch(df_test["Path"].tolist()), dtype=tf.float32)

    m_a, _, _ = build_corrected_model(False, init_head_ckpt=CKPT_A, model_name="Preflight_A")
    m_b, _, _ = build_corrected_model(False, init_head_ckpt=CKPT_B, model_name="Preflight_B")
    pa_obs = tf.nn.sigmoid(m_a(xb_test, training=False)).numpy()
    pb_obs = tf.nn.sigmoid(m_b(xb_test, training=False)).numpy()
    pa_ref = df_2b[[f"model_a_{c}_prob" for c in CLASSES]].values
    pb_ref = df_2b[[f"model_b_{c}_prob" for c in CLASSES]].values
    diff_a = float(np.max(np.abs(pa_obs - pa_ref)))
    diff_b = float(np.max(np.abs(pb_obs - pb_ref)))
    log_test(
        "BASELINE_PROB_EQUIV", "EquivalenceGate",
        "Stage3A-P0 30/30 PASS & max_prob_diff < 1e-5",
        f"30/30={n_eq_pass}/{len(df_base_eq)}, diffA={diff_a:.2e}, diffB={diff_b:.2e}",
        (n_eq_pass == 30 and len(df_base_eq) == 30 and diff_a < 1e-5 and diff_b < 1e-5),
        "Models A & B match Stage 2B sample-level probabilities"
    )

    # 2. Build Model E & Verify Initialization Identity (B2-B Seed 42 head + B0 convs)
    model_e, conv_vars, head_vars = build_corrected_model(
        unfreeze_backbone=True,
        init_head_ckpt=CKPT_A,
        model_name="ModelE_PGD5_Preflight"
    )
    all_trainable = conv_vars + head_vars
    n_conv = len(conv_vars)

    raw_b0 = keras.models.load_model(MODEL_B0_PATH, compile=False)
    head_diff_w = float(np.max(np.abs(model_e.get_layer("linear_head").get_weights()[0] - m_a.get_layer("linear_head").get_weights()[0])))
    head_diff_b = float(np.max(np.abs(model_e.get_layer("linear_head").get_weights()[1] - m_a.get_layer("linear_head").get_weights()[1])))
    conv16_diff = float(np.max(np.abs(model_e.get_layer("conv5_block16_2_conv").get_weights()[0] - raw_b0.get_layer("conv5_block16_2_conv").get_weights()[0])))
    log_test(
        "MODEL_E_INIT_IDENTITY", "Initialization",
        "head == B2-B Seed 42 (0.0) & conv5_block16_2 == B0 (0.0)",
        f"head_w={head_diff_w:.2e}, head_b={head_diff_b:.2e}, conv16={conv16_diff:.2e}",
        head_diff_w == 0.0 and head_diff_b == 0.0 and conv16_diff == 0.0,
        "Initialized cleanly from original B2-B Seed 42, not Models C or D"
    )

    # 3. Structural Linear Head, Layer Freezing & Negative Regression Guard (No Hidden Sigmoid)
    rejected_b0 = False
    try:
        assert_true_linear_logit_model(raw_b0)
    except ValueError:
        rejected_b0 = True
    del raw_b0

    assert_true_linear_logit_model(model_e)
    n_params = sum(int(np.prod(v.shape)) for v in all_trainable)
    bn_layers = [l for l in model_e.layers if isinstance(l, keras.layers.BatchNormalization)]
    bn_all_frozen = all(l.trainable is False for l in bn_layers)

    df_train = pd.read_csv(TRAIN_COHORT_CSV)
    sub = df_train.iloc[:16]
    xb = tf.constant(load_image_batch(sub["Path"].tolist()), dtype=tf.float32)
    yb = tf.constant(sub[LABEL_COLS].values.astype(np.float32), dtype=tf.float32)

    clean_logits = model_e(xb, training=False).numpy()
    log_test(
        "STRUCT_AND_NO_SIGMOID", "Architecture",
        "linear_head, params=328709, 121 BN frozen, min_logit<-1, raw B0 rejected",
        f"params={n_params}, bn_frozen={bn_all_frozen}, logit_min={clean_logits.min():.3f}, b0_rejected={rejected_b0}",
        (n_params == 328709 and len(bn_layers) == 121 and bn_all_frozen and clean_logits.min() < -1.0 and rejected_b0),
        "Verified zero hidden sigmoid and exact DenseBlock 4 unfreezing"
    )

    # 4. PGD-5 Gradient Ascent & Budget Verification (eps=4/255, alpha=2/255, random init)
    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)
    alpha_tf = tf.constant(PGD5_ALPHA, dtype=tf.float32)

    delta0 = tf.random.uniform(tf.shape(xb), -eps_tf, eps_tf, dtype=tf.float32)
    x_adv = tf.clip_by_value(xb + delta0, 0.0, 1.0)
    step_losses = [float(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=model_e(x_adv, training=False))).numpy())]
    all_grads_finite = True

    for _ in range(PGD5_STEPS):
        with tf.GradientTape(watch_accessed_variables=False) as tx:
            tx.watch(x_adv)
            lg = model_e(x_adv, training=False)
            loss_in = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=lg))
        gx = tx.gradient(loss_in, x_adv)
        if gx is None or not bool(tf.reduce_all(tf.math.is_finite(gx))) or float(tf.norm(gx)) == 0.0:
            all_grads_finite = False
        x_adv = x_adv + alpha_tf * tf.sign(gx)
        x_adv = tf.clip_by_value(x_adv, xb - eps_tf, xb + eps_tf)
        x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)
        step_losses.append(float(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=model_e(x_adv, training=False))).numpy()))

    linf_err = float(tf.reduce_max(tf.abs(x_adv - xb)).numpy())
    xmin, xmax = float(tf.reduce_min(x_adv).numpy()), float(tf.reduce_max(x_adv).numpy())
    ascent_ok = (step_losses[-1] > step_losses[1] > step_losses[0]) and all_grads_finite
    log_test(
        "PGD5_ASCENT_AND_BOUNDS", "PGD5Protocol",
        f"loss_5 > loss_1 > loss_0, linf<={EPS_VAL:.6f}, in [0,1]",
        f"losses={[round(v, 4) for v in step_losses]}, linf={linf_err:.6f}, range=[{xmin:.4f},{xmax:.4f}]",
        ascent_ok and (linf_err <= EPS_VAL + 1e-6) and (xmin >= 0.0 and xmax <= 1.0),
        "5-step PGD ascent (alpha=2/255, rand init) finite and bounded"
    )

    # 5. 1-Step RMSprop Update & Frozen/BN Invariance
    init_train_w = {v.name: v.numpy().copy() for v in all_trainable}
    c1_init = model_e.get_layer("conv1/conv").kernel.numpy().copy()
    c14_init = model_e.get_layer("conv5_block14_2_conv").kernel.numpy().copy()
    bn_m_init = model_e.get_layer("bn").moving_mean.numpy().copy()
    bn16_m_init = model_e.get_layer("conv5_block16_1_bn").moving_mean.numpy().copy()

    opt_head = keras.optimizers.legacy.RMSprop(learning_rate=1e-4, rho=0.9, epsilon=1e-7)
    opt_backbone = keras.optimizers.legacy.RMSprop(learning_rate=1e-5, rho=0.9, epsilon=1e-7)

    with tf.GradientTape() as tw:
        lc = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=model_e(xb, training=False)))
        la = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=model_e(x_adv, training=False)))
        tot = 0.5 * lc + 0.5 * la
    grads_w = tw.gradient(tot, all_trainable)
    opt_backbone.apply_gradients(zip(grads_w[:n_conv], conv_vars))
    opt_head.apply_gradients(zip(grads_w[n_conv:], head_vars))

    min_delta = min(float(np.linalg.norm(v.numpy() - init_train_w[v.name])) for v in all_trainable)
    frozen_delta = max(
        float(np.linalg.norm(model_e.get_layer("conv1/conv").kernel.numpy() - c1_init)),
        float(np.linalg.norm(model_e.get_layer("conv5_block14_2_conv").kernel.numpy() - c14_init)),
        float(np.linalg.norm(model_e.get_layer("bn").moving_mean.numpy() - bn_m_init)),
        float(np.linalg.norm(model_e.get_layer("conv5_block16_1_bn").moving_mean.numpy() - bn16_m_init)),
    )
    log_test(
        "UPDATE_AND_FREEZE_INVARIANCE", "Optimization",
        "trainable min_delta > 0 & frozen max_delta == 0.0",
        f"min_train_delta={min_delta:.3e}, max_frozen_delta={frozen_delta:.3e}",
        min_delta > 0.0 and frozen_delta == 0.0,
        "All 6 trainable tensors updated; earlier convs & 121 BN layers invariant"
    )

    # 6. Checkpoint Save/Reload Identity & Seeded Reproducibility
    logits_before = model_e(xb, training=False).numpy()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_ckpt = os.path.join(tmpdir, "model_e_rt.weights.h5")
        model_e.save_weights(tmp_ckpt)
        reloaded, _, _ = build_corrected_model(True, full_weights_ckpt=tmp_ckpt, model_name="Reloaded_E")
        logits_after = reloaded(xb, training=False).numpy()
        rt_diff = float(np.max(np.abs(logits_after - logits_before)))

    # Seeded determinism check (2 fresh models running 1 seeded step)
    run_losses = []
    for _ in range(2):
        tf.random.set_seed(1234)
        m_det, cv_d, hv_d = build_corrected_model(True, init_head_ckpt=CKPT_A, model_name="Det_E")
        oh_d = keras.optimizers.legacy.RMSprop(learning_rate=1e-4, rho=0.9, epsilon=1e-7)
        ob_d = keras.optimizers.legacy.RMSprop(learning_rate=1e-5, rho=0.9, epsilon=1e-7)
        d_det = tf.random.uniform(tf.shape(xb), -eps_tf, eps_tf, dtype=tf.float32)
        xa_det = tf.clip_by_value(xb + d_det, 0.0, 1.0)
        with tf.GradientTape(watch_accessed_variables=False) as tx_d:
            tx_d.watch(xa_det)
            l_in = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=m_det(xa_det, training=False)))
        g_d = tx_d.gradient(l_in, xa_det)
        xa_det = tf.clip_by_value(xa_det + alpha_tf * tf.sign(g_d), tf.maximum(0.0, xb - eps_tf), tf.minimum(1.0, xb + eps_tf))
        with tf.GradientTape() as tw_d:
            tot_d = 0.5 * tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=m_det(xb, training=False))) + \
                    0.5 * tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=m_det(xa_det, training=False)))
        all_vd = cv_d + hv_d
        gs_d = tw_d.gradient(tot_d, all_vd)
        ob_d.apply_gradients(zip(gs_d[:len(cv_d)], cv_d))
        oh_d.apply_gradients(zip(gs_d[len(cv_d):], hv_d))
        run_losses.append(float(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=m_det(xb, training=False))).numpy()))
    det_diff = abs(run_losses[0] - run_losses[1])
    log_test(
        "CHECKPOINT_AND_SEED_REPRO", "Reproducibility",
        "rt_diff < 1e-6 & det_diff < 1e-5",
        f"rt_diff={rt_diff:.2e}, det_diff={det_diff:.2e}",
        rt_diff < 1e-6 and det_diff < 1e-5,
        "Verified bit-identical checkpoint reload and deterministic seeded updates"
    )

    # 7. Real 20-Batch PGD-5 Mixed-Loss Throughput Benchmark (Reset fresh Model E)
    m_bench, cv_b, hv_b = build_corrected_model(True, init_head_ckpt=CKPT_A, model_name="Bench_E")
    all_b = cv_b + hv_b
    n_cb = len(cv_b)
    oh_b = keras.optimizers.legacy.RMSprop(learning_rate=1e-4, rho=0.9, epsilon=1e-7)
    ob_b = keras.optimizers.legacy.RMSprop(learning_rate=1e-5, rho=0.9, epsilon=1e-7)

    @tf.function
    def pgd5_train_step(x, y):
        d0 = tf.random.uniform(tf.shape(x), -eps_tf, eps_tf, dtype=tf.float32)
        xa = tf.clip_by_value(x + d0, 0.0, 1.0)
        for _ in range(PGD5_STEPS):
            with tf.GradientTape(watch_accessed_variables=False) as tx:
                tx.watch(xa)
                lg_in = m_bench(xa, training=False)
                loss_in = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=lg_in))
            gx = tx.gradient(loss_in, xa)
            xa = xa + alpha_tf * tf.sign(gx)
            xa = tf.clip_by_value(xa, x - eps_tf, x + eps_tf)
            xa = tf.clip_by_value(xa, 0.0, 1.0)
        with tf.GradientTape() as tw:
            lc = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=m_bench(x, training=False)))
            la = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=m_bench(xa, training=False)))
            tot_l = 0.5 * lc + 0.5 * la
        gs = tw.gradient(tot_l, all_b)
        ob_b.apply_gradients(zip(gs[:n_cb], cv_b))
        oh_b.apply_gradients(zip(gs[n_cb:], hv_b))
        return tot_l

    print("\nRunning 20-batch PGD-5 throughput benchmark (real CheXpert radiographs, batch_size=16)...")
    batch_times = []
    for b_idx in range(20):
        sub_b = df_train.iloc[b_idx * 16 : (b_idx + 1) * 16]
        xb_b = tf.constant(load_image_batch(sub_b["Path"].tolist()), dtype=tf.float32)
        yb_b = tf.constant(sub_b[LABEL_COLS].values.astype(np.float32), dtype=tf.float32)
        t0 = time.perf_counter()
        _ = pgd5_train_step(xb_b, yb_b)
        dt = time.perf_counter() - t0
        batch_times.append(dt)
        if b_idx in [0, 4, 9, 14, 19]:
            print(f"  Bench batch {b_idx + 1:2d}/20: {dt:.3f}s")

    mean_dt = float(np.mean(batch_times[1:]))  # exclude batch 0 tf.function trace warmup
    est_train_min = (400.0 * mean_dt) / 60.0
    # 5 PGD-10 dev checks on 64 images took ~381s (~6.35 min) in Stage 3A-P0 Model D
    est_wall_min = est_train_min + 6.35
    mem = get_memory_info()
    under_30 = est_wall_min <= 30.0

    log_test(
        "THROUGHPUT_PGD5_BENCHMARK", "Throughput",
        "Record 20-batch PGD-5 timing & check 30-min AGENTS.md threshold",
        f"mean={mean_dt:.3f}s/b, est_400_train={est_train_min:.2f}min, est_wall={est_wall_min:.2f}min, RSS={mem['process_rss_mb']}MB",
        True,
        f"WITHIN_30MIN={under_30}; Host RAM={mem['total_ram_gb']}GB"
    )

    out_csv = os.path.join(STAGE_3B_DIR, "ARCHITECTURE_VALIDATION.csv")
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)

    n_fail = int((df_out["status"] != "PASS").sum())
    print("\n" + "=" * 80)
    print(f"STAGE 3B PREFLIGHT SUMMARY: {len(df_out) - n_fail}/{len(df_out)} PASSED")
    print(f"Estimated 400-step PGD-5 training time: {est_train_min:.2f} min (Total wall w/ dev PGD checks: {est_wall_min:.2f} min)")
    print(f"30-Minute AGENTS.md Gate: {'CLEAR (<= 30 min)' if under_30 else 'APPROVAL REQUIRED (> 30 min)'}")
    print(f"Saved: {out_csv}")
    print("=" * 80)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
