#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A-P0 Mandatory Baseline Equivalence Gate
===========================================================
Rebuilds Model A (B2-B Seed 42) and Model B (Corrected Stage 2B/2C Seed 42)
using the repaired linear-logit architecture (`model_utils.build_corrected_model`)
and verifies sample-by-sample logit, probability, FGSM, and metric equivalence
against the authoritative Stage 2B and Stage 2E manifests BEFORE any training.

Exits with code 1 if ANY check fails.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import tensorflow as tf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from model_utils import (
    CKPT_A,
    CKPT_B,
    CORE_TEST_CSV,
    EXPERT_VALID_CSV,
    CLASSES,
    LABEL_COLS,
    STAGE2C_THRESHOLDS,
    UNIV_05_THRESHOLDS,
    EPS_VAL,
    load_image_batch,
    build_corrected_model,
    evaluate_predictions
)

STAGE_3A_CORR_DIR = "research_improvements/stage_3a_corrected"
STAGE_2B_CLEAN_MANIFEST = "research_improvements/stage_2b/manifests/clean_predictions.csv"
STAGE_2B_FGSM_MANIFEST = "research_improvements/stage_2b/manifests/fgsm_predictions.csv"
STAGE_2E_EXPERT_MANIFEST = "research_improvements/stage_2e/manifests/expert_validation_sample_predictions.csv"


def predict_logits_and_probs(model, paths, batch_size=32):
    logits_list = []
    n = len(paths)
    for start in range(0, n, batch_size):
        sub_paths = paths[start : min(start + batch_size, n)]
        xb = tf.constant(load_image_batch(sub_paths), dtype=tf.float32)
        logits = model(xb, training=False).numpy()
        logits_list.append(logits)
    logits_all = np.concatenate(logits_list, axis=0)
    probs_all = tf.nn.sigmoid(logits_all).numpy()
    return logits_all, probs_all


def run_fgsm_subset(model, paths, labels, batch_size=32):
    eps_tf = tf.constant(EPS_VAL, dtype=tf.float32)

    @tf.function
    def _fgsm_batch(x, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            logits = model(x, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
        grad = tape.gradient(loss, x)
        x_adv = x + eps_tf * tf.sign(grad)
        x_adv = tf.clip_by_value(x_adv, x - eps_tf, x + eps_tf)
        x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)
        return model(x_adv, training=False)

    probs_list = []
    logits_list = []
    n = len(paths)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = tf.constant(load_image_batch(paths[start:end]), dtype=tf.float32)
        yb = tf.constant(labels[start:end], dtype=tf.float32)
        adv_logits = _fgsm_batch(xb, yb).numpy()
        logits_list.append(adv_logits)
        probs_list.append(tf.nn.sigmoid(adv_logits).numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(probs_list, axis=0)


def main():
    print("=" * 80)
    print("FARMUR-CXR: STAGE 3A-P0 MANDATORY BASELINE EQUIVALENCE GATE")
    print("=" * 80)
    os.makedirs(STAGE_3A_CORR_DIR, exist_ok=True)
    t0 = time.perf_counter()

    records = []

    def log_check(test_id, category, cohort, metric_or_target, expected, observed, max_diff, tolerance, passed, notes=""):
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {test_id} ({cohort}) | exp={expected} | obs={observed} | diff={max_diff:.3e} <= {tolerance:.1e}")
        records.append({
            "test_id": test_id,
            "category": category,
            "cohort": cohort,
            "metric_or_target": metric_or_target,
            "expected": expected,
            "observed": observed,
            "abs_diff": round(float(max_diff), 8),
            "tolerance": tolerance,
            "status": status,
            "notes": notes
        })

    # 1. Build Models A and B using repaired builder
    print("\n[1/4] Building Model A and Model B with verified linear head...")
    model_a, _, _ = build_corrected_model(unfreeze_backbone=False, init_head_ckpt=CKPT_A, model_name="ModelA_Verified")
    model_b, _, _ = build_corrected_model(unfreeze_backbone=False, init_head_ckpt=CKPT_B, model_name="ModelB_Verified")

    log_check(
        "ARCH_LINEAR_A", "Architecture", "ModelA", "final_layer_activation",
        "linear", model_a.layers[-1].get_config()["activation"], 0.0, 0.0,
        model_a.layers[-1].get_config()["activation"] == "linear",
        "Dense(5, activation=None) attached to global_average_pooling2d"
    )
    log_check(
        "ARCH_LINEAR_B", "Architecture", "ModelB", "final_layer_activation",
        "linear", model_b.layers[-1].get_config()["activation"], 0.0, 0.0,
        model_b.layers[-1].get_config()["activation"] == "linear",
        "Dense(5, activation=None) attached to global_average_pooling2d"
    )

    # 2. Internal Core Test (N=2,002) Equivalence vs Stage 2B Manifest
    print("\n[2/4] Verifying Core Test (N=2,002) sample-level agreement vs Stage 2B...")
    df_test = pd.read_csv(CORE_TEST_CSV)
    df_2b_clean = pd.read_csv(STAGE_2B_CLEAN_MANIFEST)
    assert len(df_test) == 2002 and len(df_2b_clean) == 2002
    assert (df_test["Path"].values == df_2b_clean["Path"].values).all(), "Row Path mismatch with Stage 2B clean manifest!"
    assert (df_test["patient_id"].values == df_2b_clean["patient_id"].values).all(), "patient_id mismatch!"

    test_paths = df_test["Path"].tolist()
    test_labels = df_test[LABEL_COLS].values.astype(np.float32)

    la_test, pa_test = predict_logits_and_probs(model_a, test_paths, batch_size=32)
    lb_test, pb_test = predict_logits_and_probs(model_b, test_paths, batch_size=32)

    ref_la = df_2b_clean[[f"model_a_{c}_logit" for c in CLASSES]].values
    ref_pa = df_2b_clean[[f"model_a_{c}_prob" for c in CLASSES]].values
    ref_lb = df_2b_clean[[f"model_b_{c}_logit" for c in CLASSES]].values
    ref_pb = df_2b_clean[[f"model_b_{c}_prob" for c in CLASSES]].values

    max_diff_la = float(np.max(np.abs(la_test - ref_la)))
    max_diff_pa = float(np.max(np.abs(pa_test - ref_pa)))
    max_diff_lb = float(np.max(np.abs(lb_test - ref_lb)))
    max_diff_pb = float(np.max(np.abs(pb_test - ref_pb)))

    log_check("CORE_LOGIT_A", "SampleLogits", "CoreTest_N2002", "ModelA_max_abs_logit_diff", 0.0, max_diff_la, max_diff_la, 1e-4, max_diff_la < 1e-4, "10,010 logits compared")
    log_check("CORE_PROB_A", "SampleProbs", "CoreTest_N2002", "ModelA_max_abs_prob_diff", 0.0, max_diff_pa, max_diff_pa, 1e-5, max_diff_pa < 1e-5, "10,010 probs compared")
    log_check("CORE_LOGIT_B", "SampleLogits", "CoreTest_N2002", "ModelB_max_abs_logit_diff", 0.0, max_diff_lb, max_diff_lb, 1e-4, max_diff_lb < 1e-4, "10,010 logits compared")
    log_check("CORE_PROB_B", "SampleProbs", "CoreTest_N2002", "ModelB_max_abs_prob_diff", 0.0, max_diff_pb, max_diff_pb, 1e-5, max_diff_pb < 1e-5, "10,010 probs compared")

    # Metrics check on Core Test
    res_a_u05 = evaluate_predictions(pa_test, test_labels, UNIV_05_THRESHOLDS)
    res_a_dev = evaluate_predictions(pa_test, test_labels, STAGE2C_THRESHOLDS["ModelA"])
    res_b_u05 = evaluate_predictions(pb_test, test_labels, UNIV_05_THRESHOLDS)
    res_b_dev = evaluate_predictions(pb_test, test_labels, STAGE2C_THRESHOLDS["ModelB"])

    metric_checks_core = [
        ("CORE_AUC_A", "ModelA_Macro_ROC_AUC", 0.7061, res_a_u05["macro_roc_auc"], 2e-4),
        ("CORE_PR_A", "ModelA_Macro_PR_AUC", 0.3882, res_a_u05["macro_pr_auc"], 2e-4),
        ("CORE_F1U05_A", "ModelA_Macro_F1_0.50", 0.1930, res_a_u05["macro_f1"], 2e-4),
        ("CORE_SPECU05_A", "ModelA_Macro_Spec_0.50", 0.9381, res_a_u05["macro_specificity"], 2e-4),
        ("CORE_F1DEV_A", "ModelA_Macro_F1_DevOpt", 0.4414, res_a_dev["macro_f1"], 2e-4),
        ("CORE_ECE_A", "ModelA_Macro_ECE", 0.0384, res_a_u05["macro_ece"], 2e-4),
        ("CORE_BRIER_A", "ModelA_Macro_Brier", 0.1451, res_a_u05["macro_brier"], 2e-4),
        ("CORE_AUC_B", "ModelB_Macro_ROC_AUC", 0.7055, res_b_u05["macro_roc_auc"], 2e-4),
        ("CORE_PR_B", "ModelB_Macro_PR_AUC", 0.3839, res_b_u05["macro_pr_auc"], 2e-4),
        ("CORE_F1U05_B", "ModelB_Macro_F1_0.50", 0.1865, res_b_u05["macro_f1"], 2e-4),
        ("CORE_SPECU05_B", "ModelB_Macro_Spec_0.50", 0.9522, res_b_u05["macro_specificity"], 2e-4),
        ("CORE_F1DEV_B", "ModelB_Macro_F1_DevOpt_ModelB", 0.4410, res_b_dev["macro_f1"], 2e-4),
        ("CORE_ECE_B", "ModelB_Macro_ECE", 0.0316, res_b_u05["macro_ece"], 2e-4),
        ("CORE_BRIER_B", "ModelB_Macro_Brier", 0.1444, res_b_u05["macro_brier"], 2e-4),
    ]
    for tid, mname, exp, obs, tol in metric_checks_core:
        diff = abs(obs - exp)
        log_check(tid, "CoreMetrics", "CoreTest_N2002", mname, exp, round(obs, 6), diff, tol, diff <= tol)

    # 3. FGSM Attack Gradient & Output Equivalence (first 64 samples vs Stage 2B FGSM manifest)
    print("\n[3/4] Verifying deterministic FGSM sample equivalence (first 64 samples vs Stage 2B)...")
    df_2b_fgsm = pd.read_csv(STAGE_2B_FGSM_MANIFEST).iloc[:64]
    fgsm_paths = df_test["Path"].iloc[:64].tolist()
    fgsm_labels = test_labels[:64]

    la_fgsm, pa_fgsm = run_fgsm_subset(model_a, fgsm_paths, fgsm_labels, batch_size=32)
    lb_fgsm, pb_fgsm = run_fgsm_subset(model_b, fgsm_paths, fgsm_labels, batch_size=32)

    ref_pa_fgsm = df_2b_fgsm[[f"model_a_{c}_prob" for c in CLASSES]].values
    ref_pb_fgsm = df_2b_fgsm[[f"model_b_{c}_prob" for c in CLASSES]].values

    diff_fgsm_a = float(np.max(np.abs(pa_fgsm - ref_pa_fgsm)))
    diff_fgsm_b = float(np.max(np.abs(pb_fgsm - ref_pb_fgsm)))
    log_check("FGSM_PROB_A", "AttackGradientEquiv", "CoreTest_First64", "ModelA_FGSM_max_abs_prob_diff", 0.0, diff_fgsm_a, diff_fgsm_a, 1e-4, diff_fgsm_a < 1e-4, "Verifies true-logit input gradient equivalence")
    log_check("FGSM_PROB_B", "AttackGradientEquiv", "CoreTest_First64", "ModelB_FGSM_max_abs_prob_diff", 0.0, diff_fgsm_b, diff_fgsm_b, 1e-4, diff_fgsm_b < 1e-4, "Verifies true-logit input gradient equivalence")

    # 4. CheXpert Expert Validation (N=202) Equivalence vs Stage 2E Manifest
    print("\n[4/4] Verifying CheXpert Expert Validation (N=202) equivalence vs Stage 2E...")
    df_valid_raw = pd.read_csv(EXPERT_VALID_CSV)
    df_valid = df_valid_raw[df_valid_raw["Frontal/Lateral"] == "Frontal"].copy().reset_index(drop=True)
    df_2e = pd.read_csv(STAGE_2E_EXPERT_MANIFEST)
    assert len(df_valid) == 202 and len(df_2e) == 202
    assert (df_valid["Path"].values == df_2e["Path"].values).all(), "Expert path alignment mismatch!"

    valid_paths = df_valid["Path"].tolist()
    valid_labels = df_valid[CLASSES].values.astype(np.float32)

    _, pa_val = predict_logits_and_probs(model_a, valid_paths, batch_size=32)
    _, pb_val = predict_logits_and_probs(model_b, valid_paths, batch_size=32)

    ref_pa_val = df_2e[[f"base_seed42_prob_{c}" for c in CLASSES]].values
    ref_pb_val = df_2e[[f"fastat_seed42_prob_{c}" for c in CLASSES]].values

    diff_val_a = float(np.max(np.abs(pa_val - ref_pa_val)))
    diff_val_b = float(np.max(np.abs(pb_val - ref_pb_val)))
    log_check("EXPERT_PROB_A", "SampleProbs", "ExpertVal_N202", "ModelA_max_abs_prob_diff", 0.0, diff_val_a, diff_val_a, 1e-4, diff_val_a < 1e-4, "Stage 2E manifest rounded to 5 decimals")
    log_check("EXPERT_PROB_B", "SampleProbs", "ExpertVal_N202", "ModelB_max_abs_prob_diff", 0.0, diff_val_b, diff_val_b, 1e-4, diff_val_b < 1e-4, "Stage 2E manifest rounded to 5 decimals")

    eval_a_val_u05 = evaluate_predictions(pa_val, valid_labels, UNIV_05_THRESHOLDS)
    eval_a_val_dev = evaluate_predictions(pa_val, valid_labels, STAGE2C_THRESHOLDS["ModelA"])
    eval_b_val_u05 = evaluate_predictions(pb_val, valid_labels, UNIV_05_THRESHOLDS)
    eval_b_val_dev = evaluate_predictions(pb_val, valid_labels, STAGE2C_THRESHOLDS["ModelB"])

    metric_checks_val = [
        ("EXPERT_AUC_A", "ModelA_Macro_ROC_AUC", 0.770610, eval_a_val_u05["macro_roc_auc"], 2e-4),
        ("EXPERT_F1U05_A", "ModelA_Macro_F1_0.50", 0.173633, eval_a_val_u05["macro_f1"], 2e-4),
        ("EXPERT_F1DEV_A", "ModelA_Macro_F1_DevOpt", 0.563269, eval_a_val_dev["macro_f1"], 2e-4),
        ("EXPERT_AUC_B", "ModelB_Macro_ROC_AUC", 0.777638, eval_b_val_u05["macro_roc_auc"], 2e-4),
        ("EXPERT_F1U05_B", "ModelB_Macro_F1_0.50", 0.171974, eval_b_val_u05["macro_f1"], 2e-4),
        ("EXPERT_F1DEV_B", "ModelB_Macro_F1_DevOpt", 0.577431, eval_b_val_dev["macro_f1"], 2e-4),
    ]
    for tid, mname, exp, obs, tol in metric_checks_val:
        diff = abs(obs - exp)
        log_check(tid, "ExpertMetrics", "ExpertVal_N202", mname, exp, round(obs, 6), diff, tol, diff <= tol)

    out_csv = os.path.join(STAGE_3A_CORR_DIR, "BASELINE_EQUIVALENCE_TESTS.csv")
    df_out = pd.DataFrame(records)
    df_out.to_csv(out_csv, index=False)

    n_fail = int((df_out["status"] != "PASS").sum())
    print("\n" + "=" * 80)
    print(f"BASELINE EQUIVALENCE GATE SUMMARY: {len(df_out) - n_fail}/{len(df_out)} PASSED in {time.perf_counter() - t0:.1f}s")
    print(f"Saved: {out_csv}")
    print("=" * 80)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
