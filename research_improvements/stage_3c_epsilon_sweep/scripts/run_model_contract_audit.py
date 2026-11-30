#!/usr/bin/env python3
"""
FARMUR-CXR Stage 3C — Non-Bypassable Model Contract & Negative Regression Suite
================================================================================
Executes:
  - 6 mandatory negative regression tests verifying `validate_model_contract`,
    `validated_bce_with_logits`, `validated_logits_to_probs`, and `detect_double_sigmoid_probs`
    reject every known architectural, loss, inference, or freezing defect.
  - 5 valid Seed 42 model audits (Models A-E) using `load_verified_stage_model(..., verify_save_reload=True)`,
    including historical Stage 2B Core Test and Stage 2E Expert Validation manifest equivalence
    checks for Model A and Model B.

Outputs:
  - research_improvements/stage_3c_epsilon_sweep/MODEL_CONTRACT_AUDIT.csv
  - research_improvements/stage_3c_epsilon_sweep/manifests/model_contract_audit_details.json
"""

import os
import sys
import json
import time
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras

STAGE_3A_CORR_SCRIPTS = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_3a_corrected/scripts"
if STAGE_3A_CORR_SCRIPTS not in sys.path:
    sys.path.insert(0, STAGE_3A_CORR_SCRIPTS)

from model_utils import (
    MODEL_B0_PATH,
    CORE_TEST_CSV,
    CLASSES,
    LABEL_COLS,
    MODEL_SPECS,
    UNFROZEN_CONV_NAMES,
    load_image_batch,
    build_corrected_model,
    validate_model_contract,
    validated_bce_with_logits,
    validated_logits_to_probs,
    detect_double_sigmoid_probs,
    evaluate_predictions,
    load_verified_stage_model,
)

STAGE_3C_DIR = "research_improvements/stage_3c_epsilon_sweep"
MANIFESTS_DIR = os.path.join(STAGE_3C_DIR, "manifests")


def main() -> int:
    os.makedirs(STAGE_3C_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)
    np.random.seed(42)
    tf.random.set_seed(42)

    df_probe = pd.read_csv(CORE_TEST_CSV).iloc[:16]
    x_probe = load_image_batch(df_probe["Path"].tolist())
    y_probe = df_probe[LABEL_COLS].values.astype(np.float32)

    records: List[Dict[str, Any]] = []

    def add_record(
        check_id: str,
        check_type: str,
        subject: str,
        expected: str,
        observed: str,
        passed: bool,
        details: Dict[str, Any] = None,
    ) -> None:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {check_id} ({check_type}) | {subject} | {observed}")
        row = {
            "check_id": check_id,
            "check_type": check_type,
            "subject": subject,
            "expected": expected,
            "observed": observed,
            "status": status,
        }
        if details:
            for k, v in details.items():
                if isinstance(v, (list, dict)):
                    row[k] = json.dumps(v)
                else:
                    row[k] = v
        records.append(row)

    print("=" * 80)
    print("FARMUR-CXR STAGE 3C: MANDATORY MODEL CONTRACT & NEGATIVE REGRESSION AUDIT")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Part 1: 6 Mandatory Negative Regression Tests
    # ------------------------------------------------------------------
    # NEG-01: Raw FARMUR_CXR_B0.keras (sigmoid final layer) must be rejected
    try:
        raw_b0 = keras.models.load_model(MODEL_B0_PATH, compile=False)
        validate_model_contract(
            model=raw_b0,
            x_probe=x_probe,
            y_probe=y_probe,
            stage_label="NEG-01_raw_b0",
            allowed_trainable_names=["dense"],
        )
        add_record("NEG-01", "negative_regression", "Raw FARMUR_CXR_B0.keras (sigmoid dense)",
                   "Reject with ValueError", "Accepted unexpectedly", False)
    except ValueError as exc:
        add_record("NEG-01", "negative_regression", "Raw FARMUR_CXR_B0.keras (sigmoid dense)",
                   "Reject with ValueError", f"Rejected cleanly: {exc}", True)

    # Build one valid base linear model to mutate for negative tests
    valid_c, _, _, _ = load_verified_stage_model("ModelC", stage_label="NEG_BASE", x_probe=x_probe, y_probe=y_probe)
    logits_valid_c = valid_c(tf.constant(x_probe, dtype=tf.float32), training=False).numpy()

    # NEG-02: Intermediate non-linear layer between GAP and Dense(5, activation=None) must be rejected
    try:
        gap_out = valid_c.get_layer("global_average_pooling2d").output
        hidden = keras.layers.Dense(16, activation="relu", name="sneaky_hidden_relu")(gap_out)
        out_lin = keras.layers.Dense(5, activation=None, name="linear_head_mutated")(hidden)
        bad_inter = keras.models.Model(inputs=valid_c.input, outputs=out_lin, name="NEG02_intermediate")
        for lyr in bad_inter.layers:
            lyr.trainable = lyr.name in ("sneaky_hidden_relu", "linear_head_mutated")
        validate_model_contract(
            model=bad_inter,
            x_probe=x_probe,
            y_probe=y_probe,
            stage_label="NEG-02_intermediate_layer",
            allowed_trainable_names=["sneaky_hidden_relu", "linear_head_mutated"],
        )
        add_record("NEG-02", "negative_regression", "Intermediate Dense layer between GAP and output",
                   "Reject with ValueError", "Accepted unexpectedly", False)
    except ValueError as exc:
        add_record("NEG-02", "negative_regression", "Intermediate Dense layer between GAP and output",
                   "Reject with ValueError", f"Rejected cleanly: {exc}", True)

    # NEG-03: Passing sigmoid probabilities into validated_bce_with_logits must raise error
    try:
        probs_as_logits = tf.nn.sigmoid(tf.constant(logits_valid_c, dtype=tf.float32))
        _ = validated_bce_with_logits(
            labels=tf.constant(y_probe, dtype=tf.float32),
            logits=probs_as_logits,
            model=valid_c,
        )
        add_record("NEG-03", "negative_regression", "Probabilities passed as logits to validated_bce_with_logits",
                   "Reject with tf.errors.InvalidArgumentError/ValueError", "Accepted unexpectedly", False)
    except (tf.errors.InvalidArgumentError, ValueError) as exc:
        add_record("NEG-03", "negative_regression", "Probabilities passed as logits to validated_bce_with_logits",
                   "Reject with tf.errors.InvalidArgumentError/ValueError", f"Rejected cleanly: {type(exc).__name__}", True)

    # NEG-04: Double-sigmoid transformation must be rejected
    try:
        single_p = validated_logits_to_probs(logits_valid_c, model=valid_c)
        double_p = 1.0 / (1.0 + np.exp(-np.clip(single_p, -60.0, 60.0)))
        detect_double_sigmoid_probs(double_p, raw_logits=logits_valid_c)
        add_record("NEG-04", "negative_regression", "Double-sigmoid compressed probabilities",
                   "Reject with ValueError", "Accepted unexpectedly", False)
    except ValueError as exc:
        add_record("NEG-04", "negative_regression", "Double-sigmoid compressed probabilities",
                   "Reject with ValueError", f"Rejected cleanly: {exc}", True)

    # NEG-05: Unexpected trainable backbone layer must be rejected
    try:
        mut_conv, _, _ = build_corrected_model(
            unfreeze_backbone=True,
            full_weights_ckpt=MODEL_SPECS["ModelC"]["full_weights_ckpt"],
            model_name="NEG05_extra_conv",
            x_probe=x_probe,
            y_probe=y_probe,
        )
        mut_conv.get_layer("conv5_block14_2_conv").trainable = True
        validate_model_contract(
            model=mut_conv,
            x_probe=x_probe,
            y_probe=y_probe,
            stage_label="NEG-05_extra_conv",
            allowed_trainable_names=list(UNFROZEN_CONV_NAMES) + ["linear_head"],
        )
        add_record("NEG-05", "negative_regression", "Unexpected trainable backbone conv5_block14_2_conv",
                   "Reject with ValueError", "Accepted unexpectedly", False)
    except ValueError as exc:
        add_record("NEG-05", "negative_regression", "Unexpected trainable backbone conv5_block14_2_conv",
                   "Reject with ValueError", f"Rejected cleanly: {exc}", True)

    # NEG-06: Unfrozen BatchNormalization layer must be rejected
    try:
        mut_bn, _, _ = build_corrected_model(
            unfreeze_backbone=True,
            full_weights_ckpt=MODEL_SPECS["ModelC"]["full_weights_ckpt"],
            model_name="NEG06_unfrozen_bn",
            x_probe=x_probe,
            y_probe=y_probe,
        )
        mut_bn.get_layer("conv5_block16_1_bn").trainable = True
        validate_model_contract(
            model=mut_bn,
            x_probe=x_probe,
            y_probe=y_probe,
            stage_label="NEG-06_unfrozen_bn",
            allowed_trainable_names=list(UNFROZEN_CONV_NAMES) + ["linear_head"],
        )
        add_record("NEG-06", "negative_regression", "Unfrozen BatchNormalization layer conv5_block16_1_bn",
                   "Reject with ValueError", "Accepted unexpectedly", False)
    except ValueError as exc:
        add_record("NEG-06", "negative_regression", "Unfrozen BatchNormalization layer conv5_block16_1_bn",
                   "Reject with ValueError", f"Rejected cleanly: {exc}", True)

    # ------------------------------------------------------------------
    # Part 2: Verify All 5 Active Seed 42 Models A-E
    # ------------------------------------------------------------------
    valid_audits: Dict[str, Any] = {}
    for m_id in ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"]:
        t0 = time.perf_counter()
        try:
            model, conv_vars, head_vars, audit = load_verified_stage_model(
                model_id=m_id,
                stage_label="Stage3C_ContractAudit",
                x_probe=x_probe,
                y_probe=y_probe,
                verify_save_reload=True,
            )
            audit["load_and_audit_sec"] = round(time.perf_counter() - t0, 3)
            # Confirm validated_bce_with_logits & validated_logits_to_probs succeed cleanly
            lg = model(tf.constant(x_probe, dtype=tf.float32), training=False)
            _ = tf.reduce_mean(validated_bce_with_logits(tf.constant(y_probe, dtype=tf.float32), lg, model=model)).numpy()
            probs = validated_logits_to_probs(lg.numpy(), model=model)
            _ = evaluate_predictions(probs, y_probe, [0.5] * 5, raw_logits=lg.numpy())

            obs = (
                f"params={audit['n_trainable_params']}, BN={audit['n_frozen_bn_layers']}(d={audit['max_bn_delta']}), "
                f"logits=[{audit['logit_min']:.3f},{audit['logit_max']:.3f}], "
                f"reload_d={audit['reload_max_diff']:.2e}"
            )
            if audit["stage2b_max_prob_diff"] is not None:
                obs += f", 2B_d={audit['stage2b_max_prob_diff']:.2e}, 2E_d={audit['stage2e_max_prob_diff']:.2e}"
            valid_audits[m_id] = audit
            add_record(f"POS-{m_id}", "valid_model_audit", f"{m_id}: {MODEL_SPECS[m_id]['display_name']}",
                       "Contract PASS + reload<=1e-6 + 2B/2E alignment", obs, True, details=audit)
        except Exception as exc:
            add_record(f"POS-{m_id}", "valid_model_audit", f"{m_id}",
                       "Contract PASS", f"FAILED: {exc}", False)

    df_audit = pd.DataFrame(records)
    audit_csv = os.path.join(STAGE_3C_DIR, "MODEL_CONTRACT_AUDIT.csv")
    df_audit.to_csv(audit_csv, index=False)

    details_json = os.path.join(MANIFESTS_DIR, "model_contract_audit_details.json")
    with open(details_json, "w") as f:
        json.dump({"negative_and_positive_checks": records, "model_audits": valid_audits}, f, indent=2)

    n_pass = int((df_audit["status"] == "PASS").sum())
    n_total = len(df_audit)
    print("\n" + "=" * 80)
    print(f"AUDIT SUMMARY: {n_pass}/{n_total} PASSED | Saved -> {audit_csv}")
    print("=" * 80)
    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
