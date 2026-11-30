#!/usr/bin/env python3
"""
FARMUR-CXR Stage 3C — Conditional Confirmatory PGD-20 (3 Restarts) Gate
=======================================================================
Evaluates the predeclared Stage 3C trigger condition on EPSILON_SWEEP_RESULTS.csv:
  At eps = 1/255 or eps = 2/255:
    if (ModelE PGD-10 Macro ROC-AUC) - (ModelC PGD-10 Macro ROC-AUC) >= 0.01:
      Run confirmatory PGD-20 with 3 random restarts (alpha = eps/4, worst-loss
      per image across restarts) on BOTH ModelE and ModelC at qualifying eps(s).

Always writes `manifests/confirmatory_pgd20_gate.json` and
`CONFIRMATORY_PGD20_RESULTS.csv` documenting either the executed PGD-20 results
or `NOT_TRIGGERED` with exact observed ModelE - ModelC PGD-10 ROC-AUC deltas.
"""

import os
import gc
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
    SUBSET_500_CSV,
    CLASSES,
    LABEL_COLS,
    MODEL_SPECS,
    UNIV_05_THRESHOLDS,
    STAGE3B_THRESHOLDS_JSON,
    load_image_batch,
    load_verified_stage_model,
    validated_bce_with_logits,
    validated_logits_to_probs,
    evaluate_predictions,
)

STAGE_3C_DIR = "research_improvements/stage_3c_epsilon_sweep"
MANIFESTS_DIR = os.path.join(STAGE_3C_DIR, "manifests")
SWEEP_CSV = os.path.join(STAGE_3C_DIR, "EPSILON_SWEEP_RESULTS.csv")
SWEEP_MANIFEST = os.path.join(MANIFESTS_DIR, "epsilon_sweep_predictions_stage3c.csv")

TRIGGER_EPS = [
    ("1/255", 1.0 / 255.0, "eps1_255"),
    ("2/255", 2.0 / 255.0, "eps2_255"),
]
DELTA_THRESHOLD = 0.01


def run_pgd20_3restart_at_eps(
    model: keras.Model,
    df_sub: pd.DataFrame,
    eps_val: float,
    batch_size: int = 16,
) -> Dict[str, Any]:
    n_samples = len(df_sub)
    y_true = df_sub[LABEL_COLS].values.astype(np.float32)
    paths = df_sub["Path"].tolist()
    eps_tf = tf.constant(eps_val, dtype=tf.float32)
    alpha_tf = tf.constant(eps_val / 4.0, dtype=tf.float32)

    @tf.function
    def pgd_iter(x_adv, x_orig, y):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            lg = model(x_adv, training=False)
            loss = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha_tf * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - eps_tf, x_orig + eps_tf)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    worst_logits = np.zeros((n_samples, len(CLASSES)), dtype=np.float64)
    worst_losses = np.full(n_samples, -1e9, dtype=np.float64)
    max_linf = 0.0
    min_pix, max_pix = 1.0, 0.0

    for r in range(3):
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            xb = tf.constant(load_image_batch(paths[start:end]), dtype=tf.float32)
            yb = tf.constant(y_true[start:end], dtype=tf.float32)
            noise = np.stack([
                np.random.RandomState(50000 + r * 1000 + i).uniform(-eps_val, eps_val, size=(224, 224, 3)).astype(np.float32)
                for i in range(start, end)
            ], axis=0)
            x_pgd = tf.clip_by_value(xb + tf.constant(noise), 0.0, 1.0)
            for _ in range(20):
                x_pgd = pgd_iter(x_pgd, xb, yb)
            lg_r = model(x_pgd, training=False).numpy().astype(np.float64)
            sample_losses = tf.reduce_mean(
                validated_bce_with_logits(labels=yb, logits=lg_r.astype(np.float32), model=model), axis=1
            ).numpy().astype(np.float64)

            p_linf = float(tf.reduce_max(tf.abs(x_pgd - xb)).numpy())
            max_linf = max(max_linf, p_linf)
            min_pix = min(min_pix, float(tf.reduce_min(x_pgd).numpy()))
            max_pix = max(max_pix, float(tf.reduce_max(x_pgd).numpy()))

            mask = sample_losses > worst_losses[start:end]
            worst_losses[start:end][mask] = sample_losses[mask]
            worst_logits[start:end][mask] = lg_r[mask]

    assert max_linf <= eps_val + 1e-6, f"PGD-20 L_inf violation: {max_linf} > {eps_val}"
    assert min_pix >= 0.0 and max_pix <= 1.0, f"PGD-20 pixel violation: [{min_pix}, {max_pix}]"

    return {
        "pgd20_logits": worst_logits,
        "pgd20_loss": float(np.mean(worst_losses)),
        "max_linf": max_linf,
    }


def main() -> int:
    os.makedirs(STAGE_3C_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)
    np.random.seed(42)
    tf.random.set_seed(42)

    df_sweep = pd.read_csv(SWEEP_CSV)
    gate_checks = []
    qualifying_eps = []

    for eps_str, eps_val, eps_tag in TRIGGER_EPS:
        sub_e = df_sweep[
            (df_sweep["model_id"] == "ModelE")
            & (df_sweep["attack_type"] == "PGD10")
            & (df_sweep["epsilon_tag"] == eps_tag)
        ]
        sub_c = df_sweep[
            (df_sweep["model_id"] == "ModelC")
            & (df_sweep["attack_type"] == "PGD10")
            & (df_sweep["epsilon_tag"] == eps_tag)
        ]
        auc_e = float(sub_e["macro_roc_auc"].iloc[0])
        auc_c = float(sub_c["macro_roc_auc"].iloc[0])
        diff = auc_e - auc_c
        triggered = bool(diff >= DELTA_THRESHOLD)
        gate_checks.append({
            "epsilon_str": eps_str,
            "epsilon_float": eps_val,
            "epsilon_tag": eps_tag,
            "modelE_pgd10_roc_auc": auc_e,
            "modelC_pgd10_roc_auc": auc_c,
            "delta_E_minus_C": diff,
            "threshold": DELTA_THRESHOLD,
            "triggered": triggered,
        })
        if triggered:
            qualifying_eps.append((eps_str, eps_val, eps_tag, diff))

    gate_payload = {
        "rule": "ModelE_pgd10_macro_roc_auc - ModelC_pgd10_macro_roc_auc >= 0.01 at eps in {1/255, 2/255}",
        "checks": gate_checks,
        "any_triggered": bool(len(qualifying_eps) > 0),
        "qualifying_eps_tags": [q[2] for q in qualifying_eps],
    }

    gate_json = os.path.join(MANIFESTS_DIR, "confirmatory_pgd20_gate.json")
    with open(gate_json, "w") as f:
        json.dump(gate_payload, f, indent=2)

    out_csv = os.path.join(STAGE_3C_DIR, "CONFIRMATORY_PGD20_RESULTS.csv")
    if not qualifying_eps:
        print("[Confirmatory PGD-20 Gate] NOT_TRIGGERED at eps=1/255 or 2/255.")
        for chk in gate_checks:
            print(
                f"  eps={chk['epsilon_str']}: ModelE={chk['modelE_pgd10_roc_auc']:.6f}, "
                f"ModelC={chk['modelC_pgd10_roc_auc']:.6f}, diff={chk['delta_E_minus_C']:+.6f} < +{DELTA_THRESHOLD:.2f}"
            )
        pd.DataFrame([
            {
                "status": "NOT_TRIGGERED",
                "epsilon_str": c["epsilon_str"],
                "epsilon_tag": c["epsilon_tag"],
                "modelE_pgd10_roc_auc": c["modelE_pgd10_roc_auc"],
                "modelC_pgd10_roc_auc": c["modelC_pgd10_roc_auc"],
                "delta_E_minus_C": c["delta_E_minus_C"],
                "trigger_threshold": DELTA_THRESHOLD,
                "model_id": "N/A",
                "bce_loss": np.nan,
                "macro_roc_auc": np.nan,
                "macro_pr_auc": np.nan,
                "macro_f1_devopt": np.nan,
                "macro_brier": np.nan,
                "macro_ece": np.nan,
                "max_observed_linf": np.nan,
            }
            for c in gate_checks
        ]).to_csv(out_csv, index=False)
        print(f"[Saved] {gate_json} and {out_csv}")
        return 0

    print(f"[Confirmatory PGD-20 Gate] TRIGGERED for {[q[0] for q in qualifying_eps]}!")
    df_sub = pd.read_csv(SUBSET_500_CSV)
    y_true = df_sub[LABEL_COLS].values.astype(np.float32)
    with open(STAGE3B_THRESHOLDS_JSON, "r") as f:
        thresholds_dev = json.load(f)["primary_thresholds"]

    rows = []
    manifest_cols: Dict[str, np.ndarray] = {}

    for m_id in ["ModelC", "ModelE"]:
        model, _, _, _ = load_verified_stage_model(m_id, stage_label="Stage3C_PGD20")
        th_dev = thresholds_dev[m_id]
        for eps_str, eps_val, eps_tag, diff in qualifying_eps:
            t0 = time.perf_counter()
            res = run_pgd20_3restart_at_eps(model, df_sub, eps_val=eps_val, batch_size=16)
            lg = res["pgd20_logits"]
            pr = validated_logits_to_probs(lg, model=model)
            ev_dev = evaluate_predictions(pr, y_true, th_dev, raw_logits=lg)
            ev_u05 = evaluate_predictions(pr, y_true, UNIV_05_THRESHOLDS, raw_logits=lg)
            elapsed = time.perf_counter() - t0
            print(
                f"  [{m_id} PGD20_3RESTART @ eps={eps_str}] loss={res['pgd20_loss']:.6f}, "
                f"ROC-AUC={ev_dev['macro_roc_auc']:.6f}, {elapsed:.1f}s"
            )
            rows.append({
                "status": "TRIGGERED_EXECUTED",
                "epsilon_str": eps_str,
                "epsilon_tag": eps_tag,
                "modelE_pgd10_roc_auc": next(c["modelE_pgd10_roc_auc"] for c in gate_checks if c["epsilon_tag"] == eps_tag),
                "modelC_pgd10_roc_auc": next(c["modelC_pgd10_roc_auc"] for c in gate_checks if c["epsilon_tag"] == eps_tag),
                "delta_E_minus_C": diff,
                "trigger_threshold": DELTA_THRESHOLD,
                "model_id": m_id,
                "bce_loss": res["pgd20_loss"],
                "macro_roc_auc": ev_dev["macro_roc_auc"],
                "macro_pr_auc": ev_dev["macro_pr_auc"],
                "macro_f1_univ05": ev_u05["macro_f1"],
                "macro_f1_devopt": ev_dev["macro_f1"],
                "macro_brier": ev_dev["macro_brier"],
                "macro_ece": ev_dev["macro_ece"],
                "max_observed_linf": res["max_linf"],
                "elapsed_sec": elapsed,
            })
            for c_idx, c_name in enumerate(CLASSES):
                manifest_cols[f"{m_id}_pgd20_3restart_{eps_tag}_logit_{c_name}"] = lg[:, c_idx]
                manifest_cols[f"{m_id}_pgd20_3restart_{eps_tag}_prob_{c_name}"] = pr[:, c_idx]

        del model
        keras.backend.clear_session()
        gc.collect()

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    df_p20_manifest = pd.concat([df_sub.reset_index(drop=True), pd.DataFrame(manifest_cols)], axis=1)
    p20_manifest_path = os.path.join(MANIFESTS_DIR, "confirmatory_pgd20_predictions_stage3c.csv")
    df_p20_manifest.to_csv(p20_manifest_path, index=False)
    print(f"[Saved] {out_csv} and {p20_manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
