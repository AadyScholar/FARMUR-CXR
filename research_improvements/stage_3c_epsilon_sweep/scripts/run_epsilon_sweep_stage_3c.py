#!/usr/bin/env python3
"""
FARMUR-CXR Stage 3C — Five-Model Full-Precision Adversarial Epsilon Sweep
==========================================================================
Evaluates the five existing verified Seed 42 models (Models A-E) on the
500-image, 166-patient matched subset (`data/splits/b3_core_subset_500.csv`)
across:
  - eps = 0      (CLEAN)
  - eps = 1/255  (FGSM, PGD-10 with alpha = eps/4)
  - eps = 2/255  (FGSM, PGD-10 with alpha = eps/4)
  - eps = 4/255  (FGSM, PGD-10 with alpha = eps/4)

Requires `MODEL_CONTRACT_AUDIT.csv` (11/11 PASS) and enforces
`load_verified_stage_model`, `validated_bce_with_logits`, and
`validated_logits_to_probs`. Stores all logits and probabilities at unrounded
float64 precision. Supports per-model resumable caching via `--skip-existing`.

Outputs (under research_improvements/stage_3c_epsilon_sweep/):
  - EPSILON_SWEEP_RESULTS.csv
  - EPSILON_SWEEP_PER_CLASS.csv
  - EPSILON_SWEEP_SUBGROUPS.csv
  - manifests/epsilon_sweep_predictions_stage3c.csv
  - manifests/stage3b_parity_audit.json
"""

import os
import gc
import sys
import json
import time
import resource
import argparse
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras
from sklearn.metrics import roc_auc_score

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
AUDIT_CSV = os.path.join(STAGE_3C_DIR, "MODEL_CONTRACT_AUDIT.csv")
STAGE_3B_ADV_MANIFEST = "research_improvements/stage_3b/manifests/adversarial_subset_predictions_stage3b.csv"

MODEL_ORDER = ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"]
EPS_SPECS = [
    ("0", 0.0, "eps0"),
    ("1/255", 1.0 / 255.0, "eps1_255"),
    ("2/255", 2.0 / 255.0, "eps2_255"),
    ("4/255", 4.0 / 255.0, "eps4_255"),
]


def get_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 2)


def compute_class_ece(p_c: np.ndarray, y_c: np.ndarray, n_bins: int = 10) -> float:
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece_c = 0.0
    for b in range(n_bins):
        lo, hi = bin_boundaries[b], bin_boundaries[b + 1]
        in_bin = (p_c >= lo) & (p_c <= hi) if b == n_bins - 1 else (p_c >= lo) & (p_c < hi)
        prop = float(np.mean(in_bin))
        if prop > 0.0:
            ece_c += abs(float(np.mean(y_c[in_bin])) - float(np.mean(p_c[in_bin]))) * prop
    return float(ece_c)


def make_compiled_attack_fns(model: keras.Model):
    @tf.function
    def fgsm_step(x, y, eps_tf):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x)
            lg = model(x, training=False)
            loss_c = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        grad = tape.gradient(loss_c, x)
        x_adv = tf.clip_by_value(x + eps_tf * tf.sign(grad), x - eps_tf, x + eps_tf)
        x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)
        lg_adv = model(x_adv, training=False)
        linf = tf.reduce_max(tf.abs(x_adv - x))
        return lg_adv, linf, tf.reduce_min(x_adv), tf.reduce_max(x_adv)

    @tf.function
    def pgd_iter(x_adv, x_orig, y, eps_tf, alpha_tf):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(x_adv)
            lg = model(x_adv, training=False)
            loss = tf.reduce_mean(validated_bce_with_logits(labels=y, logits=lg, model=model))
        grad = tape.gradient(loss, x_adv)
        x_next = x_adv + alpha_tf * tf.sign(grad)
        x_next = tf.clip_by_value(x_next, x_orig - eps_tf, x_orig + eps_tf)
        x_next = tf.clip_by_value(x_next, 0.0, 1.0)
        return x_next

    return fgsm_step, pgd_iter


def preload_subset_batches(df_sub: pd.DataFrame, batch_size: int = 16) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    paths = df_sub["Path"].tolist()
    y_true = df_sub[LABEL_COLS].values.astype(np.float32)
    n = len(paths)
    batches = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = load_image_batch(paths[s:e])
        yb = y_true[s:e]
        batches.append((s, e, xb, yb))
    return batches


def run_model_sweep(
    model_id: str,
    batches: List[Tuple[int, int, np.ndarray, np.ndarray]],
    y_true: np.ndarray,
) -> Dict[str, Any]:
    t_model_start = time.perf_counter()
    model, _, _, audit = load_verified_stage_model(model_id=model_id, stage_label="Stage3C_Sweep")
    fgsm_step, pgd_iter = make_compiled_attack_fns(model)

    payload: Dict[str, Any] = {
        "model_id": np.array([model_id]),
        "checkpoint_sha256": np.array([audit["checkpoint_sha256"]]),
    }

    # 1. eps = 0 (CLEAN)
    t_c0 = time.perf_counter()
    clean_logits_list = []
    for _, _, xb_np, _ in batches:
        xb = tf.constant(xb_np, dtype=tf.float32)
        lg = model(xb, training=False).numpy().astype(np.float64)
        clean_logits_list.append(lg)
    clean_logits = np.concatenate(clean_logits_list, axis=0)
    clean_probs = validated_logits_to_probs(clean_logits, model=model)
    clean_loss = float(tf.reduce_mean(
        validated_bce_with_logits(labels=y_true, logits=clean_logits.astype(np.float32), model=model)
    ).numpy())
    clean_auc = float(np.mean([roc_auc_score(y_true[:, c], clean_probs[:, c]) for c in range(len(CLASSES))]))
    t_clean = time.perf_counter() - t_c0

    payload["clean_eps0_logits"] = clean_logits
    payload["clean_eps0_loss"] = np.array([clean_loss], dtype=np.float64)
    payload["clean_eps0_sec"] = np.array([t_clean], dtype=np.float64)
    print(f"  [{model_id}] eps=0 CLEAN | loss={clean_loss:.6f} | AUC={clean_auc:.6f} | {t_clean:.1f}s")

    # 2. Non-zero epsilons: 1/255, 2/255, 4/255
    for eps_str, eps_val, eps_tag in EPS_SPECS[1:]:
        t_e0 = time.perf_counter()
        eps_tf = tf.constant(eps_val, dtype=tf.float32)
        alpha_tf = tf.constant(eps_val / 4.0, dtype=tf.float32)

        fgsm_logits_list, pgd_logits_list = [], []
        max_fgsm_linf, max_pgd_linf = 0.0, 0.0
        min_pix, max_pix = 1.0, 0.0

        for s, e, xb_np, yb_np in batches:
            xb = tf.constant(xb_np, dtype=tf.float32)
            yb = tf.constant(yb_np, dtype=tf.float32)
            nb_np = np.stack([
                np.random.RandomState(42000 + i).uniform(-eps_val, eps_val, size=(224, 224, 3)).astype(np.float32)
                for i in range(s, e)
            ], axis=0)
            nb = tf.constant(nb_np, dtype=tf.float32)

            lg_f, f_linf, f_min, f_max = fgsm_step(xb, yb, eps_tf)
            fgsm_logits_list.append(lg_f.numpy().astype(np.float64))
            max_fgsm_linf = max(max_fgsm_linf, float(f_linf.numpy()))
            min_pix = min(min_pix, float(f_min.numpy()))
            max_pix = max(max_pix, float(f_max.numpy()))

            x_pgd = tf.clip_by_value(xb + nb, 0.0, 1.0)
            for _ in range(10):
                x_pgd = pgd_iter(x_pgd, xb, yb, eps_tf, alpha_tf)
            lg_p = model(x_pgd, training=False).numpy().astype(np.float64)
            pgd_logits_list.append(lg_p)

            p_linf = float(tf.reduce_max(tf.abs(x_pgd - xb)).numpy())
            max_pgd_linf = max(max_pgd_linf, p_linf)
            min_pix = min(min_pix, float(tf.reduce_min(x_pgd).numpy()))
            max_pix = max(max_pix, float(tf.reduce_max(x_pgd).numpy()))

        assert max_fgsm_linf <= eps_val + 1e-6, f"FGSM L_inf violation at {eps_str}: {max_fgsm_linf}"
        assert max_pgd_linf <= eps_val + 1e-6, f"PGD10 L_inf violation at {eps_str}: {max_pgd_linf}"
        assert min_pix >= 0.0 and max_pix <= 1.0, f"Pixel range violation [{min_pix}, {max_pix}]"

        fgsm_logits = np.concatenate(fgsm_logits_list, axis=0)
        pgd_logits = np.concatenate(pgd_logits_list, axis=0)
        fgsm_probs = validated_logits_to_probs(fgsm_logits, model=model)
        pgd_probs = validated_logits_to_probs(pgd_logits, model=model)

        fgsm_loss = float(tf.reduce_mean(
            validated_bce_with_logits(labels=y_true, logits=fgsm_logits.astype(np.float32), model=model)
        ).numpy())
        pgd_loss = float(tf.reduce_mean(
            validated_bce_with_logits(labels=y_true, logits=pgd_logits.astype(np.float32), model=model)
        ).numpy())

        assert fgsm_loss > clean_loss, f"FGSM loss ({fgsm_loss}) <= clean loss ({clean_loss}) at {eps_str}"
        assert pgd_loss > clean_loss, f"PGD10 loss ({pgd_loss}) <= clean loss ({clean_loss}) at {eps_str}"

        fgsm_auc = float(np.mean([roc_auc_score(y_true[:, c], fgsm_probs[:, c]) for c in range(len(CLASSES))]))
        pgd_auc = float(np.mean([roc_auc_score(y_true[:, c], pgd_probs[:, c]) for c in range(len(CLASSES))]))
        t_eps = time.perf_counter() - t_e0

        payload[f"fgsm_{eps_tag}_logits"] = fgsm_logits
        payload[f"pgd10_{eps_tag}_logits"] = pgd_logits
        payload[f"fgsm_{eps_tag}_loss"] = np.array([fgsm_loss], dtype=np.float64)
        payload[f"pgd10_{eps_tag}_loss"] = np.array([pgd_loss], dtype=np.float64)
        payload[f"fgsm_{eps_tag}_linf"] = np.array([max_fgsm_linf], dtype=np.float64)
        payload[f"pgd10_{eps_tag}_linf"] = np.array([max_pgd_linf], dtype=np.float64)
        payload[f"{eps_tag}_sec"] = np.array([t_eps], dtype=np.float64)

        print(
            f"  [{model_id}] eps={eps_str:5s} | FGSM loss={fgsm_loss:.6f} AUC={fgsm_auc:.6f} | "
            f"PGD10 loss={pgd_loss:.6f} AUC={pgd_auc:.6f} | {t_eps:.1f}s | RSS={get_rss_mb():.1f}MB"
        )

    payload["total_model_sec"] = np.array([time.perf_counter() - t_model_start], dtype=np.float64)

    del model, fgsm_step, pgd_iter
    keras.backend.clear_session()
    gc.collect()
    return payload


def aggregate_results(df_sub: pd.DataFrame, thresholds_dev: Dict[str, List[float]]) -> None:
    y_true = df_sub[LABEL_COLS].values.astype(np.float32)
    df_3b = pd.read_csv(STAGE_3B_ADV_MANIFEST)

    summary_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    subgroup_rows: List[Dict[str, Any]] = []
    new_cols: Dict[str, np.ndarray] = {}
    parity_audit: Dict[str, Any] = {"models": {}, "all_passed": True}

    cond_defs = [
        ("CLEAN", "0", 0.0, "eps0", "clean_eps0"),
        ("FGSM", "1/255", 1.0 / 255.0, "eps1_255", "fgsm_eps1_255"),
        ("PGD10", "1/255", 1.0 / 255.0, "eps1_255", "pgd10_eps1_255"),
        ("FGSM", "2/255", 2.0 / 255.0, "eps2_255", "fgsm_eps2_255"),
        ("PGD10", "2/255", 2.0 / 255.0, "eps2_255", "pgd10_eps2_255"),
        ("FGSM", "4/255", 4.0 / 255.0, "eps4_255", "fgsm_eps4_255"),
        ("PGD10", "4/255", 4.0 / 255.0, "eps4_255", "pgd10_eps4_255"),
    ]

    for m_id in MODEL_ORDER:
        cache_path = os.path.join(MANIFESTS_DIR, f"sweep_cache_{m_id}.npz")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Missing cache file: {cache_path}")
        c_data = np.load(cache_path)
        m_name = MODEL_SPECS[m_id]["display_name"]
        th_dev = thresholds_dev[m_id]

        lg_clean = c_data["clean_eps0_logits"].astype(np.float64)
        pr_clean = validated_logits_to_probs(lg_clean)
        clean_loss = float(c_data["clean_eps0_loss"][0])
        pred_clean_bin = (pr_clean >= th_dev).astype(int)

        # Full 500-image parity audit against Stage 3B (eps=0 CLEAN and eps=4/255 FGSM & PGD10)
        lg_fgsm4 = c_data["fgsm_eps4_255_logits"].astype(np.float64)
        pr_fgsm4 = validated_logits_to_probs(lg_fgsm4)
        lg_pgd4 = c_data["pgd10_eps4_255_logits"].astype(np.float64)
        pr_pgd4 = validated_logits_to_probs(lg_pgd4)

        m_parity = {}
        for cond_key, lg_arr, pr_arr in [
            ("clean", lg_clean, pr_clean),
            ("fgsm", lg_fgsm4, pr_fgsm4),
            ("pgd10", lg_pgd4, pr_pgd4),
        ]:
            ref_lg = np.column_stack([df_3b[f"{m_id}_{cond_key}_logit_{c}"].values for c in CLASSES]).astype(np.float64)
            ref_pr = np.column_stack([df_3b[f"{m_id}_{cond_key}_prob_{c}"].values for c in CLASSES]).astype(np.float64)
            d_lg = float(np.max(np.abs(lg_arr - ref_lg)))
            d_pr = float(np.max(np.abs(pr_arr - ref_pr)))
            ok_p = (d_pr <= 1e-5) and (d_lg <= 1e-4)
            if not ok_p:
                parity_audit["all_passed"] = False
            m_parity[cond_key] = {"max_logit_diff": d_lg, "max_prob_diff": d_pr, "passed": ok_p}
        parity_audit["models"][m_id] = m_parity

        for atk_type, eps_str, eps_val, eps_tag, cache_prefix in cond_defs:
            lg = c_data[f"{cache_prefix}_logits"].astype(np.float64)
            pr = validated_logits_to_probs(lg)
            loss_val = float(c_data[f"{cache_prefix}_loss"][0])
            linf_val = 0.0 if atk_type == "CLEAN" else float(c_data[f"{cache_prefix}_linf"][0])
            cond_label = f"{atk_type}@{eps_tag}"

            pred_bin = (pr >= th_dev).astype(int)
            tp_fn = int(np.sum((pred_clean_bin == 1) & (pred_bin == 0) & (y_true == 1))) if atk_type != "CLEAN" else 0
            tn_fp = int(np.sum((pred_clean_bin == 0) & (pred_bin == 1) & (y_true == 0))) if atk_type != "CLEAN" else 0

            ev_dev = evaluate_predictions(pr, y_true, th_dev, raw_logits=lg)
            ev_u05 = evaluate_predictions(pr, y_true, UNIV_05_THRESHOLDS, raw_logits=lg)

            summary_rows.append({
                "model_id": m_id,
                "model_name": m_name,
                "condition": cond_label,
                "attack_type": atk_type,
                "epsilon_str": eps_str,
                "epsilon_float": eps_val,
                "epsilon_tag": eps_tag,
                "bce_loss": loss_val,
                "delta_loss_vs_clean": loss_val - clean_loss,
                "macro_roc_auc": ev_dev["macro_roc_auc"],
                "macro_pr_auc": ev_dev["macro_pr_auc"],
                "macro_f1_univ05": ev_u05["macro_f1"],
                "macro_sensitivity_univ05": ev_u05["macro_sensitivity"],
                "macro_specificity_univ05": ev_u05["macro_specificity"],
                "macro_f1_devopt": ev_dev["macro_f1"],
                "macro_sensitivity_devopt": ev_dev["macro_sensitivity"],
                "macro_specificity_devopt": ev_dev["macro_specificity"],
                "macro_brier": ev_dev["macro_brier"],
                "macro_ece": ev_dev["macro_ece"],
                "tp_to_fn_flips_devopt": tp_fn,
                "tn_to_fp_flips_devopt": tn_fp,
                "max_observed_linf": linf_val,
                "logit_mean": float(np.mean(lg)),
                "logit_std": float(np.std(lg)),
                "logit_min": float(np.min(lg)),
                "logit_max": float(np.max(lg)),
                "prob_min": float(np.min(pr)),
                "prob_max": float(np.max(pr)),
            })

            for c_idx, c_name in enumerate(CLASSES):
                cd = ev_dev["per_class"][c_name]
                cu = ev_u05["per_class"][c_name]
                per_class_rows.append({
                    "model_id": m_id,
                    "model_name": m_name,
                    "condition": cond_label,
                    "attack_type": atk_type,
                    "epsilon_str": eps_str,
                    "epsilon_float": eps_val,
                    "epsilon_tag": eps_tag,
                    "pathology": c_name,
                    "roc_auc": cd["roc_auc"],
                    "pr_auc": cd["pr_auc"],
                    "f1_univ05": cu["f1"],
                    "sensitivity_univ05": cu["sensitivity"],
                    "specificity_univ05": cu["specificity"],
                    "f1_devopt": cd["f1"],
                    "sensitivity_devopt": cd["sensitivity"],
                    "specificity_devopt": cd["specificity"],
                    "brier": cd["brier"],
                    "ece": compute_class_ece(pr[:, c_idx], y_true[:, c_idx]),
                    "threshold_devopt": cd["threshold"],
                })
                new_cols[f"{m_id}_{cache_prefix}_logit_{c_name}"] = lg[:, c_idx]
                new_cols[f"{m_id}_{cache_prefix}_prob_{c_name}"] = pr[:, c_idx]

            for stype, col, vals in [
                ("Sex", "Sex", ["Male", "Female"]),
                ("Age", "age_bin", ["<40", "41-60", "61-75", ">75"]),
            ]:
                for sval in vals:
                    mask = (df_sub[col] == sval).values
                    if np.sum(mask) >= 10:
                        sy = y_true[mask]
                        sub_aucs = [
                            roc_auc_score(sy[:, c], pr[mask, c])
                            for c in range(len(CLASSES)) if len(np.unique(sy[:, c])) > 1
                        ]
                        subgroup_rows.append({
                            "model_id": m_id,
                            "condition": cond_label,
                            "attack_type": atk_type,
                            "epsilon_str": eps_str,
                            "epsilon_tag": eps_tag,
                            "subgroup_type": stype,
                            "subgroup_value": sval,
                            "n_samples": int(np.sum(mask)),
                            "macro_roc_auc": float(np.mean(sub_aucs)),
                        })

    df_summary = pd.DataFrame(summary_rows)
    df_per_class = pd.DataFrame(per_class_rows)
    df_subgroups = pd.DataFrame(subgroup_rows)
    df_manifest = pd.concat([df_sub.reset_index(drop=True), pd.DataFrame(new_cols)], axis=1)

    df_summary.to_csv(os.path.join(STAGE_3C_DIR, "EPSILON_SWEEP_RESULTS.csv"), index=False)
    df_per_class.to_csv(os.path.join(STAGE_3C_DIR, "EPSILON_SWEEP_PER_CLASS.csv"), index=False)
    df_subgroups.to_csv(os.path.join(STAGE_3C_DIR, "EPSILON_SWEEP_SUBGROUPS.csv"), index=False)
    df_manifest.to_csv(os.path.join(MANIFESTS_DIR, "epsilon_sweep_predictions_stage3c.csv"), index=False)

    parity_json = os.path.join(MANIFESTS_DIR, "stage3b_parity_audit.json")
    with open(parity_json, "w") as f:
        json.dump(parity_audit, f, indent=2)

    print("\n" + "=" * 80)
    print("STAGE 3C FULL-PRECISION EPSILON SWEEP SUMMARY (N=500, 166 PATIENTS)")
    print("=" * 80)
    print(df_summary[[
        "model_id", "attack_type", "epsilon_str", "bce_loss", "macro_roc_auc",
        "macro_pr_auc", "macro_f1_devopt", "macro_brier", "macro_ece"
    ]].to_string(index=False))
    print(f"\n[Stage 3B Full-500 Parity Audit] all_passed={parity_audit['all_passed']} -> {parity_json}")
    if not parity_audit["all_passed"]:
        raise RuntimeError(f"Stage 3B 500-image parity check failed! Inspect {parity_json}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3C Five-Model Full-Precision Epsilon Sweep")
    parser.add_argument("--models", nargs="+", default=MODEL_ORDER, choices=MODEL_ORDER)
    parser.add_argument("--run-sweep", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    if not args.run_sweep and not args.aggregate:
        args.run_sweep = True
        args.aggregate = True

    os.makedirs(STAGE_3C_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)
    np.random.seed(42)
    tf.random.set_seed(42)

    if not os.path.exists(AUDIT_CSV):
        raise RuntimeError(f"Missing {AUDIT_CSV}. Run run_model_contract_audit.py first!")
    df_audit = pd.read_csv(AUDIT_CSV)
    if len(df_audit) < 11 or int((df_audit["status"] == "PASS").sum()) != len(df_audit):
        raise RuntimeError(f"Contract audit not 11/11 PASS in {AUDIT_CSV}.")

    df_sub = pd.read_csv(SUBSET_500_CSV)
    y_true = df_sub[LABEL_COLS].values.astype(np.float32)
    with open(STAGE3B_THRESHOLDS_JSON, "r") as f:
        thresholds_dev = json.load(f)["primary_thresholds"]

    if args.run_sweep:
        print("=" * 80)
        print(f"RUNNING STAGE 3C FULL-PRECISION EPSILON SWEEP FOR: {args.models}")
        print("=" * 80)
        batches = preload_subset_batches(df_sub, batch_size=16)
        for m_id in args.models:
            cache_path = os.path.join(MANIFESTS_DIR, f"sweep_cache_{m_id}.npz")
            if args.skip_existing and os.path.exists(cache_path):
                print(f"\n[Skip-Existing] {m_id} cache already exists -> {cache_path}")
                continue
            print(f"\n--- Running {m_id}: {MODEL_SPECS[m_id]['display_name']} ---")
            payload = run_model_sweep(m_id, batches, y_true)
            np.savez_compressed(cache_path, **payload)
            print(f"  [Saved Cache] {cache_path} ({float(payload['total_model_sec'][0]) / 60.0:.2f} min)")

    if args.aggregate:
        aggregate_results(df_sub, thresholds_dev)

    return 0


if __name__ == "__main__":
    sys.exit(main())
