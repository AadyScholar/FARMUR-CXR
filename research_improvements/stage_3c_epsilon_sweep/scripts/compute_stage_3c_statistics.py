#!/usr/bin/env python3
"""
FARMUR-CXR Stage 3C — Patient-Clustered Bootstrap & Paired Patient Randomization Tests
=======================================================================================
Computes inferential statistics strictly from the full-precision Stage 3C prediction
manifest (`manifests/epsilon_sweep_predictions_stage3c.csv`, and confirmatory PGD-20
manifest if triggered):
  1. Patient-Clustered Paired Bootstrap (`B = 1000`, `166` patient clusters, seed 42):
     95% percentile CIs `[ci_95_lower, ci_95_upper]`, `bootstrap_sd`, `ci_excludes_zero`.
     (Never labels bootstrap proportions as Phipson-Smyth permutation p-values.)
  2. Paired Patient-Level Randomization / Permutation Test (`B_perm = 1999`, `166`
     patient clusters, seed 42):
     Independently swaps Model 1 and Model 0 predictions at the patient-cluster level
     with probability 0.5 per patient, preserving intra-patient correlation structure,
     and computes exact two-sided Monte Carlo randomization p-values
     `(1 + sum(|delta_b| >= |delta_obs|)) / (B_perm + 1)` (min `0.0005`).

Pairs across every condition:
  - ModelE vs ModelC
  - ModelE vs ModelD
  - ModelE vs ModelA
  - ModelD vs ModelC
  - ModelC vs ModelA
  - ModelB vs ModelA

Metrics:
  - Macro ROC-AUC
  - Macro PR-AUC
  - Macro F1 (Dev-Opt)
  - BCE Loss
  - Macro Brier

Outputs:
  - research_improvements/stage_3c_epsilon_sweep/EPSILON_SWEEP_STATISTICS.csv
  - research_improvements/stage_3c_epsilon_sweep/manifests/stage3c_statistics_summary.json
"""

import os
import sys
import json
import time
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss

STAGE_3A_CORR_SCRIPTS = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_3a_corrected/scripts"
if STAGE_3A_CORR_SCRIPTS not in sys.path:
    sys.path.insert(0, STAGE_3A_CORR_SCRIPTS)

from model_utils import (
    CLASSES,
    LABEL_COLS,
    STAGE3B_THRESHOLDS_JSON,
    detect_double_sigmoid_probs,
)

STAGE_3C_DIR = "research_improvements/stage_3c_epsilon_sweep"
MANIFESTS_DIR = os.path.join(STAGE_3C_DIR, "manifests")
SWEEP_MANIFEST = os.path.join(MANIFESTS_DIR, "epsilon_sweep_predictions_stage3c.csv")
PGD20_MANIFEST = os.path.join(MANIFESTS_DIR, "confirmatory_pgd20_predictions_stage3c.csv")

PAIRS = [
    ("ModelE", "ModelC", "E_minus_C (Unfrozen PGD-5 vs Unfrozen BCE)"),
    ("ModelE", "ModelD", "E_minus_D (Unfrozen PGD-5 vs Unfrozen Fast-AT)"),
    ("ModelE", "ModelA", "E_minus_A (Unfrozen PGD-5 vs Frozen BCE)"),
    ("ModelD", "ModelC", "D_minus_C (Unfrozen Fast-AT vs Unfrozen BCE)"),
    ("ModelC", "ModelA", "C_minus_A (Unfrozen BCE vs Frozen BCE)"),
    ("ModelB", "ModelA", "B_minus_A (Frozen Fast-AT vs Frozen BCE)"),
]

COND_PREFIXES = [
    ("CLEAN@eps0", "CLEAN", "0", "eps0", "clean_eps0"),
    ("FGSM@eps1_255", "FGSM", "1/255", "eps1_255", "fgsm_eps1_255"),
    ("PGD10@eps1_255", "PGD10", "1/255", "eps1_255", "pgd10_eps1_255"),
    ("FGSM@eps2_255", "FGSM", "2/255", "eps2_255", "fgsm_eps2_255"),
    ("PGD10@eps2_255", "PGD10", "2/255", "eps2_255", "pgd10_eps2_255"),
    ("FGSM@eps4_255", "FGSM", "4/255", "eps4_255", "fgsm_eps4_255"),
    ("PGD10@eps4_255", "PGD10", "4/255", "eps4_255", "pgd10_eps4_255"),
]

N_BOOT = 1000
N_PERM = 1999


def bce_per_sample(y_true: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Exact stable BCE-with-logits per image averaged over 5 classes."""
    z = logits.astype(np.float64)
    per_elem = np.maximum(z, 0.0) - y_true * z + np.log1p(np.exp(-np.abs(z)))
    return np.mean(per_elem, axis=1)


def f1_macro_from_binary(y_true: np.ndarray, bin_preds: np.ndarray) -> float:
    tp = np.sum((y_true == 1) & (bin_preds == 1), axis=0)
    fp = np.sum((y_true == 0) & (bin_preds == 1), axis=0)
    fn = np.sum((y_true == 1) & (bin_preds == 0), axis=0)
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    return float(np.mean(f1s))


def auc_macro_fast(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Vectorized tie-aware Mann-Whitney ROC-AUC matching sklearn.metrics.roc_auc_score."""
    aucs = []
    n_pos = np.sum(y_true == 1, axis=0)
    n_neg = np.sum(y_true == 0, axis=0)
    for c in range(y_true.shape[1]):
        if n_pos[c] == 0 or n_neg[c] == 0:
            aucs.append(0.5)
            continue
        p = probs[:, c]
        y = y_true[:, c]
        order = np.argsort(p, kind="mergesort")
        p_sorted = p[order]
        y_sorted = y[order]
        # Average ties via cumulative grouping
        n = len(p_sorted)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and p_sorted[j] == p_sorted[i]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            ranks[i:j] = avg_rank
            i = j
        sum_pos_ranks = np.sum(ranks[y_sorted == 1])
        auc_c = (sum_pos_ranks - n_pos[c] * (n_pos[c] + 1) / 2.0) / (n_pos[c] * n_neg[c])
        aucs.append(float(auc_c))
    return float(np.mean(aucs))


def pr_auc_macro_fast(y_true: np.ndarray, probs: np.ndarray) -> float:
    aps = []
    for c in range(y_true.shape[1]):
        yc = y_true[:, c]
        pc = probs[:, c]
        if len(np.unique(yc)) < 2:
            aps.append(0.0)
            continue
        desc = np.argsort(-pc, kind="mergesort")
        yc_s = yc[desc]
        tp_cum = np.cumsum(yc_s)
        total_pos = float(tp_cum[-1])
        # Handle identical scores safely using sklearn formula over distinct thresholds
        pc_s = pc[desc]
        distinct = np.r_[np.where(np.diff(pc_s))[0], len(pc_s) - 1]
        tps = tp_cum[distinct]
        fps = (1 + distinct) - tps
        prec = tps / (tps + fps)
        rec = tps / total_pos
        rec_prev = np.r_[0.0, rec[:-1]]
        ap = float(np.sum((rec - rec_prev) * prec))
        aps.append(ap)
    return float(np.mean(aps))


def compute_metrics_bundle(
    y_true: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    thresholds: List[float],
) -> Dict[str, float]:
    bin_pred = (probs >= thresholds).astype(np.int32)
    return {
        "Macro ROC-AUC": auc_macro_fast(y_true, probs),
        "Macro PR-AUC": pr_auc_macro_fast(y_true, probs),
        "Macro F1 (Dev-Opt)": f1_macro_from_binary(y_true, bin_pred),
        "BCE Loss": float(np.mean(bce_per_sample(y_true, logits))),
        "Macro Brier": float(np.mean(np.square(probs - y_true))),
    }


def main() -> int:
    t_start = time.perf_counter()
    os.makedirs(STAGE_3C_DIR, exist_ok=True)
    os.makedirs(MANIFESTS_DIR, exist_ok=True)

    df_man = pd.read_csv(SWEEP_MANIFEST)
    with open(STAGE3B_THRESHOLDS_JSON, "r") as f:
        thresholds_dev = json.load(f)["primary_thresholds"]

    y_true = df_man[LABEL_COLS].values.astype(np.float64)
    patients = df_man["patient_id"].values
    unique_pts = np.unique(patients)
    n_pts = len(unique_pts)
    pt_idx_list = [np.where(patients == p)[0] for p in unique_pts]
    n_samples = len(y_true)

    # Pre-verify auc_macro_fast & pr_auc_macro_fast match sklearn exactly on Clean ModelE
    test_lg0 = np.column_stack([df_man[f"ModelE_clean_eps0_logit_{c}"].values for c in CLASSES]).astype(np.float64)
    test_pr0 = np.column_stack([df_man[f"ModelE_clean_eps0_prob_{c}"].values for c in CLASSES]).astype(np.float64)
    detect_double_sigmoid_probs(test_pr0, raw_logits=test_lg0)
    sk_auc = float(np.mean([roc_auc_score(y_true[:, c], test_pr0[:, c]) for c in range(len(CLASSES))]))
    sk_pr = float(np.mean([average_precision_score(y_true[:, c], test_pr0[:, c]) for c in range(len(CLASSES))]))
    sk_f1 = float(np.mean([f1_score(y_true[:, c], (test_pr0[:, c] >= thresholds_dev["ModelE"][c]).astype(int), zero_division=0) for c in range(len(CLASSES))]))
    sk_brier = float(np.mean([brier_score_loss(y_true[:, c], test_pr0[:, c]) for c in range(len(CLASSES))]))
    fast_b = compute_metrics_bundle(y_true, test_lg0, test_pr0, thresholds_dev["ModelE"])
    assert abs(fast_b["Macro ROC-AUC"] - sk_auc) < 1e-12
    assert abs(fast_b["Macro PR-AUC"] - sk_pr) < 1e-12
    assert abs(fast_b["Macro F1 (Dev-Opt)"] - sk_f1) < 1e-12
    assert abs(fast_b["Macro Brier"] - sk_brier) < 1e-12
    print(f"[Parity] Fast vectorized metrics match sklearn within <1e-12 (N={n_samples}, clusters={n_pts}).")

    # Pre-generate paired bootstrap sample index arrays (B = 1000, seed 42)
    rng_boot = np.random.RandomState(42)
    boot_indices = []
    for _ in range(N_BOOT):
        sampled_pt_pos = rng_boot.choice(n_pts, size=n_pts, replace=True)
        idx = np.concatenate([pt_idx_list[pos] for pos in sampled_pt_pos])
        yb = y_true[idx]
        if any(len(np.unique(yb[:, c])) < 2 for c in range(len(CLASSES))):
            continue
        boot_indices.append(idx)
    n_valid_boot = len(boot_indices)
    print(f"[Bootstrap] Generated {n_valid_boot}/{N_BOOT} valid cluster resamples across {n_pts} patients.")

    # Pre-generate patient-level swap masks for paired cluster randomization (B_perm = 1999, seed 42)
    rng_perm = np.random.RandomState(42)
    swap_patient_flags = rng_perm.randint(0, 2, size=(N_PERM, n_pts), dtype=np.int8)
    swap_sample_masks = np.zeros((N_PERM, n_samples), dtype=bool)
    for p_pos, s_idxs in enumerate(pt_idx_list):
        swap_sample_masks[:, s_idxs] = (swap_patient_flags[:, p_pos][:, None] == 1)

    cond_specs = list(COND_PREFIXES)
    # Include confirmatory PGD-20 manifest conditions if triggered
    df_p20 = None
    if os.path.exists(PGD20_MANIFEST):
        df_p20 = pd.read_csv(PGD20_MANIFEST)
        for tag in ["eps1_255", "eps2_255"]:
            col_check = f"ModelE_pgd20_3restart_{tag}_prob_{CLASSES[0]}"
            if col_check in df_p20.columns:
                cond_specs.append((f"PGD20_3RESTART@{tag}", "PGD20_3RESTART", tag.replace("eps", "").replace("_", "/"), tag, f"pgd20_3restart_{tag}"))

    stat_rows: List[Dict[str, Any]] = []
    single_ci_summary: Dict[str, Dict[str, Any]] = {}

    for cond_label, atk_type, eps_str, eps_tag, col_prefix in cond_specs:
        src_df = df_p20 if atk_type == "PGD20_3RESTART" else df_man
        active_models = ["ModelC", "ModelE"] if atk_type == "PGD20_3RESTART" else ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"]
        active_pairs = [p for p in PAIRS if p[0] in active_models and p[1] in active_models]

        lg_dict, pr_dict = {}, {}
        for m_id in active_models:
            lg_m = np.column_stack([src_df[f"{m_id}_{col_prefix}_logit_{c}"].values for c in CLASSES]).astype(np.float64)
            pr_m = np.column_stack([src_df[f"{m_id}_{col_prefix}_prob_{c}"].values for c in CLASSES]).astype(np.float64)
            detect_double_sigmoid_probs(pr_m, raw_logits=lg_m)
            lg_dict[m_id] = lg_m
            pr_dict[m_id] = pr_m

        # Point estimates + bootstrap stores per model
        point_metrics = {
            m_id: compute_metrics_bundle(y_true, lg_dict[m_id], pr_dict[m_id], thresholds_dev[m_id])
            for m_id in active_models
        }
        metric_names = ["Macro ROC-AUC", "Macro PR-AUC", "Macro F1 (Dev-Opt)", "BCE Loss", "Macro Brier"]
        boot_store = {m_id: {mn: np.zeros(n_valid_boot, dtype=np.float64) for mn in metric_names} for m_id in active_models}

        # Precompute per-sample BCE & Brier & binary preds for super-fast indexing
        sample_bce = {m_id: bce_per_sample(y_true, lg_dict[m_id]) for m_id in active_models}
        sample_brier = {m_id: np.mean(np.square(pr_dict[m_id] - y_true), axis=1) for m_id in active_models}
        sample_bin = {m_id: (pr_dict[m_id] >= thresholds_dev[m_id]).astype(np.int32) for m_id in active_models}

        for b_idx, idx in enumerate(boot_indices):
            yb = y_true[idx]
            for m_id in active_models:
                pb = pr_dict[m_id][idx]
                boot_store[m_id]["Macro ROC-AUC"][b_idx] = auc_macro_fast(yb, pb)
                boot_store[m_id]["Macro PR-AUC"][b_idx] = pr_auc_macro_fast(yb, pb)
                boot_store[m_id]["Macro F1 (Dev-Opt)"][b_idx] = f1_macro_from_binary(yb, sample_bin[m_id][idx])
                boot_store[m_id]["BCE Loss"][b_idx] = float(np.mean(sample_bce[m_id][idx]))
                boot_store[m_id]["Macro Brier"][b_idx] = float(np.mean(sample_brier[m_id][idx]))

        single_ci_summary[cond_label] = {}
        for m_id in active_models:
            single_ci_summary[cond_label][m_id] = {}
            for mn in metric_names:
                arr = boot_store[m_id][mn]
                single_ci_summary[cond_label][m_id][mn] = {
                    "point": point_metrics[m_id][mn],
                    "boot_mean": float(np.mean(arr)),
                    "boot_sd": float(np.std(arr, ddof=1)),
                    "ci_95_lower": float(np.percentile(arr, 2.5)),
                    "ci_95_upper": float(np.percentile(arr, 97.5)),
                }

        # Paired Bootstrap CIs + Exact Paired Patient-Cluster Permutation Tests
        for m1, m0, pair_label in active_pairs:
            obs_bundle = {mn: point_metrics[m1][mn] - point_metrics[m0][mn] for mn in metric_names}
            perm_diffs = {mn: np.zeros(N_PERM, dtype=np.float64) for mn in metric_names}

            pr1, pr0 = pr_dict[m1], pr_dict[m0]
            b1, b0 = sample_bin[m1], sample_bin[m0]
            bce_diff_sample = sample_bce[m1] - sample_bce[m0]
            bri_diff_sample = sample_brier[m1] - sample_brier[m0]

            # Additive cluster differences for BCE & Brier vectorized across all 1999 draws at once!
            sign_mat = np.where(swap_sample_masks, -1.0, 1.0)
            perm_diffs["BCE Loss"] = (sign_mat @ bce_diff_sample) / float(n_samples)
            perm_diffs["Macro Brier"] = (sign_mat @ bri_diff_sample) / float(n_samples)

            for r_idx in range(N_PERM):
                sm = swap_sample_masks[r_idx]
                p1_r = np.where(sm[:, None], pr0, pr1)
                p0_r = np.where(sm[:, None], pr1, pr0)
                b1_r = np.where(sm[:, None], b0, b1)
                b0_r = np.where(sm[:, None], b1, b0)
                perm_diffs["Macro ROC-AUC"][r_idx] = auc_macro_fast(y_true, p1_r) - auc_macro_fast(y_true, p0_r)
                perm_diffs["Macro PR-AUC"][r_idx] = pr_auc_macro_fast(y_true, p1_r) - pr_auc_macro_fast(y_true, p0_r)
                perm_diffs["Macro F1 (Dev-Opt)"][r_idx] = f1_macro_from_binary(y_true, b1_r) - f1_macro_from_binary(y_true, b0_r)

            for mn in metric_names:
                bd = boot_store[m1][mn] - boot_store[m0][mn]
                ci_l = float(np.percentile(bd, 2.5))
                ci_u = float(np.percentile(bd, 97.5))
                boot_sd = float(np.std(bd, ddof=1))

                obs_d = obs_bundle[mn]
                pd_arr = perm_diffs[mn]
                n_extreme = int(np.sum(np.abs(pd_arr) >= abs(obs_d) - 1e-12))
                perm_p = float((1.0 + n_extreme) / (N_PERM + 1.0))

                stat_rows.append({
                    "condition": cond_label,
                    "attack_type": atk_type,
                    "epsilon_str": eps_str,
                    "epsilon_tag": eps_tag,
                    "comparison": pair_label,
                    "model_1": m1,
                    "model_0": m0,
                    "metric": mn,
                    "point_m1": point_metrics[m1][mn],
                    "point_m0": point_metrics[m0][mn],
                    "point_difference": obs_d,
                    "boot_mean_difference": float(np.mean(bd)),
                    "boot_sd": boot_sd,
                    "boot_ci_95_lower": ci_l,
                    "boot_ci_95_upper": ci_u,
                    "boot_ci_excludes_zero": bool(ci_l > 0.0 or ci_u < 0.0),
                    "n_valid_boot_resamples": n_valid_boot,
                    "perm_test_method": "Paired patient-cluster randomization (cluster prediction swap)",
                    "perm_B": N_PERM,
                    "perm_n_extreme": n_extreme,
                    "perm_p_value_twosided": perm_p,
                    "perm_significant_at_005": bool(perm_p < 0.05),
                })

        print(f"  [Done Stats] {cond_label} ({len(active_pairs)} pairs x {len(metric_names)} metrics)")

    df_stats = pd.DataFrame(stat_rows)
    stats_csv = os.path.join(STAGE_3C_DIR, "EPSILON_SWEEP_STATISTICS.csv")
    df_stats.to_csv(stats_csv, index=False)

    summary_json = os.path.join(MANIFESTS_DIR, "stage3c_statistics_summary.json")
    with open(summary_json, "w") as f:
        json.dump({
            "n_samples": n_samples,
            "n_patient_clusters": n_pts,
            "n_valid_boot_resamples": n_valid_boot,
            "n_perm": N_PERM,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "single_model_cis": single_ci_summary,
        }, f, indent=2)

    print(f"\n[Saved] {stats_csv} ({len(df_stats)} rows) in {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
