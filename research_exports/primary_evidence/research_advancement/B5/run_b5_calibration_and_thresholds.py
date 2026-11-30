#!/usr/bin/env python3
"""
FARMUR-CXR: Phase B5 — Classification Reliability and Probability Calibration
=============================================================================
Academic B.Tech Project: Advanced Research Extension

Research Questions:
1. Can disease-specific decision thresholds improve classification metrics (F1,
   sensitivity, specificity) without altering the underlying ranking discrimination?
2. Does post-hoc probability calibration (Temperature Scaling, Platt Scaling,
   Isotonic Regression) align predicted probabilities with true empirical prevalence?

Strict Experimental Controls:
- Patient-level split: Development cohort (N=26,870, 9,020 unique patients) is strictly
  patient-disjoint from the Evaluation cohort (N=2,002, 660 unique patients).
- Zero threshold tuning or calibration parameter estimation on the evaluation cohort.
- Models evaluated across all five random seeds (42, 43, 44, 45, 46).
"""

import os
import sys
import json
import time
import h5py
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit as sigmoid
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    brier_score_loss
)

# Constants & Paths
FEATURES_H5 = "data/features/b2_densenet121_features.h5"
B3_COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
CHECKPOINTS_DIR = "checkpoints/b2"
OUTPUT_DIR = "research_advancement/B5"

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
SEEDS = [42, 43, 44, 45, 46]


def compute_ece_mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """
    Computes Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)
    using n_bins equal-width bins in [0, 1].
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_prob, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    ece = 0.0
    mce = 0.0
    bin_data = []
    n_samples = len(y_true)

    for b in range(n_bins):
        mask = (bin_indices == b)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_samples) * gap
            mce = max(mce, gap)
            bin_data.append({
                "bin_idx": b,
                "bin_lower": float(bins[b]),
                "bin_upper": float(bins[b + 1]),
                "count": count,
                "confidence": avg_conf,
                "accuracy": avg_acc,
                "gap": gap
            })
        else:
            bin_data.append({
                "bin_idx": b,
                "bin_lower": float(bins[b]),
                "bin_upper": float(bins[b + 1]),
                "count": 0,
                "confidence": None,
                "accuracy": None,
                "gap": 0.0
            })

    return float(ece), float(mce), bin_data


def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray):
    """
    Finds optimal scalar temperature T > 0 minimizing negative log-likelihood (BCE).
    """
    def nll_func(T):
        scaled_logits = logits / T
        # Numerically stable BCE
        loss = np.maximum(scaled_logits, 0) - scaled_logits * labels + np.log1p(np.exp(-np.abs(scaled_logits)))
        return np.mean(loss)

    res = minimize_scalar(nll_func, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def find_best_thresholds(y_true: np.ndarray, probs: np.ndarray):
    """
    Finds per-class optimal thresholds on development set:
    1. F1-optimized
    2. Sensitivity >= 0.80 (clinical screening triage)
    3. Youden's J statistic (Sens + Spec - 1)
    """
    threshold_grid = np.linspace(0.01, 0.99, 197)  # step = 0.005
    n_classes = y_true.shape[1]

    f1_thresh = []
    sens80_thresh = []
    youden_thresh = []

    for c in range(n_classes):
        yc = y_true[:, c]
        pc = probs[:, c]

        best_f1 = -1.0
        best_t_f1 = 0.50

        best_youden = -2.0
        best_t_youden = 0.50

        # For Sens >= 0.80, maximize specificity
        best_spec_at_sens80 = -1.0
        best_t_sens80 = 0.50

        for t in threshold_grid:
            pred = (pc >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(yc, pred, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            f1 = f1_score(yc, pred, zero_division=0)
            youden = sens + spec - 1.0

            if f1 > best_f1:
                best_f1 = f1
                best_t_f1 = t

            if youden > best_youden:
                best_youden = youden
                best_t_youden = t

            if sens >= 0.80:
                if spec > best_spec_at_sens80:
                    best_spec_at_sens80 = spec
                    best_t_sens80 = t

        # Fallback for sens80 if 0.80 sensitivity was never reached
        if best_spec_at_sens80 == -1.0:
            best_t_sens80 = float(np.min(pc))

        f1_thresh.append(float(best_t_f1))
        sens80_thresh.append(float(best_t_sens80))
        youden_thresh.append(float(best_t_youden))

    return {
        "f1_optimized": f1_thresh,
        "sensitivity_80": sens80_thresh,
        "youden_j": youden_thresh
    }


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray):
    """
    Evaluates predictions at specific per-class thresholds.
    """
    n_classes = y_true.shape[1]
    results = {}
    macro_metrics = {
        "roc_auc": [],
        "pr_auc": [],
        "f1": [],
        "precision": [],
        "sensitivity": [],
        "specificity": [],
        "pos_rate": [],
        "brier": []
    }
    per_class = {}
    conf_matrices = {}

    for c, cname in enumerate(TARGET_CLASSES):
        yc = y_true[:, c]
        pc = probs[:, c]
        t = thresholds[c]
        pred = (pc >= t).astype(int)

        tn, fp, fn, tp = confusion_matrix(yc, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = precision_score(yc, pred, zero_division=0)
        f1 = f1_score(yc, pred, zero_division=0)
        pos_rate = float(np.mean(pred))
        brier = float(brier_score_loss(yc, pc))
        auc = float(roc_auc_score(yc, pc)) if len(np.unique(yc)) > 1 else np.nan
        ap = float(average_precision_score(yc, pc)) if len(np.unique(yc)) > 1 else np.nan

        macro_metrics["roc_auc"].append(auc)
        macro_metrics["pr_auc"].append(ap)
        macro_metrics["f1"].append(f1)
        macro_metrics["precision"].append(prec)
        macro_metrics["sensitivity"].append(sens)
        macro_metrics["specificity"].append(spec)
        macro_metrics["pos_rate"].append(pos_rate)
        macro_metrics["brier"].append(brier)

        per_class[cname] = {
            "threshold": round(float(t), 4),
            "roc_auc": round(auc, 4),
            "pr_auc": round(ap, 4),
            "f1": round(float(f1), 4),
            "precision": round(float(prec), 4),
            "sensitivity": round(float(sens), 4),
            "specificity": round(float(spec), 4),
            "pos_rate": round(float(pos_rate), 4),
            "brier": round(float(brier), 4),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
        }
        conf_matrices[cname] = {
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
        }

    macro_summary = {
        "macro_roc_auc": round(float(np.nanmean(macro_metrics["roc_auc"])), 4),
        "macro_pr_auc": round(float(np.nanmean(macro_metrics["pr_auc"])), 4),
        "macro_f1": round(float(np.mean(macro_metrics["f1"])), 4),
        "macro_precision": round(float(np.mean(macro_metrics["precision"])), 4),
        "macro_sensitivity": round(float(np.mean(macro_metrics["sensitivity"])), 4),
        "macro_specificity": round(float(np.mean(macro_metrics["specificity"])), 4),
        "macro_pos_rate": round(float(np.mean(macro_metrics["pos_rate"])), 4),
        "macro_brier": round(float(np.mean(macro_metrics["brier"])), 4)
    }

    return macro_summary, per_class, conf_matrices


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 78)
    print("FARMUR-CXR: Phase B5 — Reliability, Threshold Optimization & Calibration")
    print("=" * 78)

    # 1. Load Data & Partitioning
    print("[1/5] Loading cached features and creating disjoint patient splits...")
    b3_df = pd.read_csv(B3_COHORT_CSV)
    b3_paths = set(b3_df["Path"].tolist())

    with h5py.File(FEATURES_H5, "r") as f:
        split = f["split"][:]
        val_idx = np.where(split == b"val")[0]
        val_feats = f["features"][val_idx]
        val_labels = f["labels"][val_idx].astype(np.float32)
        val_paths = [p.decode("utf-8") if isinstance(p, bytes) else p for p in f["image_paths"][val_idx]]
        val_patients = [p.decode("utf-8") if isinstance(p, bytes) else p for p in f["patient_ids"][val_idx]]

    is_eval = np.array([p in b3_paths for p in val_paths])
    is_dev = ~is_eval

    dev_feats = val_feats[is_dev]
    dev_labels = val_labels[is_dev]
    dev_patients = set(np.array(val_patients)[is_dev])

    eval_feats = val_feats[is_eval]
    eval_labels = val_labels[is_eval]
    eval_patients = set(np.array(val_patients)[is_eval])

    print(f"  Development Cohort (for fitting): N = {len(dev_feats)} ({len(dev_patients)} unique patients)")
    print(f"  Evaluation Cohort (held-out):     N = {len(eval_feats)} ({len(eval_patients)} unique patients)")
    assert len(dev_patients.intersection(eval_patients)) == 0, "FATAL: Patient leakage detected!"
    print("  Patient-Level Disjoint Verification: PASSED (0 overlapping patients)")

    all_seed_results = {}
    strategy_rows = []
    per_class_rows = []
    calibration_models = {}
    calibration_curves_data = {}

    # 2. Iterate across all 5 seeds
    print("\n[2/5] Evaluating and calibrating across 5 random seeds...")
    for seed in SEEDS:
        ckpt_path = os.path.join(CHECKPOINTS_DIR, f"b2_b_seed{seed}_step23880.weights.h5")
        assert os.path.exists(ckpt_path), f"Checkpoint missing: {ckpt_path}"

        with h5py.File(ckpt_path, "r") as f:
            W = f["layers/dense/vars/0"][:]
            b = f["layers/dense/vars/1"][:]

        # Compute raw logits and raw probabilities
        dev_logits = np.dot(dev_feats, W) + b
        dev_probs = sigmoid(dev_logits)

        eval_logits = np.dot(eval_feats, W) + b
        eval_probs = sigmoid(eval_logits)

        # -------------------------------------------------------------------
        # Experiment B5.1: Threshold Optimization (fitted on dev_probs)
        # -------------------------------------------------------------------
        thresh_dict = find_best_thresholds(dev_labels, dev_probs)
        thresh_dict["universal_0.50"] = [0.50] * 5

        # -------------------------------------------------------------------
        # Experiment B5.2: Probability Calibration (fitted on dev set)
        # -------------------------------------------------------------------
        # A. Temperature Scaling
        temperatures = [fit_temperature_scaling(dev_logits[:, c], dev_labels[:, c]) for c in range(5)]
        eval_logits_scaled = eval_logits / np.array(temperatures)
        eval_probs_temp = sigmoid(eval_logits_scaled)

        # B. Platt Scaling
        platt_models = []
        eval_probs_platt = np.zeros_like(eval_logits)
        for c in range(5):
            lr = LogisticRegression(C=1e5, solver="lbfgs")
            lr.fit(dev_logits[:, [c]], dev_labels[:, c])
            platt_models.append({"coef": float(lr.coef_[0][0]), "intercept": float(lr.intercept_[0])})
            eval_probs_platt[:, c] = lr.predict_proba(eval_logits[:, [c]])[:, 1]

        # C. Isotonic Regression
        iso_models = []
        eval_probs_iso = np.zeros_like(eval_probs)
        for c in range(5):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(dev_probs[:, c], dev_labels[:, c])
            iso_models.append(iso)
            eval_probs_iso[:, c] = iso.predict(eval_probs[:, c])

        if seed == 42:
            calibration_models = {
                "temperature_scaling_parameters": {
                    TARGET_CLASSES[c]: round(temperatures[c], 4) for c in range(5)
                },
                "platt_scaling_parameters": {
                    TARGET_CLASSES[c]: platt_models[c] for c in range(5)
                }
            }

        # Evaluate calibration ECE / MCE / Curves on Seed 42
        prob_sets = {
            "uncalibrated": eval_probs,
            "temperature_scaling": eval_probs_temp,
            "platt_scaling": eval_probs_platt,
            "isotonic_regression": eval_probs_iso
        }

        calib_stats = {}
        for cal_name, p_set in prob_sets.items():
            eces = []
            mces = []
            briers = []
            curves_dict = {}
            for c, cname in enumerate(TARGET_CLASSES):
                e, m, curve = compute_ece_mce(eval_labels[:, c], p_set[:, c])
                br = float(brier_score_loss(eval_labels[:, c], p_set[:, c]))
                eces.append(e)
                mces.append(m)
                briers.append(br)
                curves_dict[cname] = curve

            calib_stats[cal_name] = {
                "macro_ece": round(float(np.mean(eces)), 4),
                "macro_mce": round(float(np.mean(mces)), 4),
                "macro_brier": round(float(np.mean(briers)), 4),
                "per_class_ece": [round(x, 4) for x in eces],
                "per_class_brier": [round(x, 4) for x in briers]
            }
            if seed == 42:
                calibration_curves_data[cal_name] = curves_dict

        # Evaluate threshold strategies on held-out evaluation set
        threshold_evals = {}
        for strat_name, t_vals in thresh_dict.items():
            macro_s, per_c, c_mats = evaluate_predictions(eval_labels, eval_probs, t_vals)
            threshold_evals[strat_name] = {
                "thresholds": [round(x, 4) for x in t_vals],
                "summary": macro_s,
                "confusion_matrices": c_mats
            }

            row = {
                "seed": seed,
                "strategy": strat_name,
                "thresholds": str([round(x, 4) for x in t_vals]),
                **macro_s
            }
            strategy_rows.append(row)

            for cname in TARGET_CLASSES:
                pc_row = {
                    "seed": seed,
                    "strategy": strat_name,
                    "class": cname,
                    **per_c[cname]
                }
                per_class_rows.append(pc_row)

        all_seed_results[f"seed_{seed}"] = {
            "threshold_strategies": threshold_evals,
            "calibration_performance": calib_stats
        }
        print(f"  [Seed {seed}] Done: Univ F1={threshold_evals['universal_0.50']['summary']['macro_f1']:.4f} -> Opt F1={threshold_evals['f1_optimized']['summary']['macro_f1']:.4f} | Raw ECE={calib_stats['uncalibrated']['macro_ece']:.4f} -> Platt ECE={calib_stats['platt_scaling']['macro_ece']:.4f}")

    # 3. Save Summary Artifacts & Comparison CSVs
    print("\n[3/5] Exporting comparison artifacts...")
    strat_df = pd.DataFrame(strategy_rows)
    strat_csv_path = os.path.join(OUTPUT_DIR, "b5_strategy_comparison.csv")
    strat_df.to_csv(strat_csv_path, index=False)
    print(f"  Saved strategy comparison -> {strat_csv_path}")

    pc_df = pd.DataFrame(per_class_rows)
    pc_csv_path = os.path.join(OUTPUT_DIR, "b5_per_class_metrics.csv")
    pc_df.to_csv(pc_csv_path, index=False)
    print(f"  Saved per-class metrics    -> {pc_csv_path}")

    configs_path = os.path.join(OUTPUT_DIR, "b5_threshold_configs.json")
    with open(configs_path, "w") as f:
        json.dump(all_seed_results["seed_42"]["threshold_strategies"], f, indent=2)
    print(f"  Saved threshold configs   -> {configs_path}")

    calib_json_path = os.path.join(OUTPUT_DIR, "b5_calibration_models.json")
    with open(calib_json_path, "w") as f:
        json.dump(calibration_models, f, indent=2)
    print(f"  Saved calibration params  -> {calib_json_path}")

    curves_json_path = os.path.join(OUTPUT_DIR, "b5_calibration_curves.json")
    with open(curves_json_path, "w") as f:
        json.dump(calibration_curves_data, f, indent=2)
    print(f"  Saved calibration curves  -> {curves_json_path}")

    # 4. Synthesize 5-seed aggregate statistics
    agg_summary = {}
    for strat in ["universal_0.50", "f1_optimized", "sensitivity_80", "youden_j"]:
        sub = strat_df[strat_df["strategy"] == strat]
        agg_summary[strat] = {
            "macro_f1_mean": round(float(sub["macro_f1"].mean()), 4),
            "macro_f1_std": round(float(sub["macro_f1"].std(ddof=1)), 4),
            "macro_sens_mean": round(float(sub["macro_sensitivity"].mean()), 4),
            "macro_sens_std": round(float(sub["macro_sensitivity"].std(ddof=1)), 4),
            "macro_spec_mean": round(float(sub["macro_specificity"].mean()), 4),
            "macro_spec_std": round(float(sub["macro_specificity"].std(ddof=1)), 4),
            "macro_prec_mean": round(float(sub["macro_precision"].mean()), 4),
            "macro_prec_std": round(float(sub["macro_precision"].std(ddof=1)), 4),
            "macro_pos_rate_mean": round(float(sub["macro_pos_rate"].mean()), 4),
            "macro_roc_auc_mean": round(float(sub["macro_roc_auc"].mean()), 4),
            "macro_pr_auc_mean": round(float(sub["macro_pr_auc"].mean()), 4)
        }

    agg_calib = {}
    for cal_name in ["uncalibrated", "temperature_scaling", "platt_scaling", "isotonic_regression"]:
        eces = [all_seed_results[f"seed_{s}"]["calibration_performance"][cal_name]["macro_ece"] for s in SEEDS]
        briers = [all_seed_results[f"seed_{s}"]["calibration_performance"][cal_name]["macro_brier"] for s in SEEDS]
        agg_calib[cal_name] = {
            "ece_mean": round(float(np.mean(eces)), 4),
            "ece_std": round(float(np.std(eces, ddof=1)), 4),
            "brier_mean": round(float(np.mean(briers)), 4),
            "brier_std": round(float(np.std(briers, ddof=1)), 4)
        }

    summary_final = {
        "metadata": {
            "task": "Phase_B5_Threshold_Optimization_and_Calibration",
            "dev_cohort_n": len(dev_feats),
            "eval_cohort_n": len(eval_feats),
            "seeds": SEEDS,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        },
        "threshold_strategy_summary_5seeds": agg_summary,
        "calibration_summary_5seeds": agg_calib,
        "detailed_results_by_seed": all_seed_results
    }
    summary_path = os.path.join(OUTPUT_DIR, "b5_summary_results.json")
    with open(summary_path, "w") as f:
        json.dump(summary_final, f, indent=2)
    print(f"  Saved full 5-seed summary -> {summary_path}")

    print("\n" + "=" * 78)
    print("PHASE B5 COMPLETED SUCCESSFULLY")
    print("=" * 78)


if __name__ == "__main__":
    main()
