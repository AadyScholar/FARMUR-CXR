#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2E Final Evidence Patch Table Generator
=========================================================
Generates the authoritative corrected metrics and statistical results tables:
- CORRECTED_EXPERT_METRICS.csv
- CORRECTED_STATISTICAL_RESULTS.csv
- FIVE_SEED_COMPARISONS.csv (with qualified interpretation)
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

PATCH_DIR = "research_improvements/stage_2e_final_patch"
STAGE_2E_DIR = "research_improvements/stage_2e"

def main():
    # Load original authoritative evaluation results
    src_res = os.path.join(STAGE_2E_DIR, "EXPERT_LABEL_RESULTS.csv")
    df_metrics = pd.read_csv(src_res)

    # Save to patch directory as CORRECTED_EXPERT_METRICS.csv
    out_metrics_path = os.path.join(PATCH_DIR, "CORRECTED_EXPERT_METRICS.csv")
    df_metrics.to_csv(out_metrics_path, index=False)
    print(f"Saved: {out_metrics_path}")

    # Calculate statistical results for all relevant metrics
    metrics_to_test = [
        ("Macro ROC-AUC", "macro_roc_auc"),
        ("Macro PR-AUC", "macro_pr_auc"),
        ("Macro F1 (Univ 0.50)", "macro_f1_univ05"),
        ("Macro F1 (Dev-Opt)", "macro_f1_devopt"),
        ("Macro Sensitivity (Dev-Opt)", "macro_sensitivity_devopt"),
        ("Macro Specificity (Dev-Opt)", "macro_specificity_devopt"),
        ("Macro ECE (10 bins)", "macro_ece"),
        ("Macro Brier Score", "macro_brier"),
        ("Atelectasis ROC-AUC", "auc_Atelectasis"),
        ("Cardiomegaly ROC-AUC", "auc_Cardiomegaly"),
        ("Consolidation ROC-AUC", "auc_Consolidation"),
        ("Edema ROC-AUC", "auc_Edema"),
        ("Pleural Effusion ROC-AUC", "auc_Pleural_Effusion")
    ]

    stat_records = []
    for label, col in metrics_to_test:
        a_vals = df_metrics[df_metrics["model_id"] == "ModelA"][col].values
        b_vals = df_metrics[df_metrics["model_id"] == "ModelB"][col].values
        diffs = b_vals - a_vals

        mean_a = float(np.mean(a_vals))
        sd_a = float(np.std(a_vals, ddof=1))
        mean_b = float(np.mean(b_vals))
        sd_b = float(np.std(b_vals, ddof=1))

        mean_diff = float(np.mean(diffs))
        sd_diff = float(np.std(diffs, ddof=1))
        se_diff = sd_diff / np.sqrt(len(diffs))

        t_res = stats.ttest_rel(b_vals, a_vals)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)

        # Exact Wilcoxon signed-rank test
        try:
            w_res = stats.wilcoxon(b_vals, a_vals, alternative="two-sided")
            w_p = float(w_res.pvalue)
        except Exception:
            w_p = np.nan

        # 95% Confidence Interval based on Student's t distribution with df=4
        t_crit = stats.t.ppf(0.975, df=len(diffs) - 1)
        ci_lower = mean_diff - t_crit * se_diff
        ci_upper = mean_diff + t_crit * se_diff

        stat_records.append({
            "metric": label,
            "model_a_mean": round(mean_a, 7),
            "model_a_sd": round(sd_a, 7),
            "model_b_mean": round(mean_b, 7),
            "model_b_sd": round(sd_b, 7),
            "paired_diff_mean": round(mean_diff, 7),
            "paired_diff_sd": round(sd_diff, 7),
            "standard_error": round(se_diff, 7),
            "t_stat": round(t_stat, 6),
            "p_value": round(p_val, 6),
            "wilcoxon_p": round(w_p, 5),
            "ci_95_lower": round(ci_lower, 7),
            "ci_95_upper": round(ci_upper, 7),
            "significant_005": bool(p_val < 0.05)
        })

    df_stats = pd.DataFrame(stat_records)
    out_stats_path = os.path.join(PATCH_DIR, "CORRECTED_STATISTICAL_RESULTS.csv")
    df_stats.to_csv(out_stats_path, index=False)
    print(f"Saved: {out_stats_path}")

    # Generate qualified FIVE_SEED_COMPARISONS.csv
    comparisons = [
        {
            "model_id": "ModelA",
            "model_name": "B2-B Baseline",
            "metric": "Macro ROC-AUC",
            "internal_test_mean_2002": 0.7054,
            "internal_test_sd_2002": 0.001875,
            "expert_valid_mean_202": 0.770437,
            "expert_valid_sd_202": 0.00667,
            "domain_difference_expert_minus_internal": 0.065037,
            "interpretation": "Discrimination is higher (+0.065 AUC) under expert consensus labels; difference reflects joint impact of cleaner labels, cohort curation, and enriched prevalence."
        },
        {
            "model_id": "ModelA",
            "model_name": "B2-B Baseline",
            "metric": "Macro PR-AUC",
            "internal_test_mean_2002": 0.38604,
            "internal_test_sd_2002": 0.001798,
            "expert_valid_mean_202": 0.536353,
            "expert_valid_sd_202": 0.01342,
            "domain_difference_expert_minus_internal": 0.150313,
            "interpretation": "PR-AUC is markedly higher on expert cohort due to higher positive prevalence and cleaner consensus annotations."
        },
        {
            "model_id": "ModelA",
            "model_name": "B2-B Baseline",
            "metric": "Macro F1 (Univ 0.50)",
            "internal_test_mean_2002": 0.3470,
            "internal_test_sd_2002": 0.0041,
            "expert_valid_mean_202": 0.199657,
            "expert_valid_sd_202": 0.030662,
            "domain_difference_expert_minus_internal": -0.147343,
            "interpretation": "Universal threshold 0.50 fails severely on both cohorts, demonstrating severe sensitivity collapse due to class imbalance."
        },
        {
            "model_id": "ModelA",
            "model_name": "B2-B Baseline",
            "metric": "Macro F1 (Dev-Opt)",
            "internal_test_mean_2002": 0.44136,
            "internal_test_sd_2002": 0.003012,
            "expert_valid_mean_202": 0.565759,
            "expert_valid_sd_202": 0.002897,
            "domain_difference_expert_minus_internal": 0.124399,
            "interpretation": "F1 increases from ~0.44 to ~0.57 when operating at development-optimized decision thresholds."
        },
        {
            "model_id": "ModelA",
            "model_name": "B2-B Baseline",
            "metric": "Macro ECE (10 bins)",
            "internal_test_mean_2002": 0.0543,
            "internal_test_sd_2002": 0.021731,
            "expert_valid_mean_202": 0.109874,
            "expert_valid_sd_202": 0.008991,
            "domain_difference_expert_minus_internal": 0.055574,
            "interpretation": "Expected calibration error increases on expert cohort due to baseline uncalibrated probabilities."
        },
        {
            "model_id": "ModelB",
            "model_name": "Corrected Fast-AT",
            "metric": "Macro ROC-AUC",
            "internal_test_mean_2002": 0.7053,
            "internal_test_sd_2002": 0.001557,
            "expert_valid_mean_202": 0.777411,
            "expert_valid_sd_202": 0.006075,
            "domain_difference_expert_minus_internal": 0.072111,
            "interpretation": "Discrimination is higher (+0.072 AUC) under expert consensus labels; difference reflects joint impact of cleaner labels, cohort curation, and enriched prevalence."
        },
        {
            "model_id": "ModelB",
            "model_name": "Corrected Fast-AT",
            "metric": "Macro PR-AUC",
            "internal_test_mean_2002": 0.38302,
            "internal_test_sd_2002": 0.001145,
            "expert_valid_mean_202": 0.546778,
            "expert_valid_sd_202": 0.014228,
            "domain_difference_expert_minus_internal": 0.163758,
            "interpretation": "PR-AUC is markedly higher on expert cohort due to higher positive prevalence and cleaner consensus annotations."
        },
        {
            "model_id": "ModelB",
            "model_name": "Corrected Fast-AT",
            "metric": "Macro F1 (Univ 0.50)",
            "internal_test_mean_2002": 0.3395,
            "internal_test_sd_2002": 0.0039,
            "expert_valid_mean_202": 0.159604,
            "expert_valid_sd_202": 0.023530,
            "domain_difference_expert_minus_internal": -0.179896,
            "interpretation": "Universal threshold 0.50 fails severely on both cohorts, demonstrating severe sensitivity collapse due to class imbalance."
        },
        {
            "model_id": "ModelB",
            "model_name": "Corrected Fast-AT",
            "metric": "Macro F1 (Dev-Opt)",
            "internal_test_mean_2002": 0.43986,
            "internal_test_sd_2002": 0.00323,
            "expert_valid_mean_202": 0.569519,
            "expert_valid_sd_202": 0.009973,
            "domain_difference_expert_minus_internal": 0.129659,
            "interpretation": "F1 increases from ~0.44 to ~0.57 when operating at development-optimized decision thresholds."
        },
        {
            "model_id": "ModelB",
            "model_name": "Corrected Fast-AT",
            "metric": "Macro ECE (10 bins)",
            "internal_test_mean_2002": 0.03056,
            "internal_test_sd_2002": 0.003629,
            "expert_valid_mean_202": 0.099369,
            "expert_valid_sd_202": 0.002515,
            "domain_difference_expert_minus_internal": 0.068809,
            "interpretation": "Fast-AT achieves lower calibration error than baseline on both cohorts."
        }
    ]

    df_comp = pd.DataFrame(comparisons)
    out_comp_path = os.path.join(PATCH_DIR, "FIVE_SEED_COMPARISONS.csv")
    df_comp.to_csv(out_comp_path, index=False)
    print(f"Saved: {out_comp_path}")

if __name__ == "__main__":
    main()
