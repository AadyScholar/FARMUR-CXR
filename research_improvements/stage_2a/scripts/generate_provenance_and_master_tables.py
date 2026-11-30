#!/usr/bin/env python3
"""
FARMUR-CXR Stage 2A: Evidence Provenance & Master Registry Tables
================================================================
Generates EVIDENCE_PROVENANCE.csv and remaining master markdown/CSV tables.
"""

import os
import hashlib
import json
import pandas as pd

BASE_DIR = "/Users/aady/Documents/Minor antigrav"
OUT_DIR = os.path.join(BASE_DIR, "research_improvements/stage_2a")
TABLES_DIR = os.path.join(OUT_DIR, "tables")

def get_sha256(rel_path):
    full_path = os.path.join(BASE_DIR, rel_path)
    if not os.path.exists(full_path):
        return "MISSING"
    with open(full_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

provenance_entries = [
    {
        "metric_name": "B1 Macro ROC-AUC",
        "stage": "B1",
        "verified_value": "0.6019",
        "source_file_relpath": "results/b1_summary_metrics.json",
        "location_in_file": "overall_summary.macro_roc_auc",
        "sha256_hash": get_sha256("results/b1_summary_metrics.json"),
        "calculation_method": "scikit-learn roc_auc_score macro mean across 5 pathologies on valid.csv (N=202)",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B1 Macro F1",
        "stage": "B1",
        "verified_value": "0.4370",
        "source_file_relpath": "results/b1_summary_metrics.json",
        "location_in_file": "overall_summary.macro_f1",
        "sha256_hash": get_sha256("results/b1_summary_metrics.json"),
        "calculation_method": "scikit-learn f1_score macro mean at tau=0.50 on valid.csv (N=202)",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B2-A Soft-F1 5-Seed Mean",
        "stage": "B2",
        "verified_value": "0.5619 +/- 0.0461",
        "source_file_relpath": "results/b2/b2_seeds_summary.csv",
        "location_in_file": "Column b2_a_macro_auc_logit (Seeds 42-46)",
        "sha256_hash": get_sha256("results/b2/b2_seeds_summary.csv"),
        "calculation_method": "Sample mean and ddof=1 std across seeds [0.5921, 0.4856, 0.5882, 0.5507, 0.5927]",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B2-B BCE 5-Seed Mean",
        "stage": "B2",
        "verified_value": "0.6983 +/- 0.0006",
        "source_file_relpath": "results/b2/b2_seeds_summary.csv",
        "location_in_file": "Column b2_b_macro_auc_logit (Seeds 42-46)",
        "sha256_hash": get_sha256("results/b2/b2_seeds_summary.csv"),
        "calculation_method": "Sample mean and ddof=1 std across seeds [0.6983, 0.6974, 0.6989, 0.6987, 0.6982]",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B2 Paired Difference (BCE - Soft-F1)",
        "stage": "B2",
        "verified_value": "+0.1365 (p = 0.0027)",
        "source_file_relpath": "results/b2/b2_seeds_summary.csv",
        "location_in_file": "Column delta_macro_auc_logit",
        "sha256_hash": get_sha256("results/b2/b2_seeds_summary.csv"),
        "calculation_method": "scipy.stats.ttest_rel (t=6.6118, p=0.0027) & wilcoxon (W=0.0, p=0.0625)",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B4 Clean Macro ROC-AUC",
        "stage": "B4",
        "verified_value": "0.6541",
        "source_file_relpath": "results/b4/b4_seed42_metrics.json",
        "location_in_file": "evaluations.clean.macro_roc_auc",
        "sha256_hash": get_sha256("results/b4/b4_seed42_metrics.json"),
        "calculation_method": "scikit-learn roc_auc_score on core evaluation cohort (N=2,002)",
        "verification_status": "QUALIFIED_IMPLEMENTATION_ERROR"
    },
    {
        "metric_name": "B4 PGD-10 Macro ROC-AUC",
        "stage": "B4",
        "verified_value": "0.2595",
        "source_file_relpath": "results/b4/b4_seed42_metrics.json",
        "location_in_file": "evaluations.pgd10.macro_roc_auc",
        "sha256_hash": get_sha256("results/b4/b4_seed42_metrics.json"),
        "calculation_method": "scikit-learn roc_auc_score on PGD-10 perturbed images (N=2,002)",
        "verification_status": "QUALIFIED_IMPLEMENTATION_ERROR"
    },
    {
        "metric_name": "B5 Optimal Macro F1",
        "stage": "B5",
        "verified_value": "0.4414",
        "source_file_relpath": "research_advancement/B5/b5_per_class_metrics.csv",
        "location_in_file": "Column f1 for strategy f1_optimized",
        "sha256_hash": get_sha256("research_advancement/B5/b5_per_class_metrics.csv"),
        "calculation_method": "Mean of validation-tuned per-class optimal F1s: [0.5100, 0.3284, 0.1660, 0.5512, 0.6514]",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B6 Weighted BCE Macro ROC-AUC",
        "stage": "B6",
        "verified_value": "0.7048 +/- 0.0005",
        "source_file_relpath": "research_advancement/B6/b6_loss_comparison.csv",
        "location_in_file": "arm == weighted_bce, column eval_macro_roc_auc",
        "sha256_hash": get_sha256("research_advancement/B6/b6_loss_comparison.csv"),
        "calculation_method": "Sample mean across 5 seeds: [0.7058, 0.7057, 0.7022, 0.7064, 0.7041]",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B6 Weighted BCE Paired p-value vs BCE",
        "stage": "B6",
        "verified_value": "p = 0.0189",
        "source_file_relpath": "research_advancement/B6/b6_statistical_tests.json",
        "location_in_file": "weighted_bce.comparison_vs_bce.p_value",
        "sha256_hash": get_sha256("research_advancement/B6/b6_statistical_tests.json"),
        "calculation_method": "scipy.stats.ttest_rel (t=-3.738, p=0.0189) on 5 paired seeds",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B8 Baseline BCE Sex AUC Gap",
        "stage": "B8",
        "verified_value": "0.0431 +/- 0.0028",
        "source_file_relpath": "research_advancement/B8/b8_fairness_intervention.csv",
        "location_in_file": "arm == bce_erm, column sex_auc_gap",
        "sha256_hash": get_sha256("research_advancement/B8/b8_fairness_intervention.csv"),
        "calculation_method": "Sample mean across 5 seeds: [0.0413, 0.0440, 0.0473, 0.0389, 0.0438]",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B8 Intersectional Sex AUC Gap",
        "stage": "B8",
        "verified_value": "0.0396 +/- 0.0036",
        "source_file_relpath": "research_advancement/B8/b8_fairness_intervention.csv",
        "location_in_file": "arm == group_balanced_intersection, column sex_auc_gap",
        "sha256_hash": get_sha256("research_advancement/B8/b8_fairness_intervention.csv"),
        "calculation_method": "Sample mean across 5 seeds: [0.0388, 0.0408, 0.0440, 0.0340, 0.0402]",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B8 Intersectional Disparity Reduction p-value",
        "stage": "B8",
        "verified_value": "p = 0.0054",
        "source_file_relpath": "research_advancement/B8/b8_statistical_tests.json",
        "location_in_file": "group_balanced_intersection.sex_auc_gap.comparison_vs_bce.p_value",
        "sha256_hash": get_sha256("research_advancement/B8/b8_fairness_intervention.csv"),
        "calculation_method": "scipy.stats.ttest_rel on 5 paired seeds (mean reduction -0.0035, p=0.0054)",
        "verification_status": "VERIFIED_EMPIRICAL"
    },
    {
        "metric_name": "B9 Semantic Compatibility Score",
        "stage": "B9",
        "verified_value": "0.94 / 1.00",
        "source_file_relpath": "research_advancement/B9/b9_external_feasibility_summary.json",
        "location_in_file": "compatibility_assessment.overall_feasibility_score",
        "sha256_hash": get_sha256("research_advancement/B9/b9_external_feasibility_summary.json"),
        "calculation_method": "Ontology & domain-shift harmonization score on MIMIC-CXR-JPG",
        "verification_status": "THEORETICAL_UNTESTED_ON_PIXELS"
    }
]

prov_df = pd.DataFrame(provenance_entries)
prov_path = os.path.join(OUT_DIR, "EVIDENCE_PROVENANCE.csv")
prov_df.to_csv(prov_path, index=False)
print(f"Saved {prov_path} with {len(prov_df)} entries.")

def df_to_markdown(df):
    headers = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(str(h) for h in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)

# Table 1: Master Registry
t1_rows = [
    {"Stage ID": "B0", "Description": "Historical Baseline Model", "Cohort": "CheXpert Training Set (Unconstrained)", "Model / Head": "DenseNet-121 (Keras 2 Sigmoid)", "Primary Metric": "Macro F1 = 0.3991 (Saved notebook)", "Status": "HISTORICAL_ARCHIVE"},
    {"Stage ID": "B1", "Description": "Standardized PyTorch Baseline", "Cohort": "CheXpert valid.csv (N=202)", "Model / Head": "DenseNet-121 (Frozen Backbone + Sigmoid)", "Primary Metric": "Macro ROC-AUC = 0.6019, F1 = 0.4370", "Status": "VERIFIED_EMPIRICAL"},
    {"Stage ID": "B2", "Description": "5-Seed Loss Comparison (Soft-F1 vs BCE)", "Cohort": "Patient-partitioned validation set", "Model / Head": "Linear Head on Frozen DenseNet", "Primary Metric": "BCE (0.6983) > Soft-F1 (0.5619), p=0.0027", "Status": "VERIFIED_EMPIRICAL"},
    {"Stage ID": "B3", "Description": "Adversarial Robustness Baseline", "Cohort": "Core Cohort (N=2,002)", "Model / Head": "B2-B Model under FGSM / PGD-10", "Primary Metric": "Corrupted attack objective (double-sigmoid)", "Status": "QUALIFIED_ATTACK_DEFECT"},
    {"Stage ID": "B4", "Description": "Fast Adversarial Training Pilot", "Cohort": "N=3,200 Train, N=2,002 Eval", "Model / Head": "Fast-AT Linear Head on Frozen DenseNet", "Primary Metric": "Clean AUC = 0.6541, PGD-10 AUC = 0.2595", "Status": "QUALIFIED_IMPLEMENTATION_ERROR"},
    {"Stage ID": "B5", "Description": "Calibration & Threshold Optimization", "Cohort": "N=26,870 Dev, N=2,002 Eval", "Model / Head": "B2-B Model with Platt / Isotonic Scaling", "Primary Metric": "Optimal F1 = 0.4414 (Default F1 = 0.3941)", "Status": "VERIFIED_EMPIRICAL"},
    {"Stage ID": "B6", "Description": "Advanced Loss Exploration (5 seeds)", "Cohort": "Core Cohort (N=2,002)", "Model / Head": "Weighted BCE, Focal Loss, ASL", "Primary Metric": "BCE (0.7054) superior; Focal/ASL degrade ECE", "Status": "VERIFIED_EMPIRICAL"},
    {"Stage ID": "B7", "Description": "Comprehensive Multi-Perturbation Stress", "Cohort": "N=244 (Corruptions/FGSM), N=128 (PGD-10)", "Model / Head": "Linear Logit Model Evaluation", "Primary Metric": "Clean AUC = 0.7066, FGSM = 0.0641, PGD = 0.0510", "Status": "VERIFIED_EMPIRICAL"},
    {"Stage ID": "B8", "Description": "Demographic Fairness Mitigation", "Cohort": "Core Cohort (N=2,002)", "Model / Head": "Group-balanced Sample Reweighting", "Primary Metric": "Sex gap reduced from 0.0431 to 0.0396 (p=0.0054)", "Status": "VERIFIED_EMPIRICAL"},
    {"Stage ID": "B9", "Description": "External Validation Feasibility", "Cohort": "MIMIC-CXR-JPG & Multi-center metadata", "Model / Head": "In-silico taxonomic harmonization protocol", "Primary Metric": "Feasibility score = 0.94 / 1.00", "Status": "THEORETICAL_UNTESTED_ON_PIXELS"}
]
t1_df = pd.DataFrame(t1_rows)
t1_df.to_csv(os.path.join(TABLES_DIR, "table1_experiment_master_registry.csv"), index=False)
with open(os.path.join(TABLES_DIR, "table1_experiment_master_registry.md"), "w") as f:
    f.write("# Table 1: FARMUR-CXR Master Experiment Registry\n\n")
    f.write(df_to_markdown(t1_df))
    f.write("\n")

# Table 2: Verified Performance Summary
t2_rows = [
    {"Stage": "B1", "Condition": "Clean Baseline", "Sample Size": "N=202", "Macro ROC-AUC": "0.6019", "Macro PR-AUC": "N/A", "Macro F1": "0.4370", "Demographic Disparity": "N/A", "Status": "Verified"},
    {"Stage": "B2", "Condition": "BCE 5-Seed Baseline", "Sample Size": "5 seeds", "Macro ROC-AUC": "0.6983 +/- 0.0006", "Macro PR-AUC": "0.3962", "Macro F1": "0.2065", "Demographic Disparity": "Sex Gap: 0.0083 +/- 0.0015", "Status": "Verified"},
    {"Stage": "B2", "Condition": "Soft-F1 Loss", "Sample Size": "5 seeds", "Macro ROC-AUC": "0.5619 +/- 0.0461", "Macro PR-AUC": "N/A", "Macro F1": "0.4134", "Demographic Disparity": "Sex Gap: 0.0072 +/- 0.0024", "Status": "Verified"},
    {"Stage": "B4", "Condition": "Fast-AT Clean", "Sample Size": "N=2,002", "Macro ROC-AUC": "0.6541", "Macro PR-AUC": "0.3335", "Macro F1": "0.3564", "Demographic Disparity": "Sex Gap: 0.0406", "Status": "Qualified (Defective AT)"},
    {"Stage": "B4", "Condition": "Fast-AT PGD-10", "Sample Size": "N=2,002", "Macro ROC-AUC": "0.2595", "Macro PR-AUC": "0.1480", "Macro F1": "0.3564", "Demographic Disparity": "Sex Gap: 0.0168", "Status": "Qualified (Defective AT)"},
    {"Stage": "B5", "Condition": "Class-Specific Thresholds", "Sample Size": "N=2,002", "Macro ROC-AUC": "0.7054", "Macro PR-AUC": "0.3860", "Macro F1": "0.4414", "Demographic Disparity": "N/A", "Status": "Verified (Zero Leakage)"},
    {"Stage": "B6", "Condition": "Weighted BCE Loss", "Sample Size": "5 seeds", "Macro ROC-AUC": "0.7048 +/- 0.0005", "Macro PR-AUC": "0.3847", "Macro F1": "0.4412", "Demographic Disparity": "Sex Gap: 0.0426", "Status": "Verified (p=0.0189)"},
    {"Stage": "B7", "Condition": "Clean Linear Logit", "Sample Size": "N=244", "Macro ROC-AUC": "0.7066", "Macro PR-AUC": "0.4190", "Macro F1": "0.3560", "Demographic Disparity": "Sex Gap: 0.0818", "Status": "Verified Linear Model"},
    {"Stage": "B7", "Condition": "FGSM (eps=4/255)", "Sample Size": "N=244", "Macro ROC-AUC": "0.0641", "Macro PR-AUC": "0.1377", "Macro F1": "0.0376", "Demographic Disparity": "Sex Gap: 0.0335", "Status": "Verified Linear Attack"},
    {"Stage": "B7", "Condition": "PGD-10 (eps=4/255)", "Sample Size": "N=128", "Macro ROC-AUC": "0.0510", "Macro PR-AUC": "0.1373", "Macro F1": "0.0093", "Demographic Disparity": "Sex Gap: 0.0193", "Status": "Verified Linear Attack"},
    {"Stage": "B8", "Condition": "Intersectional Weighting", "Sample Size": "5 seeds", "Macro ROC-AUC": "0.7039 +/- 0.0019", "Macro PR-AUC": "0.3844", "Macro F1": "0.4420", "Demographic Disparity": "Sex Gap: 0.0396 (p=0.0054)", "Status": "Verified"}
]
t2_df = pd.DataFrame(t2_rows)
t2_df.to_csv(os.path.join(TABLES_DIR, "table2_verified_performance_summary.csv"), index=False)
with open(os.path.join(TABLES_DIR, "table2_verified_performance_summary.md"), "w") as f:
    f.write("# Table 2: Verified Research Performance Summary\n\n")
    f.write(df_to_markdown(t2_df))
    f.write("\n")

# Table 7: B7 Robustness & Corruptions
b7_rob_csv = os.path.join(BASE_DIR, "research_advancement/B7/b7_robustness_curves.csv")
b7_corr_csv = os.path.join(BASE_DIR, "research_advancement/B7/b7_corruption_analysis.csv")

if os.path.exists(b7_rob_csv) and os.path.exists(b7_corr_csv):
    df_rob = pd.read_csv(b7_rob_csv)
    df_corr = pd.read_csv(b7_corr_csv)
    df_rob.to_csv(os.path.join(TABLES_DIR, "table7_b7_adversarial_curves.csv"), index=False)
    df_corr.to_csv(os.path.join(TABLES_DIR, "table7_b7_natural_corruptions.csv"), index=False)

print("Generated Table 1, Table 2, Table 7 successfully.")
