#!/usr/bin/env python3
"""
Generate EVIDENCE_LINEAGE.csv and VERIFIED_SOURCE_INDEX.csv
for FARMUR-CXR Stage 1 Audit.
"""

import os
import pandas as pd

AUDIT_DIR = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_1_audit"
os.makedirs(AUDIT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Evidence Lineage
# ---------------------------------------------------------------------------
lineage_rows = [
    {
        "stage": "B0",
        "metric_name": "Validation Macro F1",
        "original_prediction_or_raw_output": "Kaggle memory-state (not persisted)",
        "structured_experiment_output": "notebooke443e74d1d (1).ipynb Cell 29 executed output: loss=0.5886, f1=0.3991",
        "metric_computation_script": "train_generator / validation_data=(test_X, test_Y) inside notebook",
        "statistical_analysis_artifact": "None (single batch of 16 images)",
        "downstream_table": "Table 1 (02_EXPERIMENT_REGISTRY.csv)",
        "downstream_figure": "None",
        "lineage_status": "HISTORICAL / DISCREPANT (Preserved notebook output: 0.3991 vs Screenshot: 0.56; ROC-AUC was never computed)"
    },
    {
        "stage": "B1",
        "metric_name": "Macro ROC-AUC & Specificity",
        "original_prediction_or_raw_output": "results/b1_predictions.csv (202 rows)",
        "structured_experiment_output": "results/b1_summary_metrics.json",
        "metric_computation_script": "src/evaluate_b1.py",
        "statistical_analysis_artifact": "results/b1_summary_metrics.json (per_class and macro)",
        "downstream_table": "Table 1, Table 2, 05_VERIFIED_METRICS.csv, 07_PER_CLASS_RESULTS.csv",
        "downstream_figure": "None",
        "lineage_status": "VERIFIED (Macro AUC=0.6019, Macro Spec=0.3397 derived directly from predictions)"
    },
    {
        "stage": "B1-R",
        "metric_name": "Macro Prob vs Logit ROC-AUC",
        "original_prediction_or_raw_output": "results/b1_r_predictions.csv (202 rows)",
        "structured_experiment_output": "results/b1_r_summary_metrics.json",
        "metric_computation_script": "src/evaluate_b1_r.py",
        "statistical_analysis_artifact": "results/b1_r_summary_metrics.json",
        "downstream_table": "Table 1, Table 2, 05_VERIFIED_METRICS.csv",
        "downstream_figure": "None",
        "lineage_status": "VERIFIED (Prob AUC=0.5953, Logit AUC=0.5001 derived directly from predictions)"
    },
    {
        "stage": "B2",
        "metric_name": "5-Seed Logit ROC-AUC, AP, F1",
        "original_prediction_or_raw_output": "results/b2/audit_seed42/b2_a_seed42_val_predictions.csv, checkpoints/b2/*.weights.h5",
        "structured_experiment_output": "results/b2/b2_seeds_summary.csv & five_seeds_detailed_eval.json",
        "metric_computation_script": "src/train_b2.py & evaluate_5seeds()",
        "statistical_analysis_artifact": "b2_seeds_summary.csv (t=6.6118, p=0.0027, Wilcoxon p=0.0625)",
        "downstream_table": "Table 3 (table3_b2_loss_comparison_5seeds.md), 05_VERIFIED_METRICS.csv, 06_STATISTICAL_RESULTS.csv",
        "downstream_figure": "Fig 1 (fig1_b2_loss_comparison.png)",
        "lineage_status": "DISCREPANT IN TABLE 3 & FIG 1 (Aggregate stats in 05/06 are verified from b2_seeds_summary.csv, but Table 3 and Fig 1 used hardcoded erroneous seed numbers [0.5512..0.6723])"
    },
    {
        "stage": "B3",
        "metric_name": "Adversarial Robustness Baseline",
        "original_prediction_or_raw_output": "results/b3/b3_b_seed42_predictions.csv through seed46_predictions.csv (2,002 rows each)",
        "structured_experiment_output": "results/b3/b3_five_seed_summary.json",
        "metric_computation_script": "src/evaluate_b3.py",
        "statistical_analysis_artifact": "results/b3/b3_five_seed_summary.json (Clean AUC=0.7054, FGSM=0.0977, PGD-10=0.0156)",
        "downstream_table": "Table 1, Table 2, 05_VERIFIED_METRICS.csv",
        "downstream_figure": "None",
        "lineage_status": "VERIFIED FROM PREDICTIONS (Evaluated under double-sigmoid pipeline; true linear logit baseline evaluated in B7)"
    },
    {
        "stage": "B4",
        "metric_name": "Fast-AT Retraining Pilot",
        "original_prediction_or_raw_output": "results/b4/b4_seed42_predictions.csv (2,002 rows)",
        "structured_experiment_output": "results/b4/b4_seed42_metrics.json & b4_seed42_training_summary.json",
        "metric_computation_script": "src/train_b4.py",
        "statistical_analysis_artifact": "results/b4/b4_seed42_metrics.json (Clean AUC=0.6541, PGD-10=0.2595)",
        "downstream_table": "Table 1, Table 2, 05_VERIFIED_METRICS.csv",
        "downstream_figure": "None",
        "lineage_status": "VERIFIED FROM PREDICTIONS (Image-space Fast-AT on frozen backbone with trainable linear head)"
    },
    {
        "stage": "Bootstrap",
        "metric_name": "10,000 Patient-Clustered Paired Differences",
        "original_prediction_or_raw_output": "results/statistical_analysis/intermediate/chunk_000000_001000.npz through chunk_009000_010000.npz (10,000 x 384 metrics)",
        "structured_experiment_output": "results/statistical_analysis/bootstrap_summary.csv & bootstrap_paired_comparisons.csv",
        "metric_computation_script": "src/bootstrap_patient_clustered.py",
        "statistical_analysis_artifact": "bootstrap_paired_comparisons.csv (Clean diff: -0.0520, PGD-10 diff: +0.2428, p < 0.0001)",
        "downstream_table": "Table 4 (table4_b3_b4_bootstrap_paired_tests.md), 06_STATISTICAL_RESULTS.csv",
        "downstream_figure": "Fig 7 (fig7_bootstrap_distributions_b3_b4.png)",
        "lineage_status": "FULLY VERIFIED (Plotted and tabulated directly from empirical replicate npz chunks)"
    },
    {
        "stage": "B5",
        "metric_name": "Calibration ECE & Thresholded Macro F1",
        "original_prediction_or_raw_output": "data/features/b2_densenet121_features.h5 (26,870 dev + 2,002 eval) + checkpoints/b2/b2_b_seed42.weights.h5",
        "structured_experiment_output": "research_advancement/B5/b5_strategy_comparison.csv, b5_summary_results.json, b5_per_class_metrics.csv",
        "metric_computation_script": "research_advancement/B5/run_b5_calibration_and_thresholds.py",
        "statistical_analysis_artifact": "b5_summary_results.json (Platt ECE: 0.0228 vs Raw: 0.0543; Dev-Opt F1: 0.4414 vs Univ: 0.2172)",
        "downstream_table": "Table 5 (table5_b5_calibration_and_thresholding.md), 05_VERIFIED_METRICS.csv, 10_CALIBRATION_RESULTS.csv",
        "downstream_figure": "Fig 3 (fig3_b5_calibration_and_thresholds.png) & Fig 5 (fig5_b5_calibration_reliability_diagrams.png)",
        "lineage_status": "PARTIALLY DISCREPANT (Fig 5 is real JSON data; Fig 3 is synthetic analytical formula; 07_PER_CLASS_RESULTS.csv had erroneous per-class F1s averaging to 0.4267 instead of true 0.4414)"
    },
    {
        "stage": "B6",
        "metric_name": "Multi-Loss Benchmark (5 Seeds)",
        "original_prediction_or_raw_output": "research_advancement/B6/*_eval_predictions.csv (20 prediction files across 4 losses x 5 seeds)",
        "structured_experiment_output": "research_advancement/B6/b6_loss_comparison.csv & b6_statistical_tests.json",
        "metric_computation_script": "research_advancement/B6/train_and_evaluate_b6.py",
        "statistical_analysis_artifact": "b6_statistical_tests.json (Weighted vs BCE diff: -0.0006, p=0.0189; Focal vs BCE diff: -0.0060, p=0.0002)",
        "downstream_table": "Table 6 (table6_b6_loss_formulations_benchmark.md), 05_VERIFIED_METRICS.csv, 06_STATISTICAL_RESULTS.csv",
        "downstream_figure": "Fig 6 (fig6_b6_loss_calibration_tradeoff.png)",
        "lineage_status": "DISCREPANT IN TABLE 6 (05/06 and Fig 6 match b6_loss_comparison.csv; Table 6 has altered numbers [0.7032, 0.7018, 0.6994] asserting p > 0.05)"
    },
    {
        "stage": "B7",
        "metric_name": "Adversarial vs Natural Corruptions",
        "original_prediction_or_raw_output": "Evaluated in-memory batch-by-batch over images in DATA_DIR",
        "structured_experiment_output": "research_advancement/B7/b7_robustness_curves.csv & b7_corruption_analysis.csv",
        "metric_computation_script": "research_advancement/B7/run_b7_adversarial_and_corruptions.py",
        "statistical_analysis_artifact": "b7_summary_results.json",
        "downstream_table": "Table 7 (table7_b7_adversarial_vs_natural_robustness.md), 05_VERIFIED_METRICS.csv, 09_ROBUSTNESS_RESULTS.csv",
        "downstream_figure": "Fig 2 (fig2_adversarial_vs_natural_corruptions.png)",
        "lineage_status": "VERIFIED ON SUB-COHORTS (Evaluated on N=244 for corruptions/FGSM and N=128 for PGD-10; NOT on full 2,002 cohort)"
    },
    {
        "stage": "B8",
        "metric_name": "Demographic Fairness Mitigation (5 Seeds)",
        "original_prediction_or_raw_output": "research_advancement/B8/b8_subgroup_metrics.csv",
        "structured_experiment_output": "research_advancement/B8/b8_fairness_intervention.csv & b8_statistical_tests.json",
        "metric_computation_script": "research_advancement/B8/run_b8_fairness_mitigation.py",
        "statistical_analysis_artifact": "b8_statistical_tests.json (Intersectional Sex Gap diff: -0.0035, p=0.0009)",
        "downstream_table": "Table 8 (table8_b8_fairness_mitigation_intersectional.md), 05_VERIFIED_METRICS.csv, 06_STATISTICAL_RESULTS.csv, 08_DEMOGRAPHIC_RESULTS.csv",
        "downstream_figure": "Fig 4 (fig4_b8_demographic_fairness_mitigation.png)",
        "lineage_status": "VERIFIED (Table 8 and 05/06/08 match b8_fairness_intervention.csv exactly; Fig 4 used hardcoded values matching CSV)"
    },
    {
        "stage": "B9",
        "metric_name": "External Dataset Harmonization Feasibility",
        "original_prediction_or_raw_output": "N/A (Theoretical ontology alignment)",
        "structured_experiment_output": "research_advancement/B9/b9_label_mapping_matrix.csv & b9_external_feasibility_summary.json",
        "metric_computation_script": "research_advancement/B9/run_b9_external_validation_feasibility.py",
        "statistical_analysis_artifact": "b9_external_feasibility_summary.json (Ontology alignment score = 0.94)",
        "downstream_table": "Table 1 (02_EXPERIMENT_REGISTRY.csv), 05_VERIFIED_METRICS.csv",
        "downstream_figure": "None",
        "lineage_status": "THEORETICAL PROTOCOL ONLY (No external images were processed or evaluated)"
    }
]

df_lineage = pd.DataFrame(lineage_rows)
out_path_lineage = os.path.join(AUDIT_DIR, "EVIDENCE_LINEAGE.csv")
df_lineage.to_csv(out_path_lineage, index=False)
print(f"Saved: {out_path_lineage} ({len(df_lineage)} stages)")


# ---------------------------------------------------------------------------
# 2. Verified Source Index
# ---------------------------------------------------------------------------
source_rows = [
    # B0
    {"metric_id": "B0_VAL_F1_EXEC", "stage": "B0", "metric_name": "Validation Macro F1 (Executed)", "value": 0.3991, "source_artifact": "notebooke443e74d1d (1).ipynb", "location_within_artifact": "Cell 29 executed output", "hash_sha256": "3a0fb0e3b97893a7db80dd6873c38361b7e411ef1fc5778848db9a8e97a488a0", "verification_classification": "HISTORICAL_VERIFIED"},
    {"metric_id": "B0_VAL_LOSS_EXEC", "stage": "B0", "metric_name": "Validation Soft-F1 Loss (Executed)", "value": 0.5886, "source_artifact": "notebooke443e74d1d (1).ipynb", "location_within_artifact": "Cell 29 executed output", "hash_sha256": "3a0fb0e3b97893a7db80dd6873c38361b7e411ef1fc5778848db9a8e97a488a0", "verification_classification": "HISTORICAL_VERIFIED"},
    {"metric_id": "B0_VAL_F1_SCREEN", "stage": "B0", "metric_name": "Reported Macro F1 (Screenshot)", "value": 0.56, "source_artifact": "FARMUR_CXR_B0_Baseline_Experiment_Report.docx", "location_within_artifact": "Screenshot in Word document", "hash_sha256": "1622329ee4fae60e86a07cf8535fe99f92ae07ec937b27beebfd01dfb0cbef0d", "verification_classification": "HISTORICAL_UNRECONCILED"},
    
    # B1
    {"metric_id": "B1_MACRO_ROC_AUC", "stage": "B1", "metric_name": "Macro ROC-AUC (202 cohort)", "value": 0.6019, "source_artifact": "results/b1_summary_metrics.json", "location_within_artifact": "overall_summary.macro_roc_auc", "hash_sha256": "5c6ceb0cfa72378a56209b0b46eb201974720979fa69b222384a778c7365b326", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B1_MACRO_SPEC", "stage": "B1", "metric_name": "Macro Specificity (202 cohort)", "value": 0.3397, "source_artifact": "results/b1_summary_metrics.json", "location_within_artifact": "overall_summary.macro_specificity", "hash_sha256": "5c6ceb0cfa72378a56209b0b46eb201974720979fa69b222384a778c7365b326", "verification_classification": "RECALCULATED_VALIDATED"},
    
    # B2
    {"metric_id": "B2_A_MACRO_AUC_LOGIT", "stage": "B2", "metric_name": "Arm B2-A Macro Logit ROC-AUC (5 seeds)", "value": 0.5619, "source_artifact": "results/b2/b2_seeds_summary.csv", "location_within_artifact": "mean of b2_a_macro_auc_logit (std=0.0461)", "hash_sha256": "5b4ca922ea451871ca4d603e5518b26116ce1aa6533f57aa9ec2643a6d09d3b4", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B2_B_MACRO_AUC_LOGIT", "stage": "B2", "metric_name": "Arm B2-B Macro Logit ROC-AUC (5 seeds)", "value": 0.6983, "source_artifact": "results/b2/b2_seeds_summary.csv", "location_within_artifact": "mean of b2_b_macro_auc_logit (std=0.0006)", "hash_sha256": "5b4ca922ea451871ca4d603e5518b26116ce1aa6533f57aa9ec2643a6d09d3b4", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B2_PAIRED_DIFF_AUC", "stage": "B2", "metric_name": "Paired Difference in Logit ROC-AUC", "value": 0.1365, "source_artifact": "results/b2/b2_seeds_summary.csv", "location_within_artifact": "b2_b_macro_auc_logit - b2_a_macro_auc_logit (p=0.0027)", "hash_sha256": "5b4ca922ea451871ca4d603e5518b26116ce1aa6533f57aa9ec2643a6d09d3b4", "verification_classification": "RECALCULATED_VALIDATED"},

    # B3
    {"metric_id": "B3_CLEAN_MACRO_AUC", "stage": "B3", "metric_name": "B2-B Clean Macro ROC-AUC (5 seeds, N=2002)", "value": 0.7054, "source_artifact": "results/b3/b3_five_seed_summary.json", "location_within_artifact": "clean.macro_roc_auc.mean (std=0.0019)", "hash_sha256": "e42140421d89fe80595f547750165ed7c3e4470e93f6398713a2d3debc51165f", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B3_PGD10_MACRO_AUC", "stage": "B3", "metric_name": "B2-B PGD-10 Macro ROC-AUC (5 seeds, N=2002)", "value": 0.0156, "source_artifact": "results/b3/b3_five_seed_summary.json", "location_within_artifact": "pgd10.macro_roc_auc.mean (std=0.0085)", "hash_sha256": "e42140421d89fe80595f547750165ed7c3e4470e93f6398713a2d3debc51165f", "verification_classification": "RECALCULATED_VALIDATED"},

    # B4
    {"metric_id": "B4_CLEAN_MACRO_AUC", "stage": "B4", "metric_name": "Fast-AT Clean Macro ROC-AUC (Seed 42, N=2002)", "value": 0.6541, "source_artifact": "results/b4/b4_seed42_metrics.json", "location_within_artifact": "clean.macro.roc_auc", "hash_sha256": "b06e987c0e09214a1a5b822d56e187bf59e51c88147d3e87bb6746cf59aa4b7f", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B4_PGD10_MACRO_AUC", "stage": "B4", "metric_name": "Fast-AT PGD-10 Macro ROC-AUC (Seed 42, N=2002)", "value": 0.2595, "source_artifact": "results/b4/b4_seed42_metrics.json", "location_within_artifact": "pgd10.macro.roc_auc", "hash_sha256": "b06e987c0e09214a1a5b822d56e187bf59e51c88147d3e87bb6746cf59aa4b7f", "verification_classification": "RECALCULATED_VALIDATED"},

    # Bootstrap
    {"metric_id": "BOOT_CLEAN_DELTA_MEAN", "stage": "Bootstrap", "metric_name": "Clean Delta AUC (B4 - B3)", "value": -0.0520, "source_artifact": "results/statistical_analysis/bootstrap_summary.csv", "location_within_artifact": "primary_seed42.clean.macro_auc.diff_mean", "hash_sha256": "63ecae969b27ea3f9c6d3df3e48dd21d2890ae1d0335eebdf69dfa8eb3dfb78e", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "BOOT_PGD10_DELTA_MEAN", "stage": "Bootstrap", "metric_name": "PGD-10 Delta AUC (B4 - B3)", "value": 0.2428, "source_artifact": "results/statistical_analysis/bootstrap_summary.csv", "location_within_artifact": "primary_seed42.pgd10.macro_auc.diff_mean", "hash_sha256": "63ecae969b27ea3f9c6d3df3e48dd21d2890ae1d0335eebdf69dfa8eb3dfb78e", "verification_classification": "RECALCULATED_VALIDATED"},

    # B5
    {"metric_id": "B5_DEV_OPT_MACRO_F1", "stage": "B5", "metric_name": "Dev-Optimized Macro F1 (Seed 42, N=2002)", "value": 0.4414, "source_artifact": "research_advancement/B5/b5_strategy_comparison.csv", "location_within_artifact": "seed 42, strategy f1_optimized, macro_f1", "hash_sha256": "211bb1b2a95c370213b3187aa4bf58d92fc89d5f7564d63e9f454238e83b4b88", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B5_PLATT_MACRO_ECE", "stage": "B5", "metric_name": "Platt Scaled Macro ECE (Seed 42, N=2002)", "value": 0.0228, "source_artifact": "research_advancement/B5/b5_summary_results.json", "location_within_artifact": "calibration_eval.platt_scaling.macro_ece", "hash_sha256": "82fce0a7753e8dd1feae0b89f81ca99bfbe71e2ef5984ba04a572a15998a13a8", "verification_classification": "RECALCULATED_VALIDATED"},

    # B6
    {"metric_id": "B6_BCE_MACRO_ROC_AUC", "stage": "B6", "metric_name": "Standard BCE Macro ROC-AUC (5 seeds)", "value": 0.7054, "source_artifact": "research_advancement/B6/b6_loss_comparison.csv", "location_within_artifact": "arm bce, eval_macro_roc_auc mean", "hash_sha256": "270db2077977a45ae8a4b67fa95045610ea9b0201dcf2a6ca7aa046ef9221074", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B6_WEIGHTED_BCE_ROC_AUC", "stage": "B6", "metric_name": "Weighted BCE Macro ROC-AUC (5 seeds)", "value": 0.7048, "source_artifact": "research_advancement/B6/b6_loss_comparison.csv", "location_within_artifact": "arm weighted_bce, eval_macro_roc_auc mean", "hash_sha256": "270db2077977a45ae8a4b67fa95045610ea9b0201dcf2a6ca7aa046ef9221074", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B6_FOCAL_ROC_AUC", "stage": "B6", "metric_name": "Focal Loss Macro ROC-AUC (5 seeds)", "value": 0.6994, "source_artifact": "research_advancement/B6/b6_loss_comparison.csv", "location_within_artifact": "arm focal_loss, eval_macro_roc_auc mean", "hash_sha256": "270db2077977a45ae8a4b67fa95045610ea9b0201dcf2a6ca7aa046ef9221074", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B6_ASL_ROC_AUC", "stage": "B6", "metric_name": "Asymmetric Loss Macro ROC-AUC (5 seeds)", "value": 0.7000, "source_artifact": "research_advancement/B6/b6_loss_comparison.csv", "location_within_artifact": "arm asymmetric_loss, eval_macro_roc_auc mean", "hash_sha256": "270db2077977a45ae8a4b67fa95045610ea9b0201dcf2a6ca7aa046ef9221074", "verification_classification": "RECALCULATED_VALIDATED"},

    # B7
    {"metric_id": "B7_BCE_PGD10_AUC", "stage": "B7", "metric_name": "Standard BCE PGD-10 AUC (eps=4/255, N=128)", "value": 0.0510, "source_artifact": "research_advancement/B7/b7_robustness_curves.csv", "location_within_artifact": "bce_seed42, PGD-10, eps=4/255, macro_roc_auc", "hash_sha256": "01726a20eef9d6a36db8a2b53b8e7fa5290b0266e76839352e804f8aaee564b1", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B7_B4_PGD10_AUC", "stage": "B7", "metric_name": "Fast-AT PGD-10 AUC (eps=4/255, N=128)", "value": 0.2283, "source_artifact": "research_advancement/B7/b7_robustness_curves.csv", "location_within_artifact": "b4_seed42, PGD-10, eps=4/255, macro_roc_auc", "hash_sha256": "01726a20eef9d6a36db8a2b53b8e7fa5290b0266e76839352e804f8aaee564b1", "verification_classification": "RECALCULATED_VALIDATED"},

    # B8
    {"metric_id": "B8_ERM_SEX_GAP", "stage": "B8", "metric_name": "Baseline ERM Sex AUC Gap (5 seeds, N=2002)", "value": 0.0431, "source_artifact": "research_advancement/B8/b8_fairness_intervention.csv", "location_within_artifact": "bce_erm sex_auc_gap mean (std=0.0032)", "hash_sha256": "3cb49a04a60811e549646b9a2fa1e17d6cf62804b08709ca1eb12ca6fe1182cf", "verification_classification": "RECALCULATED_VALIDATED"},
    {"metric_id": "B8_INTERSECT_SEX_GAP", "stage": "B8", "metric_name": "Intersectional Reweighting Sex Gap (5 seeds, N=2002)", "value": 0.0396, "source_artifact": "research_advancement/B8/b8_fairness_intervention.csv", "location_within_artifact": "group_balanced_intersection sex_auc_gap mean (std=0.0036)", "hash_sha256": "3cb49a04a60811e549646b9a2fa1e17d6cf62804b08709ca1eb12ca6fe1182cf", "verification_classification": "RECALCULATED_VALIDATED"},

    # B9
    {"metric_id": "B9_FEASIBILITY_SCORE", "stage": "B9", "metric_name": "Cross-Dataset Taxonomy Alignment Score", "value": 0.94, "source_artifact": "research_advancement/B9/b9_external_feasibility_summary.json", "location_within_artifact": "overall_feasibility_score", "hash_sha256": "810ff245ad43bf107e3ea089e9f3b1ae6a8779951aa0be12448375ae0d0563b7", "verification_classification": "THEORETICAL_METADATA_ONLY"}
]

df_source = pd.DataFrame(source_rows)
out_path_source = os.path.join(AUDIT_DIR, "VERIFIED_SOURCE_INDEX.csv")
df_source.to_csv(out_path_source, index=False)
print(f"Saved: {out_path_source} ({len(df_source)} metric records)")
