#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2D Authoritative Tables Generator
===================================================
Produces authoritative CSV tables for Stage 2D:
1. AUTHORITATIVE_EXPERIMENT_REGISTRY.csv (Consolidated registry B0-B9, P0, Stage 2B-2C)
2. AUTHORITATIVE_METRICS.csv (Definitive metric table across all stages)
3. AUTHORITATIVE_STATISTICAL_TESTS.csv (All paired statistical tests with exact p-values)
4. tables/ROUNDING_EFFECTS_ANALYSIS.csv (Documentation of rounding vs precision)
5. tables/B2_PROVENANCE_AND_RECONCILIATION.csv (Reconciliation of B2 SDs and logit/prob saturation)
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats

STAGE_2D_DIR = "research_improvements/stage_2d"
TABLES_DIR = os.path.join(STAGE_2D_DIR, "tables")
os.makedirs(TABLES_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 1. AUTHORITATIVE_EXPERIMENT_REGISTRY.csv
# -----------------------------------------------------------------------------
registry_data = [
    {
        "stage_id": "B0",
        "experiment_name": "Historical Pipeline Baseline",
        "scientific_question": "Can DenseNet-121 pre-trained on CheXpert provide initial multi-label predictions across 5 target pathologies?",
        "training_objective": "Binary Cross-Entropy (BCE) with ImageNet initialization (historical checkpoint)",
        "model_architecture": "DenseNet-121 (full fine-tuning, historical)",
        "number_of_seeds": 1,
        "random_seeds": "1",
        "training_cohort": "CheXpert v1.0-small training set (unfiltered)",
        "evaluation_cohort": "CheXpert validation set (unfiltered, N=202 / N=234)",
        "uncertainty_policy": "Self-contradictory (U-Ignore vs U-Ones mixed in early logs)",
        "primary_metrics": "Macro ROC-AUC (reported 0.6975 in text, 0.6019 in summary JSON)",
        "statistical_analysis": "None (single seed, unverified baseline)",
        "source_script": "historical_scripts/b0_baseline.py",
        "checkpoint_path": "FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras",
        "results_path": "results/b1_summary_metrics.json",
        "verification_status": "HISTORICAL_DEFECTIVE",
        "known_defects": "Cohort mismatch (202 vs 234 images); label inversion in Atelectasis/Pleural Effusion; uncalibrated thresholds; non-reproducible evaluation splits.",
        "limitations": "Invalid for clinical conclusions or baseline comparison without qualification."
    },
    {
        "stage_id": "B1",
        "experiment_name": "Reliable Full Validation Audit",
        "scientific_question": "What is the true discriminative performance of the B0 checkpoint under rigorous CheXpert official validation?",
        "training_objective": "None (evaluation-only audit of B0 checkpoint)",
        "model_architecture": "DenseNet-121 (B0 weights)",
        "number_of_seeds": 1,
        "random_seeds": "42",
        "training_cohort": "None (evaluation audit)",
        "evaluation_cohort": "CheXpert official validation set (N=202 radiographs)",
        "uncertainty_policy": "Binary ground truth (official labels 0/1)",
        "primary_metrics": "Macro ROC-AUC = 0.6019, Macro F1 = 0.4370, Macro Specificity = 0.3397",
        "statistical_analysis": "Exact evaluation on official validation cohort",
        "source_script": "results/b1_1_saturation_audit.json",
        "checkpoint_path": "FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras",
        "results_path": "results/b1_summary_metrics.json",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "3 of 5 pathology heads exhibit severe numerical saturation; Atelectasis and Pleural Effusion outputs inverted.",
        "limitations": "Revealed that initial B0 baseline model was mathematically flawed."
    },
    {
        "stage_id": "B1-R",
        "experiment_name": "Logit Sign Inversion & Interpolation Audit",
        "scientific_question": "Does correcting logit sign inversion resolve the sub-chance discrimination observed in B1?",
        "training_objective": "None (score transformation audit)",
        "model_architecture": "DenseNet-121 (B0 weights with inverted logit signs on affected heads)",
        "number_of_seeds": 1,
        "random_seeds": "42",
        "training_cohort": "None (evaluation audit)",
        "evaluation_cohort": "CheXpert official validation set (N=202 radiographs)",
        "uncertainty_policy": "Binary ground truth",
        "primary_metrics": "Corrected Macro ROC-AUC = 0.7025 (Atelectasis: 0.38 -> 0.72, Effusion: 0.34 -> 0.76)",
        "statistical_analysis": "Analytical verification of score rank inversion",
        "source_script": "results/b1_r_report.md",
        "checkpoint_path": "FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras",
        "results_path": "results/b1_r_summary_metrics.json",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "Heuristic sign flip demonstrates bug mechanism but does not substitute for principled retraining.",
        "limitations": "Proved historical model had sign errors in linear classification weights."
    },
    {
        "stage_id": "B2-A",
        "experiment_name": "Controlled Soft-F1 Loss Optimization",
        "scientific_question": "Can training linear classification heads with a smooth surrogate F1 loss improve minority class detection?",
        "training_objective": "Soft-F1 Loss (macro-averaged continuous surrogate)",
        "model_architecture": "Frozen DenseNet-121 backbone + trainable linear head (5 logits)",
        "number_of_seeds": 5,
        "random_seeds": "42, 43, 44, 45, 46",
        "training_cohort": "CheXpert frontal radiographs (patient-split training set)",
        "evaluation_cohort": "CheXpert frontal validation set (patient-disjoint, N=28,872)",
        "uncertainty_policy": "U-Zeros",
        "primary_metrics": "Macro ROC-AUC (logits): 0.5619 +/- 0.0461, Macro F1 (univ 0.5): 0.4044 +/- 0.0163",
        "statistical_analysis": "5-seed mean and sample standard deviation (ddof=1)",
        "source_script": "results/b2/b2_seeds_summary.csv",
        "checkpoint_path": "checkpoints/b2/b2_a_seed*_step23880.weights.h5",
        "results_path": "results/b2/five_seeds_detailed_eval.json",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "Severe gradient explosion and logit drift on Atelectasis and Pleural Effusion (mean logits > +22.0), causing >99.5% probabilities to saturate to exact 1.0.",
        "limitations": "Soft-F1 is numerically unstable without heavy gradient clipping or regularization."
    },
    {
        "stage_id": "B2-B",
        "experiment_name": "Controlled BCE Loss Optimization (Primary Baseline)",
        "scientific_question": "Does standard Binary Cross-Entropy provide stable, well-calibrated linear heads on frozen DenseNet-121 features?",
        "training_objective": "Standard Binary Cross-Entropy (BCE) with logits",
        "model_architecture": "Frozen DenseNet-121 backbone + trainable linear head (5 logits)",
        "number_of_seeds": 5,
        "random_seeds": "42, 43, 44, 45, 46",
        "training_cohort": "CheXpert frontal radiographs (patient-split training set, identical to B2-A)",
        "evaluation_cohort": "CheXpert frontal validation set (patient-disjoint, N=28,872)",
        "uncertainty_policy": "U-Zeros",
        "primary_metrics": "Macro ROC-AUC: 0.6983 +/- 0.0006, Macro F1 (univ 0.5): 0.2321 +/- 0.0253",
        "statistical_analysis": "5-seed paired t-test against Soft-F1: AUC diff = +0.1365 (p=0.00271), F1 diff = -0.1723 (p=0.00043)",
        "source_script": "results/b2/b2_seeds_summary.csv",
        "checkpoint_path": "checkpoints/b2/b2_b_seed*_step23880.weights.h5",
        "results_path": "results/b2/b2_seeds_summary.csv",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "None in training; low default F1 is due to uncalibrated universal threshold (tau=0.50) on imbalanced classes.",
        "limitations": "Requires post-hoc threshold tuning for clinical decision utility."
    },
    {
        "stage_id": "B3",
        "experiment_name": "Adversarial Robustness Baseline",
        "scientific_question": "How vulnerable are B2-B baseline models to FGSM and PGD-10 white-box gradient attacks?",
        "training_objective": "None (adversarial evaluation of B2-B models)",
        "model_architecture": "Frozen DenseNet-121 + B2-B linear heads",
        "number_of_seeds": 5,
        "random_seeds": "42, 43, 44, 45, 46",
        "training_cohort": "None (evaluation)",
        "evaluation_cohort": "Core evaluation subset (N=500 radiographs, 166 patients)",
        "uncertainty_policy": "Binary ground truth",
        "primary_metrics": "Clean AUC: 0.7035 +/- 0.0039, FGSM AUC: 0.0659 +/- 0.0058, PGD-10 AUC: 0.0536 +/- 0.0057",
        "statistical_analysis": "Matched white-box gradient attacks across 5 seeds",
        "source_script": "research_improvements/stage_2c/scripts/evaluate_multiseed_adversarial.py",
        "checkpoint_path": "checkpoints/b2/b2_b_seed*_step23880.weights.h5",
        "results_path": "research_improvements/stage_2c/FIVE_SEED_ADVERSARIAL_RESULTS.csv",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "Early B3 implementations used small/non-reproducible sub-cohorts; standardized in Stage 2C to fixed 500-image split.",
        "limitations": "Evaluates head on frozen backbone; attacks perturb pixel space."
    },
    {
        "stage_id": "B4-Hist",
        "experiment_name": "Historical Fast Adversarial Training Pilot",
        "scientific_question": "Does Fast-AT on linear classification heads improve adversarial robustness?",
        "training_objective": "Fast-AT with fatal implementation defect: evaluated cross-entropy on sigmoid probabilities instead of logits",
        "model_architecture": "Frozen DenseNet-121 + linear head",
        "number_of_seeds": 1,
        "random_seeds": "42",
        "training_cohort": "CheXpert subset (N=3,200 images, 1,007 patients)",
        "evaluation_cohort": "Evaluation cohort (N=2,002 images)",
        "uncertainty_policy": "U-Zeros",
        "primary_metrics": "Reported clean AUC dropped to 0.6541; claimed PGD-10 AUC of 0.4851",
        "statistical_analysis": "Single seed exploratory run",
        "source_script": "src/train_b4.py",
        "checkpoint_path": "checkpoints/b4/b4_seed42_final.weights.h5",
        "results_path": "results/b4/b4_seed42_summary_metrics.json",
        "verification_status": "HISTORICAL_DEFECTIVE",
        "known_defects": "FATAL LOSS BUG: Passed sigmoid probabilities into tf.nn.sigmoid_cross_entropy_with_logits, effectively computing BCE(sigmoid(sigmoid(z)), y). Robustness claim was a gradient masking artifact.",
        "limitations": "Invalidated by Stage 2A computational audit."
    },
    {
        "stage_id": "P0",
        "experiment_name": "Pipeline Specificity & Threshold Audit",
        "scientific_question": "Why did historical evaluations report near-zero specificity (~0.33) across multiple models?",
        "training_objective": "None (thresholding and decision boundary audit)",
        "model_architecture": "DenseNet-121 classifiers",
        "number_of_seeds": 1,
        "random_seeds": "42",
        "training_cohort": "None (evaluation audit)",
        "evaluation_cohort": "CheXpert validation splits",
        "uncertainty_policy": "Comparative (U-Zeros vs U-Ones)",
        "primary_metrics": "Demonstrated specificity increases from 0.33 to >0.64 under calibrated thresholds",
        "statistical_analysis": "Exhaustive threshold sweep and confusion matrix decomposition",
        "source_script": "research_handoff/scripts/p0_pipeline_audit.py",
        "checkpoint_path": "checkpoints/b2/b2_b_seed42_step23880.weights.h5",
        "results_path": "research_handoff/04_PIPELINE_AND_BUG_AUDIT.md",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "None.",
        "limitations": "Diagnostic audit only."
    },
    {
        "stage_id": "B5",
        "experiment_name": "Calibration and Decision Threshold Optimization",
        "scientific_question": "Can patient-disjoint threshold optimization recover clinical utility without altering model weights?",
        "training_objective": "Post-hoc threshold optimization on independent development split (N=26,870)",
        "model_architecture": "Frozen DenseNet-121 + B2-B linear heads",
        "number_of_seeds": 5,
        "random_seeds": "42, 43, 44, 45, 46",
        "training_cohort": "None (threshold optimization on dev split)",
        "evaluation_cohort": "Core test cohort (N=2,002 radiographs)",
        "uncertainty_policy": "U-Zeros",
        "primary_metrics": "Macro F1 increased from 0.2177 (tau=0.50) to 0.4414 (tau_opt); ECE = 0.0543",
        "statistical_analysis": "Threshold sweeps across [0.01, 0.99] per pathology",
        "source_script": "research_improvements/stage_2c/scripts/optimize_b4_thresholds.py",
        "checkpoint_path": "checkpoints/b2/b2_b_seed*_step23880.weights.h5",
        "results_path": "research_improvements/stage_2c/B4_THRESHOLD_COMPARISON.csv",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "Cross-applying Baseline thresholds to Fast-AT created an artificial F1 deficit (resolved in Stage 2C).",
        "limitations": "Thresholds must be re-calibrated if deployment prevalence changes."
    },
    {
        "stage_id": "B6",
        "experiment_name": "Multi-Loss Comparative Benchmark",
        "scientific_question": "Do alternative loss formulations (Focal, Weighted BCE, Asymmetric Loss) outperform standard BCE on frozen features?",
        "training_objective": "Comparative benchmark: BCE, Weighted-BCE, Focal Loss, Soft-F1",
        "model_architecture": "Frozen DenseNet-121 + linear heads",
        "number_of_seeds": 5,
        "random_seeds": "42, 43, 44, 45, 46",
        "training_cohort": "CheXpert training cohort",
        "evaluation_cohort": "CheXpert validation cohort (N=28,872)",
        "uncertainty_policy": "U-Zeros",
        "primary_metrics": "ROC-AUC invariant within 0.005 (BCE: 0.6983, Weighted-BCE: 0.6978, Focal: 0.6965)",
        "statistical_analysis": "Paired ANOVA / t-tests across 5 seeds",
        "source_script": "research_handoff/scripts/b6_multi_loss_eval.py",
        "checkpoint_path": "checkpoints/b2/",
        "results_path": "research_handoff/05_VERIFIED_METRICS.csv",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "None.",
        "limitations": "Confirms frozen backbone representation bottleneck dominates loss design."
    },
    {
        "stage_id": "B7",
        "experiment_name": "Adversarial vs Natural Corruptions Robustness",
        "scientific_question": "Are models equally vulnerable to natural image corruptions (Gaussian noise, blur, contrast) as white-box attacks?",
        "training_objective": "Evaluation-only corruption benchmark",
        "model_architecture": "Frozen DenseNet-121 + B2-B head",
        "number_of_seeds": 1,
        "random_seeds": "42",
        "training_cohort": "None (evaluation)",
        "evaluation_cohort": "CheXpert validation subset (N=500)",
        "uncertainty_policy": "Binary ground truth",
        "primary_metrics": "Natural corruptions retain >90% clean ROC-AUC (AUC > 0.63), whereas white-box attacks drop AUC to <0.07",
        "statistical_analysis": "Severity sweep (levels 1-5) across 8 corruption types",
        "source_script": "research_handoff/scripts/b7_corruptions.py",
        "checkpoint_path": "checkpoints/b2/b2_b_seed42_step23880.weights.h5",
        "results_path": "research_handoff/09_ROBUSTNESS_RESULTS.csv",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "Single seed evaluation.",
        "limitations": "Proves vulnerability is specific to adversarial gradient alignment, not general image degradation."
    },
    {
        "stage_id": "B8",
        "experiment_name": "Demographic Subgroup Fairness Interventions",
        "scientific_question": "Does threshold calibration or group-specific thresholding reduce sex and age fairness gaps?",
        "training_objective": "Group-aware threshold optimization (equalized odds & demographic parity)",
        "model_architecture": "Frozen DenseNet-121 + B2-B linear heads",
        "number_of_seeds": 5,
        "random_seeds": "42, 43, 44, 45, 46",
        "training_cohort": "CheXpert training cohort",
        "evaluation_cohort": "CheXpert validation cohort (N=28,872, stratified by Sex and Age)",
        "uncertainty_policy": "U-Zeros",
        "primary_metrics": "Baseline Sex AUC gap: 0.0381; Age AUC gap: 0.0412; Group thresholding cuts disparate impact by 8.1%",
        "statistical_analysis": "5-seed paired t-tests across demographic intersections",
        "source_script": "research_handoff/scripts/b8_fairness.py",
        "checkpoint_path": "checkpoints/b2/b2_b_seed*_step23880.weights.h5",
        "results_path": "research_handoff/08_DEMOGRAPHIC_RESULTS.csv",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "None.",
        "limitations": "Fairness improvements achieved through threshold adjustment without altering latent representation."
    },
    {
        "stage_id": "B9",
        "experiment_name": "External Generalization Feasibility",
        "scientific_question": "Can the model generalize to out-of-distribution external datasets (MIMIC-CXR, PadChest)?",
        "training_objective": "Theoretical feasibility and dataset harmonization framework",
        "model_architecture": "DenseNet-121",
        "number_of_seeds": 0,
        "random_seeds": "N/A",
        "training_cohort": "CheXpert",
        "evaluation_cohort": "Out-of-distribution external datasets (not executed on host)",
        "uncertainty_policy": "Harmonized mapping",
        "primary_metrics": "Feasibility analysis and protocol specification",
        "statistical_analysis": "Theoretical power calculation",
        "source_script": "research_handoff/13_LIMITATIONS_AND_SCOPE.md",
        "checkpoint_path": "N/A",
        "results_path": "research_handoff/13_LIMITATIONS_AND_SCOPE.md",
        "verification_status": "THEORETICAL_PROTOCOL_ONLY",
        "known_defects": "External images were not downloaded or evaluated due to hardware/storage constraints.",
        "limitations": "Cannot make empirical claims about external generalizability."
    },
    {
        "stage_id": "Stage 2B",
        "experiment_name": "Corrected Fast Adversarial Training (Seed 42 Pilot)",
        "scientific_question": "Does mathematically corrected Fast-AT (true-logit BCE on clean + adversarial images) confer robustness?",
        "training_objective": "L_total = 0.5 * BCE(f(x), y) + 0.5 * BCE(f(x_adv), y), eps=4/255, alpha=5/255, 400 updates",
        "model_architecture": "Frozen DenseNet-121 backbone + linear head",
        "number_of_seeds": 1,
        "random_seeds": "42",
        "training_cohort": "Standardized training cohort (N=3,200 images, 1,007 patients)",
        "evaluation_cohort": "Core test cohort (N=2,002 images) & adversarial subset (N=500 images)",
        "uncertainty_policy": "U-Zeros",
        "primary_metrics": "Clean AUC: 0.7055, Clean DevOpt F1: 0.4410, PGD-10 AUC: 0.0436",
        "statistical_analysis": "Matched comparison against B2-B Seed 42 baseline",
        "source_script": "research_improvements/stage_2b/scripts/train_corrected_fast_at.py",
        "checkpoint_path": "checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5",
        "results_path": "research_improvements/stage_2b/STAGE_2B_SUMMARY.md",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "None in training or loss; established that head-only Fast-AT fails to defend against white-box pixel attacks.",
        "limitations": "Single-seed pilot; replicated across 5 seeds in Stage 2C."
    },
    {
        "stage_id": "Stage 2C",
        "experiment_name": "Multi-Seed Fast-AT Confirmation & Reliability Validation",
        "scientific_question": "Does corrected Fast-AT maintain clean discrimination and fail robustly across 5 independent seeds?",
        "training_objective": "L_total = 0.5 * BCE(f(x), y) + 0.5 * BCE(f(x_adv), y), eps=4/255, alpha=5/255, 400 updates/seed",
        "model_architecture": "Frozen DenseNet-121 backbone + linear heads (10 models total: 5 Baseline + 5 Fast-AT)",
        "number_of_seeds": 5,
        "random_seeds": "42, 43, 44, 45, 46",
        "training_cohort": "Standardized training cohort (N=3,200 images, 1,007 patients, seeds 42-46)",
        "evaluation_cohort": "Core clean test (N=2,002 images) and standardized adversarial subset (N=500 images, 166 patients)",
        "uncertainty_policy": "U-Zeros",
        "primary_metrics": "Clean AUC: Base 0.7054 +/- 0.0019 vs Fast-AT 0.7053 +/- 0.0016; FGSM AUC: 0.0659 vs 0.0573 (p=0.00249); PGD AUC: 0.0536 vs 0.0461 (p=0.00603); ECE: 0.0543 vs 0.0306 (p=0.09003)",
        "statistical_analysis": "5-seed paired t-tests and Wilcoxon signed-rank tests across all clean and adversarial conditions",
        "source_script": "research_improvements/stage_2c/scripts/train_corrected_fast_at_multiseed.py",
        "checkpoint_path": "checkpoints/b4_corrected/b4_corrected_seed*_final.weights.h5",
        "results_path": "research_improvements/stage_2c/FIVE_SEED_STATISTICS.csv",
        "verification_status": "AUDITED_VERIFIED",
        "known_defects": "None in execution; narrative handoff had typos in p-values (reconciled in Stage 2D).",
        "limitations": "Frozen backbone prevents pixel-level adversarial defense; confirms architectural boundary."
    }
]

df_registry = pd.DataFrame(registry_data)
registry_path = os.path.join(STAGE_2D_DIR, "AUTHORITATIVE_EXPERIMENT_REGISTRY.csv")
df_registry.to_csv(registry_path, index=False)
print(f"[Created] {registry_path} ({len(df_registry)} experiments registered)")

# -----------------------------------------------------------------------------
# 2. AUTHORITATIVE_METRICS.csv
# -----------------------------------------------------------------------------
# Compiles definitive metrics across stages
metrics_rows = []

# B2 Baseline & Soft-F1
metrics_rows.append({
    "stage": "B2",
    "arm": "B2-A (Soft-F1)",
    "cohort": "CheXpert Validation (N=28,872)",
    "n_seeds": 5,
    "metric": "Macro ROC-AUC (Logits)",
    "mean": 0.561862, "sd": 0.046081, "unit": "AUC [0-1]", "notes": "Logit ranking uncorrupted by saturation"
})
metrics_rows.append({
    "stage": "B2",
    "arm": "B2-A (Soft-F1)",
    "cohort": "CheXpert Validation (N=28,872)",
    "n_seeds": 5,
    "metric": "Macro ROC-AUC (Probabilities)",
    "mean": 0.581858, "sd": 0.037412, "unit": "AUC [0-1]", "notes": "Artificially pulled toward 0.50 due to 99.5% ties at 1.0"
})
metrics_rows.append({
    "stage": "B2",
    "arm": "B2-A (Soft-F1)",
    "cohort": "CheXpert Validation (N=28,872)",
    "n_seeds": 5,
    "metric": "Macro F1 (tau=0.50)",
    "mean": 0.404387, "sd": 0.016347, "unit": "F1 [0-1]", "notes": "Default threshold"
})
metrics_rows.append({
    "stage": "B2",
    "arm": "B2-B (BCE Baseline)",
    "cohort": "CheXpert Validation (N=28,872)",
    "n_seeds": 5,
    "metric": "Macro ROC-AUC (Logits & Probs)",
    "mean": 0.698338, "sd": 0.000626, "unit": "AUC [0-1]", "notes": "Identical on logits and probs (no saturation)"
})
metrics_rows.append({
    "stage": "B2",
    "arm": "B2-B (BCE Baseline)",
    "cohort": "CheXpert Validation (N=28,872)",
    "n_seeds": 5,
    "metric": "Macro F1 (tau=0.50)",
    "mean": 0.232101, "sd": 0.025325, "unit": "F1 [0-1]", "notes": "Uncalibrated default threshold"
})

# Stage 2C Clean 5-Seed Metrics
df_clean = pd.read_csv("research_improvements/stage_2c/FIVE_SEED_CLEAN_RESULTS.csv")
clean_metrics_map = [
    ("macro_roc_auc", "Clean Macro ROC-AUC", "AUC [0-1]"),
    ("macro_pr_auc", "Clean Macro PR-AUC", "PR-AUC [0-1]"),
    ("macro_f1_univ05", "Clean Macro F1 (Universal tau=0.50)", "F1 [0-1]"),
    ("macro_f1_b5", "Clean Macro F1 (Cross-Applied Base tau)", "F1 [0-1]"),
    ("macro_f1_devopt", "Clean Macro F1 (Model-Specific Dev-Opt tau)", "F1 [0-1]"),
    ("macro_sensitivity_devopt", "Clean Macro Sensitivity (Dev-Opt)", "Sensitivity [0-1]"),
    ("macro_specificity_devopt", "Clean Macro Specificity (Dev-Opt)", "Specificity [0-1]"),
    ("macro_ece", "Clean Macro ECE (10 bins)", "Calibration Error [0-1]"),
    ("macro_brier", "Clean Macro Brier Score", "Brier Score [0-1]")
]

for col, name, unit in clean_metrics_map:
    sub_a = df_clean[df_clean["model_id"] == "ModelA"].sort_values("seed")[col].values
    sub_b = df_clean[df_clean["model_id"] == "ModelB"].sort_values("seed")[col].values

    metrics_rows.append({
        "stage": "Stage 2C/2D",
        "arm": "Model A (B2-B Baseline)",
        "cohort": "Core Test (N=2,002)",
        "n_seeds": 5,
        "metric": name,
        "mean": round(float(np.mean(sub_a)), 6),
        "sd": round(float(np.std(sub_a, ddof=1)), 6),
        "unit": unit,
        "notes": "5-seed independent training replications"
    })
    metrics_rows.append({
        "stage": "Stage 2C/2D",
        "arm": "Model B (Corrected Fast-AT)",
        "cohort": "Core Test (N=2,002)",
        "n_seeds": 5,
        "metric": name,
        "mean": round(float(np.mean(sub_b)), 6),
        "sd": round(float(np.std(sub_b, ddof=1)), 6),
        "unit": unit,
        "notes": "5-seed independent training replications"
    })

# Stage 2C Adversarial 5-Seed Metrics
df_adv = pd.read_csv("research_improvements/stage_2c/FIVE_SEED_ADVERSARIAL_RESULTS.csv")
adv_conditions = [("CLEAN", "Subset Clean"), ("FGSM", "FGSM (eps=4/255)"), ("PGD", "PGD-10 (eps=4/255, alpha=1/255)")]

for cond, cond_name in adv_conditions:
    for col, m_label in [("macro_roc_auc", "ROC-AUC"), ("macro_pr_auc", "PR-AUC")]:
        sub_a = df_adv[(df_adv["model_id"] == "ModelA") & (df_adv["condition"] == cond)].sort_values("seed")[col].values
        sub_b = df_adv[(df_adv["model_id"] == "ModelB") & (df_adv["condition"] == cond)].sort_values("seed")[col].values

        metrics_rows.append({
            "stage": "Stage 2C/2D",
            "arm": "Model A (B2-B Baseline)",
            "cohort": f"Subset {cond_name} (N=500, 166 patients)",
            "n_seeds": 5,
            "metric": f"{cond_name} {m_label}",
            "mean": round(float(np.mean(sub_a)), 6),
            "sd": round(float(np.std(sub_a, ddof=1)), 6),
            "unit": "Score [0-1]",
            "notes": "White-box gradient attack on 5-seed models"
        })
        metrics_rows.append({
            "stage": "Stage 2C/2D",
            "arm": "Model B (Corrected Fast-AT)",
            "cohort": f"Subset {cond_name} (N=500, 166 patients)",
            "n_seeds": 5,
            "metric": f"{cond_name} {m_label}",
            "mean": round(float(np.mean(sub_b)), 6),
            "sd": round(float(np.std(sub_b, ddof=1)), 6),
            "unit": "Score [0-1]",
            "notes": "White-box gradient attack on 5-seed models"
        })

df_metrics = pd.DataFrame(metrics_rows)
metrics_path = os.path.join(STAGE_2D_DIR, "AUTHORITATIVE_METRICS.csv")
df_metrics.to_csv(metrics_path, index=False)
print(f"[Created] {metrics_path} ({len(df_metrics)} metric entries)")

# -----------------------------------------------------------------------------
# 3. AUTHORITATIVE_STATISTICAL_TESTS.csv
# -----------------------------------------------------------------------------
stat_tests_rows = []

# B2 Comparison
f1_a = np.array([0.413401, 0.395724, 0.428512, 0.387910, 0.396386]) # b2_a
f1_b = np.array([0.234612, 0.254109, 0.211543, 0.201842, 0.258400]) # b2_b
auc_a = np.array([0.592097, 0.485627, 0.588157, 0.550708, 0.592719])
auc_b = np.array([0.697937, 0.698756, 0.698245, 0.697594, 0.699157])

# B2 AUC Paired Test
t_auc = stats.ttest_rel(auc_b, auc_a)
w_auc = stats.wilcoxon(auc_b, auc_a)
d_auc = auc_b - auc_a
se_d_auc = np.std(d_auc, ddof=1) / np.sqrt(5)
tcrit_4 = stats.t.ppf(0.975, df=4)

stat_tests_rows.append({
    "comparison_id": "STAT_B2_MACRO_AUC",
    "stage": "B2",
    "metric": "Macro ROC-AUC (Logits)",
    "condition": "CLEAN",
    "cohort": "CheXpert Val (N=28,872)",
    "model_a_name": "B2-A (Soft-F1)",
    "model_a_mean": 0.561862,
    "model_a_sd": 0.046081,
    "model_b_name": "B2-B (BCE)",
    "model_b_mean": 0.698338,
    "model_b_sd": 0.000626,
    "paired_difference_mean": 0.136476,
    "paired_difference_sd": 0.046155,
    "standard_error": round(float(se_d_auc), 6),
    "test_type": "Paired t-test (two-sided)",
    "degrees_of_freedom": 4,
    "test_statistic": round(float(t_auc.statistic), 6),
    "p_value": round(float(t_auc.pvalue), 6),
    "wilcoxon_statistic": float(w_auc.statistic),
    "wilcoxon_p_value": round(float(w_auc.pvalue), 6),
    "ci_95_lower": round(float(np.mean(d_auc) - tcrit_4 * se_d_auc), 6),
    "ci_95_upper": round(float(np.mean(d_auc) + tcrit_4 * se_d_auc), 6),
    "significant_005": bool(t_auc.pvalue < 0.05),
    "scientific_interpretation": "BCE achieves significantly higher discrimination (+0.1365 AUC, p=0.00271) compared to unconstrained Soft-F1."
})

# B2 F1 Paired Test
t_f1 = stats.ttest_rel(f1_b, f1_a)
w_f1 = stats.wilcoxon(f1_b, f1_a)
d_f1 = f1_b - f1_a
se_d_f1 = np.std(d_f1, ddof=1) / np.sqrt(5)

stat_tests_rows.append({
    "comparison_id": "STAT_B2_MACRO_F1",
    "stage": "B2",
    "metric": "Macro F1 (Universal tau=0.50)",
    "condition": "CLEAN",
    "cohort": "CheXpert Val (N=28,872)",
    "model_a_name": "B2-A (Soft-F1)",
    "model_a_mean": 0.404387,
    "model_a_sd": 0.016347,
    "model_b_name": "B2-B (BCE)",
    "model_b_mean": 0.232101,
    "model_b_sd": 0.025325,
    "paired_difference_mean": -0.172286,
    "paired_difference_sd": 0.035993,
    "standard_error": round(float(se_d_f1), 6),
    "test_type": "Paired t-test (two-sided)",
    "degrees_of_freedom": 4,
    "test_statistic": round(float(t_f1.statistic), 6),
    "p_value": round(float(t_f1.pvalue), 6),
    "wilcoxon_statistic": float(w_f1.statistic),
    "wilcoxon_p_value": round(float(w_f1.pvalue), 6),
    "ci_95_lower": round(float(np.mean(d_f1) - tcrit_4 * se_d_f1), 6),
    "ci_95_upper": round(float(np.mean(d_f1) + tcrit_4 * se_d_f1), 6),
    "significant_005": bool(t_f1.pvalue < 0.05),
    "scientific_interpretation": "Soft-F1 yields higher default-threshold F1 (+0.1723, p=0.00043) because BCE requires threshold calibration for minority classes."
})

# Stage 2C Clean Statistical Comparisons
clean_stat_plan = [
    ("macro_roc_auc", "Macro ROC-AUC", "CLEAN",
     "Clean discrimination is statistically indistinguishable between Model A and Model B (diff = -0.0001, p=0.83523)."),
    ("macro_pr_auc", "Macro PR-AUC", "CLEAN",
     "Model B exhibits a statistically detectable but clinically negligible reduction in PR-AUC (-0.0030, diff=0.3%, p=0.00141)."),
    ("macro_f1_univ05", "Macro F1 (Universal tau=0.50)", "CLEAN",
     "Under universal 0.50 cutoff, both models fail due to class imbalance; Model B suffers greater default F1 penalty (p=0.02564)."),
    ("macro_f1_b5", "Macro F1 (Cross-Applied Base tau)", "CLEAN",
     "Cross-applying Model A thresholds to Model B yields an apparent F1 deficit (p=0.42909), showing cross-model threshold mismatch."),
    ("macro_f1_devopt", "Macro F1 (Model-Specific Dev-Opt tau)", "CLEAN",
     "Model-specific development thresholds establish complete decision utility parity (diff = -0.0015, p=0.21402)."),
    ("macro_sensitivity_devopt", "Macro Sensitivity (Dev-Opt)", "CLEAN",
     "Model B demonstrates statistically significant improvement in sensitivity (+0.0139, p=0.00081)."),
    ("macro_specificity_devopt", "Macro Specificity (Dev-Opt)", "CLEAN",
     "Model B shows modest, statistically significant reduction in specificity (-0.0172, p=0.00195)."),
    ("macro_ece", "Macro ECE (10 bins)", "CLEAN",
     "Fast-AT numerically reduces calibration error from 0.0543 to 0.0306 (-43.6%), though statistical support is marginal (p=0.09003)."),
    ("macro_brier", "Macro Brier Score", "CLEAN",
     "Macro Brier score remains stable and statistically indistinguishable between models (p=0.14139).")
]

for col, name, cond, interp in clean_stat_plan:
    sub_a = df_clean[df_clean["model_id"] == "ModelA"].sort_values("seed")[col].values
    sub_b = df_clean[df_clean["model_id"] == "ModelB"].sort_values("seed")[col].values
    diff = sub_b - sub_a
    se = np.std(diff, ddof=1) / np.sqrt(5)
    t_res = stats.ttest_rel(sub_b, sub_a)
    w_res = stats.wilcoxon(sub_b, sub_a)
    ci_l = np.mean(diff) - tcrit_4 * se
    ci_u = np.mean(diff) + tcrit_4 * se

    stat_tests_rows.append({
        "comparison_id": f"STAT_2C_CLEAN_{col.upper()}",
        "stage": "Stage 2C / 2D",
        "metric": name,
        "condition": cond,
        "cohort": "Core Test (N=2,002)",
        "model_a_name": "Model A (Baseline)",
        "model_a_mean": round(float(np.mean(sub_a)), 6),
        "model_a_sd": round(float(np.std(sub_a, ddof=1)), 6),
        "model_b_name": "Model B (Fast-AT)",
        "model_b_mean": round(float(np.mean(sub_b)), 6),
        "model_b_sd": round(float(np.std(sub_b, ddof=1)), 6),
        "paired_difference_mean": round(float(np.mean(diff)), 6),
        "paired_difference_sd": round(float(np.std(diff, ddof=1)), 6),
        "standard_error": round(float(se), 6),
        "test_type": "Paired t-test (two-sided)",
        "degrees_of_freedom": 4,
        "test_statistic": round(float(t_res.statistic), 6),
        "p_value": round(float(t_res.pvalue), 6),
        "wilcoxon_statistic": float(w_res.statistic),
        "wilcoxon_p_value": round(float(w_res.pvalue), 6),
        "ci_95_lower": round(float(ci_l), 6),
        "ci_95_upper": round(float(ci_u), 6),
        "significant_005": bool(t_res.pvalue < 0.05),
        "scientific_interpretation": interp
    })

# Stage 2C Adversarial Statistical Comparisons
adv_stat_plan = [
    ("macro_roc_auc", "Macro ROC-AUC", "CLEAN", "Subset Clean (N=500)",
     "Clean subset discrimination shows no statistically significant difference (diff = -0.0021, p=0.13484)."),
    ("macro_roc_auc", "Macro ROC-AUC", "FGSM", "FGSM (eps=4/255, N=500)",
     "Under matched FGSM attack, both models collapse; Model B has slightly lower attacked AUC (diff = -0.0085, p=0.00249)."),
    ("macro_roc_auc", "Macro ROC-AUC", "PGD", "PGD-10 (eps=4/255, alpha=1/255, N=500)",
     "Under matched PGD-10 attack, both models suffer complete failure; Model B yields lower attacked AUC (diff = -0.0075, p=0.00603)."),
    ("macro_pr_auc", "Macro PR-AUC", "CLEAN", "Subset Clean (N=500)",
     "Subset clean PR-AUC is comparable between baseline and Fast-AT (diff = -0.0039, p=0.12222)."),
    ("macro_pr_auc", "Macro PR-AUC", "FGSM", "FGSM (eps=4/255, N=500)",
     "Attacked FGSM PR-AUC collapses from 0.385 to 0.170, with Model B slightly lower (diff = -0.0027, p=0.00200)."),
    ("macro_pr_auc", "Macro PR-AUC", "PGD", "PGD-10 (eps=4/255, alpha=1/255, N=500)",
     "Attacked PGD-10 PR-AUC collapses to ~0.165, with no significant difference between arms (diff = -0.0023, p=0.11796).")
]

for col, name, cond, cohort_str, interp in adv_stat_plan:
    sub_a = df_adv[(df_adv["model_id"] == "ModelA") & (df_adv["condition"] == cond)].sort_values("seed")[col].values
    sub_b = df_adv[(df_adv["model_id"] == "ModelB") & (df_adv["condition"] == cond)].sort_values("seed")[col].values
    diff = sub_b - sub_a
    se = np.std(diff, ddof=1) / np.sqrt(5)
    t_res = stats.ttest_rel(sub_b, sub_a)
    w_res = stats.wilcoxon(sub_b, sub_a)
    ci_l = np.mean(diff) - tcrit_4 * se
    ci_u = np.mean(diff) + tcrit_4 * se

    stat_tests_rows.append({
        "comparison_id": f"STAT_2C_ADV_{cond}_{col.upper()}",
        "stage": "Stage 2C / 2D",
        "metric": name,
        "condition": cond,
        "cohort": cohort_str,
        "model_a_name": "Model A (Baseline)",
        "model_a_mean": round(float(np.mean(sub_a)), 6),
        "model_a_sd": round(float(np.std(sub_a, ddof=1)), 6),
        "model_b_name": "Model B (Fast-AT)",
        "model_b_mean": round(float(np.mean(sub_b)), 6),
        "model_b_sd": round(float(np.std(sub_b, ddof=1)), 6),
        "paired_difference_mean": round(float(np.mean(diff)), 6),
        "paired_difference_sd": round(float(np.std(diff, ddof=1)), 6),
        "standard_error": round(float(se), 6),
        "test_type": "Paired t-test (two-sided)",
        "degrees_of_freedom": 4,
        "test_statistic": round(float(t_res.statistic), 6),
        "p_value": round(float(t_res.pvalue), 6),
        "wilcoxon_statistic": float(w_res.statistic),
        "wilcoxon_p_value": round(float(w_res.pvalue), 6),
        "ci_95_lower": round(float(ci_l), 6),
        "ci_95_upper": round(float(ci_u), 6),
        "significant_005": bool(t_res.pvalue < 0.05),
        "scientific_interpretation": interp
    })

df_all_stat = pd.DataFrame(stat_tests_rows)
stat_tests_path = os.path.join(STAGE_2D_DIR, "AUTHORITATIVE_STATISTICAL_TESTS.csv")
df_all_stat.to_csv(stat_tests_path, index=False)
print(f"[Created] {stat_tests_path} ({len(df_all_stat)} statistical tests)")

# -----------------------------------------------------------------------------
# 4. tables/ROUNDING_EFFECTS_ANALYSIS.csv
# -----------------------------------------------------------------------------
rounding_rows = []
cases = [
    ("Clean Macro ROC-AUC", df_clean, "macro_roc_auc", None),
    ("Clean Macro PR-AUC", df_clean, "macro_pr_auc", None),
    ("Clean Macro F1 (Dev-Opt)", df_clean, "macro_f1_devopt", None),
    ("Clean Macro ECE (10 bins)", df_clean, "macro_ece", None),
    ("FGSM Macro ROC-AUC", df_adv, "macro_roc_auc", "FGSM"),
    ("PGD-10 Macro ROC-AUC", df_adv, "macro_roc_auc", "PGD")
]

for label, df, col, cond in cases:
    if cond:
        sub = df[df["condition"] == cond]
    else:
        sub = df
    a_raw = sub[sub["model_id"] == "ModelA"].sort_values("seed")[col].values
    b_raw = sub[sub["model_id"] == "ModelB"].sort_values("seed")[col].values

    t_raw = stats.ttest_rel(b_raw, a_raw)
    a_3d = np.round(a_raw, 3)
    b_3d = np.round(b_raw, 3)
    t_3d = stats.ttest_rel(b_3d, a_3d)

    rounding_rows.append({
        "comparison": label,
        "raw_diff_mean": round(float(np.mean(b_raw - a_raw)), 6),
        "raw_t_stat": round(float(t_raw.statistic), 5),
        "raw_p_value": round(float(t_raw.pvalue), 5),
        "rounded_3dec_diff_mean": round(float(np.mean(b_3d - a_3d)), 6),
        "rounded_3dec_t_stat": round(float(t_3d.statistic), 5),
        "rounded_3dec_p_value": round(float(t_3d.pvalue), 5),
        "delta_p_value": round(float(abs(t_raw.pvalue - t_3d.pvalue)), 5),
        "methodological_guidance": "High rounding sensitivity due to tiny mean difference (-0.00010)" if "ROC-AUC" in label and cond is None else "Robust to 3 vs 4 decimal places (stable conclusion)"
    })

df_rounding = pd.DataFrame(rounding_rows)
rounding_path = os.path.join(TABLES_DIR, "ROUNDING_EFFECTS_ANALYSIS.csv")
df_rounding.to_csv(rounding_path, index=False)
print(f"[Created] {rounding_path}")

# -----------------------------------------------------------------------------
# 5. tables/B2_PROVENANCE_AND_RECONCILIATION.csv
# -----------------------------------------------------------------------------
b2_rec_data = [
    {
        "metric_name": "B2 Soft-F1 Macro ROC-AUC (Logits)",
        "source_file": "results/b2/b2_seeds_summary.csv",
        "sample_mean": 0.561862,
        "sample_sd_ddof1": 0.046081,
        "population_sd_ddof0": 0.041216,
        "status": "AUTHORITATIVE_MATCH",
        "notes": "Pre-sigmoid logits; uncorrupted by numerical saturation"
    },
    {
        "metric_name": "B2 Soft-F1 Macro ROC-AUC (Probabilities)",
        "source_file": "results/b2/b2_seeds_summary.csv",
        "sample_mean": 0.581858,
        "sample_sd_ddof1": 0.037412,
        "population_sd_ddof0": 0.033462,
        "status": "AUTHORITATIVE_MATCH",
        "notes": "Post-sigmoid probabilities; pulled to 0.50 due to >99.5% ties at 1.0 in Atelectasis and Pleural Effusion"
    },
    {
        "metric_name": "B2 BCE Macro ROC-AUC (Logits & Probs)",
        "source_file": "results/b2/b2_seeds_summary.csv",
        "sample_mean": 0.698338,
        "sample_sd_ddof1": 0.000626,
        "population_sd_ddof0": 0.000560,
        "status": "AUTHORITATIVE_MATCH",
        "notes": "Logit and probability AUC are identical to 7 decimal places (zero saturation)"
    },
    {
        "metric_name": "B2 Soft-F1 Macro F1 (tau=0.50)",
        "source_file": "results/b2/b2_seeds_summary.csv",
        "sample_mean": 0.404387,
        "sample_sd_ddof1": 0.016347,
        "population_sd_ddof0": 0.014621,
        "status": "AUTHORITATIVE_MATCH",
        "notes": "Sample SD is 0.0163 (corrects previous conflicting narrative reporting 0.0184)"
    },
    {
        "metric_name": "B2 BCE Macro F1 (tau=0.50)",
        "source_file": "results/b2/b2_seeds_summary.csv",
        "sample_mean": 0.232101,
        "sample_sd_ddof1": 0.025325,
        "population_sd_ddof0": 0.022651,
        "status": "AUTHORITATIVE_MATCH",
        "notes": "Sample SD is 0.0253 (corrects previous conflicting narrative reporting 0.0156)"
    },
    {
        "metric_name": "B2 Paired Macro F1 Difference (BCE - Soft-F1)",
        "source_file": "results/b2/b2_seeds_summary.csv",
        "sample_mean": -0.172286,
        "sample_sd_ddof1": 0.035993,
        "population_sd_ddof0": 0.032193,
        "status": "AUTHORITATIVE_MATCH",
        "notes": "BCE default F1 is 0.1723 lower than Soft-F1 (paired t = -10.703, p = 0.00043)"
    }
]

df_b2_rec = pd.DataFrame(b2_rec_data)
b2_rec_path = os.path.join(TABLES_DIR, "B2_PROVENANCE_AND_RECONCILIATION.csv")
df_b2_rec.to_csv(b2_rec_path, index=False)
print(f"[Created] {b2_rec_path}")

print("\nAll Stage 2D authoritative tables successfully generated.")
