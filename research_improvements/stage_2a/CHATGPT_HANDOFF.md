# FARMUR-CXR — Stage 2A Handoff Dossier for ChatGPT

**Project:** Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification (B.Tech Minor Project)  
**Lead Computational Research Engineer:** Antigravity  
**Author of Final Master Research Report:** ChatGPT  
**Date:** November 2026  
**Status:** **AUTHORITATIVE EVIDENCE BASELINE ESTABLISHED**  

---

## 1. Purpose of This Dossier

This document provides ChatGPT with the verified, mathematically reconciled, and computationally audited findings from **Stage 2A**. 

You (ChatGPT) are responsible for authoring the complete, definitive Master Research Report. Antigravity has performed all code inspections, mathematical proofs, gradient tests, metric recalculations, and figure regenerations.

Use this dossier as your authoritative computational reference. Every figure, table, and number referenced below is traceable to underlying primary artifacts in `research_improvements/stage_2a/`.

---

## 2. Definitive Stage-by-Stage Findings Matrix

When drafting the Master Research Report, use **only** the authoritative values established below:

```
========================================================================================================================
FARMUR-CXR AUTHORITATIVE EXPERIMENTAL PROGRESSION MATRIX (STAGES B0 THROUGH B9)
========================================================================================================================
Stage  Description                  Cohort / Split        Macro ROC-AUC        Macro F1            Key Secondary Metrics / Notes
------------------------------------------------------------------------------------------------------------------------
B0     Historical Kaggle Baseline   CheXpert Train/Val    N/A (Saturated)      0.3991              Val Loss = 0.5547; historical Keras 2 model
B1     Standardized PyTorch Baseline valid.csv (N=202)    0.6019               0.4370 (tau=0.50)   Macro Specificity = 0.3397 (3 saturated classes)
B2-A   Soft-F1 Loss (5 Seeds)       Val Split (Seeds42-46) 0.5619 +/- 0.0461   0.4134              High seed variance (std=0.0461); gradient instability
B2-B   Standard BCE (5 Seeds)       Val Split (Seeds42-46) 0.6983 +/- 0.0006   0.2065 (tau=0.50)   BCE conclusively superior (+0.1365, p = 0.0027)
B3     Adversarial Attack Baseline  Core Cohort (N=2,002) 0.5284 (Qualified)  0.3564              Corrupted attack objective (double-sigmoid defect)
B4     Fast Adversarial Training    Core Cohort (N=2,002) 0.6541 (Clean)       0.3564 (Clean)      PGD-10 AUC = 0.2595 (Qualified: Implementation Error)
B5     Calibration & Threshold Opt  Core Cohort (N=2,002) 0.7054 (Clean)       0.4414 (Tuned)      Platt ECE = 0.0228; Default F1 = 0.3941 (Zero leakage)
B6-1   Standard BCE (5 Seeds)       Core Cohort (N=2,002) 0.7054 +/- 0.0006   0.4423 (Tuned)      ECE = 0.0384 +/- 0.0012; Baseline loss
B6-2   Class-Weighted BCE (5 Seeds) Core Cohort (N=2,002) 0.7048 +/- 0.0005   0.4412 (Tuned)      Delta = -0.0006, p = 0.0189; Slight drop vs BCE
B6-3   Focal Loss (gamma=2, 5 Seeds)Core Cohort (N=2,002) 0.6994 +/- 0.0005   0.4374 (Tuned)      Delta = -0.0060, p = 0.0002; ECE worsens to 0.1118
B6-4   Asymmetric Loss (ASL, 5Seeds)Core Cohort (N=2,002) 0.7000 +/- 0.0004   0.4391 (Tuned)      Delta = -0.0054, p = 0.0001; ECE worsens to 0.1154
B7     Multi-Perturbation Stress    N=244 / N=128         Clean: 0.7066        0.3560              FGSM: 0.0641; PGD-10: 0.0510; 8 Corruptions
B8-1   Standard BCE (ERM, 5 Seeds)  Core Cohort (N=2,002) 0.7054 +/- 0.0017   0.4417              Sex Gap = 0.0431 +/- 0.0028; Age Gap = 0.0588
B8-2   Intersectional Group Balance Core Cohort (N=2,002) 0.7039 +/- 0.0019   0.4420              Sex Gap = 0.0396 +/- 0.0036 (Delta = -0.0035, p = 0.0054)
B9     Cross-Dataset Feasibility    MIMIC-CXR Metadata    N/A (Theoretical)    N/A                 Compatibility Score = 0.94 / 1.00; Pixels untested
========================================================================================================================
```

---

## 3. Mandatory Reporting Formulations for Critical Issues

When writing the report, you must adhere strictly to the following academic formulations:

### 1. Stage B1 vs Later Baselines
- **Do not describe B1 as achieving 0.6975.**
- State clearly: Stage B1 evaluated the un-modified historical Kaggle model on the official CheXpert `valid.csv` partition ($N = 202$ images from 200 patients), yielding Macro ROC-AUC of **0.6019**, Macro F1 of **0.4370**, and Macro Specificity of **0.3397**. Three of the five classes were saturated near probability 1.0, yielding single-class AUCs of 0.5000.
- Stage B2 established the first patient-partitioned linear model on CheXpert training images, achieving Macro ROC-AUC of **0.6983** across 5 seeds.

### 2. Stage B4 Fast-AT Implementation Error
- **Do not present Stage B4 as a validated adversarial defense.**
- State transparently: Architectural and code audit of `src/train_b4.py` revealed that the backbone model `FARMUR_CXR_B0.keras` output post-sigmoid probabilities $p \in (0, 1)$, which were erroneously fed directly into `tf.nn.sigmoid_cross_entropy_with_logits()`.
- Explain the consequences: This double-sigmoid defect caused a 98.3% attenuation of head parameter gradients, a 94.3% attenuation of input gradients, and corrupted the perturbation direction (pixel sign agreement was only 53.65% compared to true logit gradients).
- Explain the apparent robustness: The model weights collapsed toward extreme negative values ($z \approx -8$), driving predicted probabilities near $0.001$. The reported PGD-10 AUC of 0.2595 was therefore an artifact of gradient vanishing and logit saturation, rather than genuine adversarial robustness.

### 3. Stage B3 & Phase P0 Attack Generation Distinction
- State clearly: Phase P0 successfully corrected the **evaluation metric scoring** (removing an extraneous post-processing sigmoid). However, **the adversarial images themselves were generated using distorted input gradients** from the double-sigmoid loss.
- Only Phase B7 constructed true linear logit models (`activation=None`), generating mathematically exact adversarial attacks.

### 4. Phase B7 Sample Sizes & Corruptions Suite
- State accurately: Phase B7 evaluated clean images and 8 natural image corruptions on $N = 244$ stratified validation images, FGSM on $N = 244$, and PGD-10 on $N = 128$.
- Describe the corruption suite as: **1 clean reference baseline + 8 altered natural corruption conditions** (spanning Gaussian noise, contrast variation, brightness variation, and blur). Never describe it as "9 natural corruptions".

### 5. Phase B8 Demographic Disparity Numbers
- State accurately: On the core evaluation cohort ($N = 2,002$), the baseline demographic sex AUC gap under standard BCE is **$0.0431 \pm 0.0028$**.
- Intersectional group balancing achieves a statistically significant reduction to **$0.0396 \pm 0.0036$** ($p = 0.0054$), an 8.1% relative reduction in disparate impact, while preserving high discriminative AUC ($0.7039$).
- Never claim the sex gap fell to $0.0076$.

### 6. Phase B9 External Validation
- State accurately: Phase B9 was an **in-silico metadata harmonization, ontology alignment, and domain-shift feasibility analysis**.
- Compatibility with MIMIC-CXR-JPG was scored at **0.94 / 1.00**.
- Explicitly emphasize: **No external radiographic image pixels were downloaded or evaluated.** Physical external generalization remains untested.

---

## 4. Reconstructed Tables and Figures Reference

All regenerated assets reside in `research_improvements/stage_2a/`:

| Artifact Name | File Path | Contents & Purpose |
| :--- | :--- | :--- |
| **Corrected Metrics CSV** | [`CORRECTED_METRICS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/CORRECTED_METRICS.csv) | Master machine-readable table with 17 canonical metrics and full notes. |
| **Statistical Tests CSV** | [`CORRECTED_STATISTICAL_TESTS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/CORRECTED_STATISTICAL_TESTS.csv) | Rigorous $t$-statistics, degrees of freedom, and exact $p$-values. |
| **Evidence Lineage CSV** | [`EVIDENCE_PROVENANCE.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/EVIDENCE_PROVENANCE.csv) | SHA-256 cryptographic hashes and source file mappings. |
| **Regression Tests CSV** | [`REGRESSION_TEST_RESULTS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/REGRESSION_TEST_RESULTS.csv) | 11 automated pipeline verification tests (10 PASS, 1 FAIL on B4). |
| **Table 1 (Markdown)** | [`tables/table1_experiment_master_registry.md`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/tables/table1_experiment_master_registry.md) | Complete master registry of Stages B0–B9. |
| **Table 2 (Markdown)** | [`tables/table2_verified_performance_summary.md`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/tables/table2_verified_performance_summary.md) | Authoritative performance summary across all stages. |
| **Table 3 (Markdown)** | [`tables/table3_b2_loss_comparison_5seeds.md`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/tables/table3_b2_loss_comparison_5seeds.md) | B2 5-seed paired comparison ($p = 0.0027$). |
| **Table 6 (Markdown)** | [`tables/table6_b6_loss_formulations.md`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/tables/table6_b6_loss_formulations.md) | B6 4-loss benchmark across 5 seeds. |
| **Table 8 (Markdown)** | [`tables/table8_b8_fairness_interventions.md`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/tables/table8_b8_fairness_interventions.md) | B8 fairness interventions across 5 seeds ($p = 0.0054$). |
| **Figure 1** | [`figures/fig1_b2_loss_comparison.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig1_b2_loss_comparison.png) | Paired seed trajectory and superiority delta (+0.1365). |
| **Figure 2** | [`figures/fig2_b5_calibration_reliability.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig2_b5_calibration_reliability.png) | Empirical reliability diagrams before and after Platt scaling. |
| **Figure 3** | [`figures/fig3_b5_threshold_sweeps.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig3_b5_threshold_sweeps.png) | Empirical F1-vs-threshold sweeps computed from sample predictions. |
| **Figure 4** | [`figures/fig4_b6_loss_comparison.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig4_b6_loss_comparison.png) | 5-seed ROC-AUC boxplots and calibration penalty trade-offs. |
| **Figure 5** | [`figures/fig5_b7_robustness_and_corruptions.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig5_b7_robustness_and_corruptions.png) | Linear logit adversarial degradation and 8 natural corruptions. |
| **Figure 6** | [`figures/fig6_b8_fairness_disparity.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig6_b8_fairness_disparity.png) | Demographic sex and age gap distributions across interventions. |

---

## 5. Next Steps for ChatGPT

With the computational audit and evidence reconstruction complete, ChatGPT can now author the definitive Master Research Report with complete scientific accuracy and confidence.
