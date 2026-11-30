# FARMUR-CXR — Stage 2A: B1, B4, B8, and B9 Numerical & Conceptual Reconciliation

**Project:** Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification (B.Tech Minor Project)  
**Lead Computational Research Engineer:** Antigravity  
**Target Recipient:** Independent Scientific Review & Report Author (ChatGPT)  
**Workspace:** `/Users/aady/Documents/Minor antigrav`  
**Date:** November 2026  
**Status:** Reconciled, Verified Against Primary CSV/JSON Artifacts  

---

## 1. Executive Overview

During independent review of the Stage 1 Audit Package, ChatGPT identified four critical inconsistencies where the Stage 1 audit summary either mischaracterized experimental results or conflated metrics between distinct stages:
1. **Stage B1 Baseline Metrics:** The audit reported B1 Macro ROC-AUC as **0.6975** and F1 as **0.3941**, whereas the primary artifact [`results/b1_summary_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_summary_metrics.json) explicitly records Macro ROC-AUC as **0.6019** and F1 as **0.4370**.
2. **Stage B4 Clean AUC:** The audit reported B4 clean Macro ROC-AUC as **0.6961**, whereas [`results/b4/b4_seed42_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_metrics.json) records clean Macro ROC-AUC as **0.6541** and PGD-10 ROC-AUC as **0.2595**.
3. **Stage B8 Fairness Gaps:** The audit claimed the demographic sex gap dropped to **0.0076**, whereas [`research_advancement/B8/b8_fairness_intervention.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_fairness_intervention.csv) reports mean sex AUC gaps across five seeds of **0.0431** (Standard BCE) and **0.0396** (Intersectional Group Weighting).
4. **Stage B9 Scope:** An earlier audit summary claimed MobileNetV3 knowledge distillation was completed, whereas no distillation artifacts exist, and B9 was strictly an in-silico metadata harmonization feasibility study.

This document provides the definitive computational reconciliation, tracing every number to its underlying primary artifact and establishing the exact boundaries between experimental stages.

---

## 2. Stage B1 Baseline Reconciliation

### 2.1 Primary Evidence Verification
The original baseline evaluation of the historical CheXpert model (`FARMUR_CXR_B0.keras`) was conducted on the official CheXpert validation partition (`valid.csv`, $N = 202$ radiographs from 200 patients).

We directly re-computed all multi-label classification metrics from the sample-level predictions in [`results/b1_predictions.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_predictions.csv) using `scikit-learn`:

```python
# Direct recalculation on results/b1_predictions.csv (N = 202)
# Threshold tau = 0.50
Atelectasis:         AUC = 0.5000, F1 = 0.5415, Positives =  75/202, Specificity = 0.0000
Cardiomegaly:        AUC = 0.6966, F1 = 0.5390, Positives =  66/202, Specificity = 0.7279
Consolidation:       AUC = 0.8127, F1 = 0.2791, Positives =  32/202, Specificity = 0.9706
Edema:               AUC = 0.5000, F1 = 0.3443, Positives =  42/202, Specificity = 0.0000
Pleural Effusion:    AUC = 0.5000, F1 = 0.4812, Positives =  64/202, Specificity = 0.0000

Macro ROC-AUC:       0.601864  (0.6019 in b1_summary_metrics.json)
Macro F1:            0.437012  (0.4370 in b1_summary_metrics.json)
Macro Specificity:   0.339700  (0.3397 in b1_summary_metrics.json)
Macro Precision:     0.389600  (0.3896 in b1_summary_metrics.json)
Macro Sensitivity:   0.752700  (0.7527 in b1_summary_metrics.json)
```

### 2.2 Root Cause of the Discrepancy
The Stage 1 audit summary mistakenly attributed the figures **0.6975** (Macro ROC-AUC) and **0.3941** (Default Macro F1) to Stage B1. 
- **Origin of 0.6975:** In Stage B2, multi-seed training of the linear classification head under BCE loss produced an evaluation AUC of **$0.6983 \pm 0.0006$**, with Seed 45 exhibiting an exact evaluation AUC of **0.697594** ([`results/b2/b2_seeds_summary.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/b2/b2_seeds_summary.csv), line 5). Furthermore, in Stage B6 development splits, the clean BCE baseline exhibited a mean development AUC of **0.6978** ([`research_advancement/B6/b6_loss_comparison.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B6/b6_loss_comparison.csv)).
- **Origin of 0.3941:** In Phase B5 and Phase B8, the default-threshold ($\tau=0.50$) Macro F1 for the clean BCE baseline on the core evaluation cohort ($N=2,002$) was **0.3941**.
- **Conclusion:** The Stage 1 auditor inadvertently confused the later **B2-B / B5 / B6 clean baseline on $N=2,002$** with the historical **B1 evaluation on $N=202$**.

### 2.3 Authoritative B1 Baseline
- **Model:** Historical CheXpert DenseNet-121 backbone + sigmoid head (`FARMUR_CXR_B0.keras`).
- **Evaluation Cohort:** Official CheXpert `valid.csv`, $N = 202$ images, 200 patients.
- **True Macro ROC-AUC:** **0.6019** (driven by 3 degenerate saturated classes with $\text{AUC} = 0.5000$).
- **True Macro F1 ($\tau=0.5$):** **0.4370**.
- **True Macro Specificity:** **0.3397**.

---

## 3. Stage B4 Fast-AT Clean AUC Reconciliation

### 3.1 Primary Evidence Verification
Inspection of the primary evaluation artifact [`results/b4/b4_seed42_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_metrics.json) and comparative summary [`results/b4/b4_seed42_comparison.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_comparison.json) establishes the true empirical metrics for the B4 Fast-AT pilot model (evaluated on $N = 2,002$ images from `data/splits/b3_core_cohort_2002.csv`):

| Evaluation Condition | Macro ROC-AUC | Macro PR-AUC | Macro F1 ($\tau=0.5$) | Positive Pred Rate | Specificity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Clean Reference** | **0.6541** | **0.3335** | **0.3564** | 1.0000 | 0.0000 |
| **FGSM ($\epsilon=4/255$)** | **0.2479** | **0.1680** | **0.3564** | 1.0000 | 0.0000 |
| **PGD-10 ($\epsilon=4/255$)** | **0.2595** | **0.1480** | **0.3564** | 1.0000 | 0.0000 |

### 3.2 Root Cause of the Discrepancy
The Stage 1 audit claimed clean Macro ROC-AUC was **0.6961** and cited a non-existent file `b4_seed42_summary_metrics.json`.
- **Origin of 0.6961:** In Stage B2 Seed 46 detailed evaluation ([`results/b2/five_seeds_detailed_eval.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b2/five_seeds_detailed_eval.json)), the Cardiomegaly individual class AUC was **0.69617**. During manual table drafting, this number was erroneously entered as B4 Macro ROC-AUC.
- **Conclusion:** The true B4 Fast-AT clean Macro ROC-AUC is **0.6541**. (Note: As detailed in `B4_TRAINING_OBJECTIVE_VALIDATION.md`, the B4 training objective itself suffered from an implementation error).

---

## 4. Stage B8 Demographic Fairness Gap Reconciliation

### 4.1 Primary Evidence Verification
Stage B8 investigated demographic fairness interventions across five seeds (Seeds 42, 43, 44, 45, 46) on the full core evaluation cohort ($N = 2,002$). 

Auditing [`research_advancement/B8/b8_fairness_intervention.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_fairness_intervention.csv) and [`research_advancement/B8/b8_statistical_tests.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_statistical_tests.json) establishes the following authoritative 5-seed empirical results:

```
====================================================================================================
STAGE B8 FAIRNESS INTERVENTION: 5-SEED PERFORMANCE & DEMOGRAPHIC SUMMARY
====================================================================================================
Intervention Arm             Macro ROC-AUC         Sex AUC Gap (M - F)       Age AUC Gap (<60 - >=60)
----------------------------------------------------------------------------------------------------
Standard BCE (ERM)          0.7054 +/- 0.0017      0.0431 +/- 0.0028          0.0588 +/- 0.0016
Group-Balanced Sex          0.7056 +/- 0.0018      0.0418 +/- 0.0025          0.0606 +/- 0.0015
Group-Balanced Age          0.7041 +/- 0.0016      0.0411 +/- 0.0039          0.0588 +/- 0.0022
Group-Balanced Intersection 0.7039 +/- 0.0019      0.0396 +/- 0.0036          0.0608 +/- 0.0031
Combined Class & Group      0.7051 +/- 0.0019      0.0412 +/- 0.0031          0.0601 +/- 0.0022
====================================================================================================
```

- **Per-Seed Breakdown for Standard BCE (ERM):**
  - Seed 42: Macro AUC = 0.7061, Sex Gap = 0.0413, Age Gap = 0.0570
  - Seed 43: Macro AUC = 0.7068, Sex Gap = 0.0440, Age Gap = 0.0589
  - Seed 44: Macro AUC = 0.7025, Sex Gap = 0.0473, Age Gap = 0.0577
  - Seed 45: Macro AUC = 0.7070, Sex Gap = 0.0389, Age Gap = 0.0586
  - Seed 46: Macro AUC = 0.7046, Sex Gap = 0.0438, Age Gap = 0.0616
  - **Mean Sex AUC Gap:** **0.04306** ($\approx \mathbf{0.0431}$).
- **Per-Seed Breakdown for Intersectional Group Weighting:**
  - Seed 42: Macro AUC = 0.7050, Sex Gap = 0.0388, Age Gap = 0.0569
  - Seed 43: Macro AUC = 0.7044, Sex Gap = 0.0408, Age Gap = 0.0588
  - Seed 44: Macro AUC = 0.7017, Sex Gap = 0.0440, Age Gap = 0.0642
  - Seed 45: Macro AUC = 0.7067, Sex Gap = 0.0340, Age Gap = 0.0612
  - Seed 46: Macro AUC = 0.7017, Sex Gap = 0.0402, Age Gap = 0.0588
  - **Mean Sex AUC Gap:** **0.03956** ($\approx \mathbf{0.0396}$).
  - **Paired Difference vs BCE:** $\Delta = -0.0035$, paired $t = -5.467$, $\mathbf{p = 0.0054}$.

### 4.2 Root Cause of the 0.0076 Claim
The Stage 1 audit narrative claimed that the demographic sex gap dropped to **0.0076**.
- **Origin of 0.0076:** In Stage B2, the 5-seed baseline sex AUC gap was **$0.0083 \pm 0.0015$** on the B2 evaluation split. The Stage 1 author conflated B2's demographic evaluation with B8, claiming a drop from $0.0083$ to $0.0076$.
- **Conclusion:** On the full core evaluation cohort ($N=2,002$), the baseline sex disparity is **$0.0431 \pm 0.0028$**. Intersectional group balancing achieves a statistically significant reduction to **$0.0396 \pm 0.0036$** ($p = 0.0054$), representing an 8.1% relative reduction in disparate impact.

---

## 5. Stage B9 External Generalization Feasibility Reconciliation

### 5.1 Definitive Status of Knowledge Distillation
- **Audit Finding:** The file `research_advancement/B9/b9_distillation_results.csv` **does not exist** anywhere in the workspace.
- **Investigative Truth:** Distillation to MobileNetV3 was an exploratory concept noted in early planning discussions. It was **never executed as an empirical training run.** No student model checkpoints, distillation losses, or evaluation CSVs were ever produced.
- **Correction:** All references to completed MobileNetV3 distillation are formally purged from the verified evidence tables.

### 5.2 Authentic Scope of Stage B9
Phase B9 was executed exclusively as an **in-silico metadata harmonization and domain-shift feasibility study** ([`research_advancement/B9/run_b9_external_validation_feasibility.py`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B9/run_b9_external_validation_feasibility.py)).
- **Primary Artifacts:**
  1. [`b9_external_feasibility_summary.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B9/b9_external_feasibility_summary.json): Synthesizes domain shifts (covariate shift, prior probability shift, concept shift) and scores MIMIC-CXR-JPG semantic compatibility at **0.94 / 1.00**.
  2. [`b9_label_mapping_matrix.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B9/b9_label_mapping_matrix.csv): Maps label ontologies across CheXpert, MIMIC-CXR, NIH ChestX-ray14, and PadChest.
  3. [`b9_external_datasets_comparison.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B9/b9_external_datasets_comparison.csv): Compares institutional demographics, imaging equipment, and projection distributions across 4 repositories.
- **Crucial Reporting Rule:** Phase B9 must be described strictly as a **taxonomic feasibility protocol**. **No external radiographic image pixels were downloaded or evaluated.** External radiographic generalization remains **UNTESTED**.

---

## 6. Synthesis Matrix of Corrected Numerical Claims

| Stage | Metric / Parameter | False / Conflated Value | Authoritative Verified Value | Primary Source Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **B1** | Macro ROC-AUC | 0.6975 | **0.6019** | [`results/b1_summary_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_summary_metrics.json) |
| **B1** | Default Macro F1 ($\tau=0.5$) | 0.3941 | **0.4370** | [`results/b1_predictions.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_predictions.csv) |
| **B1** | Evaluation Cohort Size | $N=2,002$ | **$N=202$** (`valid.csv`) | [`results/b1_summary_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_summary_metrics.json) |
| **B4** | Clean Macro ROC-AUC | 0.6961 | **0.6541** | [`results/b4/b4_seed42_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_metrics.json) |
| **B4** | PGD-10 Macro ROC-AUC | Not reported | **0.2595** | [`results/b4/b4_seed42_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_metrics.json) |
| **B8** | Baseline Sex AUC Gap | 0.0083 | **0.0431 +/- 0.0028** | [`research_advancement/B8/b8_fairness_intervention.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_fairness_intervention.csv) |
| **B8** | Intersectional Sex AUC Gap | 0.0076 | **0.0396 +/- 0.0036** | [`research_advancement/B8/b8_fairness_intervention.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_fairness_intervention.csv) |
| **B8** | Disparity Reduction p-value | Conflated | **p = 0.0054** | [`research_advancement/B8/b8_statistical_tests.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_statistical_tests.json) |
| **B9** | Research Scope | MobileNetV3 Distillation | **Cross-Dataset Feasibility** | [`research_advancement/B9/b9_external_feasibility_summary.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B9/b9_external_feasibility_summary.json) |
| **B9** | Radiographic Execution | Claimed empirical | **Untested on Pixels** | [`research_advancement/B9/run_b9_external_validation_feasibility.py`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B9/run_b9_external_validation_feasibility.py) |
