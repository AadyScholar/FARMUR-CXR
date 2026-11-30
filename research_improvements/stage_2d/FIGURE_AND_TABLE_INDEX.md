# FARMUR-CXR — Stage 2D: Figure and Table Index

This document provides a comprehensive index of all authoritative publication figures and structured CSV tables generated for Stage 2D. Each entry includes caption details, underlying source data files, sample sizes, and scientific interpretation.

---

## 1. Index of High-Resolution Publication Figures (300 DPI)

All figures are located in [`research_improvements/stage_2d/figures/`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/):

### Figure 1: Five-Seed Robustness Under White-Box Gradient Attacks
- **File:** [`fig1_five_seed_robustness.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/fig1_five_seed_robustness.png) (284 KB, 300 DPI)
- **Panels:**
  - *(A) Five-Seed Robustness: ROC-AUC Under Attack:* Mean $\pm$ SD bar plots with individual seed scatter points comparing Model A (Baseline) and Model B (Fast-AT) under Clean, FGSM ($\epsilon=4/255$), and PGD-10 ($\epsilon=4/255, \alpha=1/255$) conditions.
  - *(B) Five-Seed Robustness: Precision-Recall AUC:* Corresponding PR-AUC degradation across all 3 conditions.
- **Primary Source File:** `research_improvements/stage_2c/FIVE_SEED_ADVERSARIAL_RESULTS.csv`
- **Sample Cohort:** Standardized evaluation subset ($N = 500$ radiographs, 166 patients, zero training leakage).
- **Key Takeaway:** Demonstrates that both models collapse under white-box pixel attacks ($\text{AUC} \sim 0.05 - 0.06$). Fast-AT does not confer adversarial robustness on a frozen backbone, with Fast-AT yielding slightly lower attacked AUC than Baseline.

### Figure 2: Independent Development-Set Threshold Sweeps and Decision Utility
- **File:** [`fig2_threshold_decision_utility.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/fig2_threshold_decision_utility.png) (436 KB, 300 DPI)
- **Panels:**
  - *(A) Independent Dev-Set Threshold Sweeps:* F1 score trajectories as a function of decision threshold $\tau \in [0.01, 0.80]$ across all 5 pathologies on the patient-disjoint development set ($N=26,870$).
  - *(B) Decision Utility Across Threshold Regimes:* Test-set ($N=2,002$) Macro F1 comparison under Universal $\tau = 0.50$, Cross-Applied Baseline thresholds ($\tau_A$), and Model-Specific Development-Optimized thresholds ($\tau_A$ on A, $\tau_B$ on B).
- **Primary Source Files:** `research_improvements/stage_2c/B4_DEV_THRESHOLD_SWEEP.csv` and `research_improvements/stage_2c/B4_THRESHOLD_COMPARISON.csv`
- **Sample Cohort:** Dev set ($N = 26,870$) for sweeps; Core test cohort ($N = 2,002$) for decision utility evaluation.
- **Key Takeaway:** Resolves the historical clean F1 reduction by proving that Model B achieves decision utility parity ($F_1 = 0.4410$ vs $0.4414$) when evaluated under its native calibrated thresholds.

### Figure 3: Pathology-Specific Discrimination and Decision Utility Parity
- **File:** [`fig3_per_class_5seed_vulnerability.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/fig3_per_class_5seed_vulnerability.png) (276 KB, 300 DPI)
- **Panels:**
  - *(A) Pathology-Specific Discrimination:* 5-seed mean Clean ROC-AUC for Atelectasis, Cardiomegaly, Consolidation, Edema, and Pleural Effusion for Model A vs Model B.
  - *(B) Pathology-Specific Decision F1 Parity:* 5-seed mean Clean Macro F1 under development-optimized thresholds for each pathology.
- **Primary Source File:** `research_improvements/stage_2c/PER_CLASS_RESULTS.csv`
- **Sample Cohort:** Core test cohort ($N = 2,002$ radiographs).
- **Key Takeaway:** Shows close class-by-class parity between Baseline and Fast-AT across all 5 pathologies (Atelectasis AUC: $0.6698$ vs $0.6738$; Cardiomegaly AUC: $0.7818$ vs $0.7766$; Consolidation AUC: $0.6865$ vs $0.6866$; Edema AUC: $0.7933$ vs $0.7925$; Pleural Effusion AUC: $0.5957$ vs $0.5971$).

### Figure 4: Comprehensive Five-Seed Paired Differences Forest Plot
- **File:** [`fig4_paired_differences_forest.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/fig4_paired_differences_forest.png) (424 KB, 300 DPI)
- **Visual Structure:** Forest plot showing paired differences ($\bar{d} = \text{Model B} - \text{Model A}$) and 95% $t$-confidence intervals across all clean and adversarial metrics across the 5 training seeds ($\text{df} = 4, t_{\text{crit}} = 2.776$). Statistically significant metrics ($p < 0.05$) highlighted in orange; non-significant metrics in blue.
- **Primary Source File:** `research_improvements/stage_2d/AUTHORITATIVE_STATISTICAL_TESTS.csv`
- **Sample Cohort:** 5 independent random training seeds (Seeds 42, 43, 44, 45, 46).
- **Key Takeaway:** Authoritative visual summary of all statistical comparisons, confirming clean discrimination parity ($p = 0.83523$), clean F1 parity ($p = 0.21402$), significant sensitivity gain ($p = 0.00081$), calibration error reduction trend ($p = 0.09003$), and white-box attack collapse ($p_{\text{FGSM}} = 0.00249, p_{\text{PGD}} = 0.00603$).

---

## 2. Index of Authoritative CSV Data Tables

All tables are located in [`research_improvements/stage_2d/`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/) and [`research_improvements/stage_2d/tables/`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/tables/):

| Table Name | File Path | Number of Rows | Description & Role |
| :--- | :--- | :---: | :--- |
| **Authoritative Experiment Registry** | [`AUTHORITATIVE_EXPERIMENT_REGISTRY.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/AUTHORITATIVE_EXPERIMENT_REGISTRY.csv) | 15 rows | Comprehensive register of all project stages (B0–B9, P0, Stage 2B, Stage 2C) detailing questions, objectives, cohorts, seeds, defects, and verification status. |
| **Authoritative Metrics Table** | [`AUTHORITATIVE_METRICS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/AUTHORITATIVE_METRICS.csv) | 35 rows | Definitive metrics across all stages, including sample size, cohort definition, threshold policy, mean, and standard deviation. |
| **Authoritative Statistical Tests** | [`AUTHORITATIVE_STATISTICAL_TESTS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/AUTHORITATIVE_STATISTICAL_TESTS.csv) | 17 rows | All paired $t$-tests and Wilcoxon signed-rank tests across clean and adversarial conditions with exact unrounded $p$-values, degrees of freedom, and 95% CIs. |
| **Final Verification Results** | [`FINAL_VERIFICATION_RESULTS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/FINAL_VERIFICATION_RESULTS.csv) | 12 rows | Independent 12-point verification suite evaluating methodology, patient separation, statistical accuracy, and artifact integrity (12/12 PASS). |
| **Rounding Effects Analysis** | [`tables/ROUNDING_EFFECTS_ANALYSIS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/tables/ROUNDING_EFFECTS_ANALYSIS.csv) | 6 rows | Documentation of how 4-decimal, 3-decimal, and 2-decimal rounding affects test statistics and $p$-values. |
| **B2 Provenance & Reconciliation** | [`tables/B2_PROVENANCE_AND_RECONCILIATION.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/tables/B2_PROVENANCE_AND_RECONCILIATION.csv) | 6 rows | Reconciles B2 sample standard deviations ($\text{ddof}=1$) and logs the numerical saturation mechanism of Soft-F1. |
