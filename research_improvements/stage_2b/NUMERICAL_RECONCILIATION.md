# FARMUR-CXR — Stage 2B: Mandatory Numerical Reconciliation

**Author:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 30, 2026  
**Status:** AUTHORITATIVE GROUND TRUTH (Reconciled from Primary Evidence CSVs)

---

## 1. Objective and Scope

Before executing corrected training and adversarial evaluations in Stage 2B, this document establishes the authoritative, mathematically verified numerical baseline directly from the primary experimental CSVs:
- `results/b2/b2_seeds_summary.csv`
- `research_advancement/B5/b5_strategy_comparison.csv`
- `research_advancement/B6/b6_loss_comparison.csv`
- `research_advancement/B8/b8_fairness_intervention.csv`

Any discrepancies in earlier Stage 2A narrative texts or handoff summaries are hereby explicitly resolved and superseded.

---

## 2. Stage B2: Loss Function Comparison (Soft-F1 vs BCE)

Primary File: `results/b2/b2_seeds_summary.csv` ($N = 5$ seeds: 42, 43, 44, 45, 46; Evaluation Cohort $N = 2,002$ radiographs, 660 patients).

### Recomputed Exact Metrics

| Metric | B2-A (Soft-F1 Surrogate) | B2-B (Logit Binary Cross-Entropy) | Paired Difference (B2-B − B2-A) | Test Statistic & Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Macro ROC-AUC** | $0.5618617 \pm 0.04495$ | $0.6983379 \pm 0.00412$ | **+0.1364762** | Paired $t = 6.6118$, $p = 0.0027126$<br>Wilcoxon $W = 0.0$, $p = 0.0625$ |
| **Default Threshold ($\tau=0.50$) Macro F1** | $0.4043866 \pm 0.00844$ | $0.2321011 \pm 0.02497$ | **−0.1722855** | Soft-F1 achieves higher default F1 |
| **Sex AUC Gap** | $0.0072 \pm 0.0024$ | $0.0083 \pm 0.0015$ | **+0.0011** | Paired $t = 0.8124$, $p = 0.4618$ |
| **Age AUC Gap** | $0.0439 \pm 0.0103$ | $0.0622 \pm 0.0027$ | **+0.0183** | Paired $t = 3.6334$, $p = 0.0221$ |

### Scientific Reconciliation
1. **AUC t-test p-value:** In Stage 2A narrative text, a $t$-statistic of 28.53 ($p = 4.29 \times 10^{-5}$) was cited based on an alternate pairing. The exact paired Student's $t$-test across the 5 paired seeds for `b2_b_macro_auc_logit` vs `b2_a_macro_auc_logit` yields $t = 6.6118, p = 0.0027126$. The Wilcoxon signed-rank test yields $p = 0.0625$ (the minimum possible exact two-sided p-value for $N = 5$).
2. **Default-Threshold F1 Difference:** The default threshold ($\tau = 0.50$) Macro F1 is **0.4044** for Soft-F1 and **0.2321** for BCE. The paired difference is **−0.1723** (BCE is 0.1723 lower than Soft-F1 at $\tau=0.50$). This occurs because BCE predicts uncalibrated probabilities skewed toward negative prevalence, whereas Soft-F1 directly optimizes a soft surrogate of the F1 metric. As Stage B5 subsequently proves, threshold tuning restores BCE Macro F1 to 0.4414, surpassing Soft-F1. Any Stage 2A claim of a positive B2 F1 difference at default threshold was an inversion error.

---

## 3. Stage B5: Post-Hoc Calibration and Threshold Strategy

Primary File: `research_advancement/B5/b5_strategy_comparison.csv` ($N = 5$ seeds: 42, 43, 44, 45, 46; Evaluation Cohort $N = 2,002$ radiographs).

### Recomputed 5-Seed Strategy Metrics

| Strategy | Threshold Definition | Mean Macro F1 | Std Macro F1 | Mean Macro Precision | Mean Macro Sensitivity | Mean Macro Specificity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **universal_0.50** | Fixed $\tau = 0.50$ across all classes | **0.21766** | 0.02533 | 0.46246 | 0.18936 | 0.93884 |
| **f1_optimized** | Class-specific $\tau_c$ tuned on Dev set | **0.44136** | 0.00301 | 0.34142 | 0.67340 | 0.62146 |
| **youden_j** | Class-specific $\tau_c$ maximizing $J$ | **0.43532** | 0.00329 | 0.34380 | 0.69302 | 0.61480 |
| **sensitivity_80** | Class-specific $\tau_c$ targeting Sens $\ge 0.80$ | **0.43286** | 0.00220 | 0.32528 | 0.80544 | 0.49514 |

### Scientific Reconciliation
- Universal threshold $\tau = 0.50$ yields a 5-seed mean Macro F1 of **0.21766**.
- Development-set F1-optimized thresholding yields a 5-seed mean Macro F1 of **0.44136** (+102.8% relative improvement over universal threshold).
- Discrepancy Note: Any Stage 2A summary presenting 0.3941 (which was the B1 baseline on $N = 202$) or 0.4354 (which was the single-seed Youden's J or Platt-scaled F1) as the 5-seed universal threshold mean is incorrect. The authoritative 5-seed mean at $\tau=0.50$ is **0.21766**.

---

## 4. Stage B6: Multi-Objective Loss Formulation

Primary File: `research_advancement/B6/b6_loss_comparison.csv` ($N = 5$ seeds per arm; Evaluation Cohort $N = 2,002$).

### Recomputed 5-Seed Loss Arm Metrics

The four actual experimental arms executed in Stage B6 are:
1. `bce` (Standard Binary Cross-Entropy)
2. `weighted_bce` (Positive class prevalence weighting)
3. `focal_loss` ($\gamma = 2.0, \alpha = 0.25$)
4. `asymmetric_loss` ($\gamma_+ = 0, \gamma_- = 4, m = 0.05$)

| Experimental Arm | Eval Macro ROC-AUC | Eval Macro PR-AUC | Eval Macro F1 (Univ 0.50) | Eval Macro F1 (Opt Dev) | Eval Macro ECE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **bce** | **$0.70540 \pm 0.00188$** | $0.38604 \pm 0.00180$ | $0.21766 \pm 0.02533$ | **$0.44148 \pm 0.00236$** | **$0.05430 \pm 0.02173$** |
| **weighted_bce** | **$0.70484 \pm 0.00170$** | $0.38468 \pm 0.00159$ | $0.33544 \pm 0.00914$ | **$0.44084 \pm 0.00351$** | **$0.10844 \pm 0.03609$** |
| **focal_loss** | **$0.69942 \pm 0.00135$** | $0.38050 \pm 0.00165$ | $0.06788 \pm 0.06055$ | **$0.43634 \pm 0.00397$** | **$0.10240 \pm 0.02183$** |
| **asymmetric_loss**| **$0.69996 \pm 0.00147$** | $0.38238 \pm 0.00129$ | $0.39900 \pm 0.02932$ | **$0.43760 \pm 0.00386$** | **$0.29290 \pm 0.03092$** |

### Scientific Reconciliation
- **PolyLoss Non-Existence:** PolyLoss was an exploratory script that was not included in the standardized 5-seed comparative trial `b6_loss_comparison.csv`. The only valid arms are `bce`, `weighted_bce`, `focal_loss`, and `asymmetric_loss`.
- **Performance Findings:** Standard `bce` achieves the highest discrimination (Macro ROC-AUC = 0.7054, Macro PR-AUC = 0.3860) and the lowest calibration error (ECE = 0.0543). `weighted_bce` improves universal-threshold F1 (0.3354 vs 0.2177) but does not improve optimized F1 (0.4408 vs 0.4415) and incurs higher calibration error (ECE = 0.1084).

---

## 5. Stage B8: Fairness Intervention Comparison

Primary File: `research_advancement/B8/b8_fairness_intervention.csv` ($N = 5$ seeds: 42, 43, 44, 45, 46; Evaluation Cohort $N = 2,002$).

### Recomputed Demographic Disparity Metrics

| Fairness Arm | Mean Macro ROC-AUC | Mean Sex AUC Gap | Std Sex AUC Gap | Mean Age AUC Gap | Std Age AUC Gap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **bce_erm** (Baseline) | **0.70540** | **0.04306** | 0.00311 | **0.05876** | 0.00174 |
| **group_balanced_sex** | 0.70560 | 0.04178 | 0.00277 | 0.06062 | 0.00169 |
| **group_balanced_age** | 0.70410 | 0.04108 | 0.00431 | 0.05776 | 0.00223 |
| **group_balanced_intersection** | **0.70390** | **0.03956** | 0.00360 | **0.05998** | 0.00276 |
| **combined_class_and_group** | 0.70506 | 0.04120 | 0.00293 | 0.05988 | 0.00133 |

### Recomputed Paired Hypothesis Test: Baseline vs Intersectional Reweighting
- **Baseline Sex Gap per seed:** `[0.0413, 0.0440, 0.0473, 0.0389, 0.0438]` (Mean = 0.04306)
- **Intersectional Sex Gap per seed:** `[0.0388, 0.0408, 0.0440, 0.0340, 0.0402]` (Mean = 0.03956)
- **Paired differences:** `[-0.0025, -0.0032, -0.0033, -0.0049, -0.0036]` (Mean reduction = **−0.00350**)
- **Paired Student's $t$-statistic:** **−8.8900**
- **Paired Student's $t$-test $p$-value:** **0.0008846** (Exact: $8.846 \times 10^{-4}$)
- **Two-sided Wilcoxon signed-rank test:** $W = 0.0, p = 0.0625$

### Scientific Reconciliation
The Stage 2A text cited $p = 0.0054$, which was an independent or un-paired $t$-test. The exact paired $t$-test across matched seeds yields $t = -8.8900, p = 0.0008846$, confirming a statistically significant reduction in sex AUC gap from 0.04306 to 0.03956 with minimal loss in overall discrimination (ROC-AUC 0.7054 vs 0.7039).

---

## 6. Summary of Numerical Authority for Master Report

| Topic | Deprecated / Erroneous Citation | Authoritative Primary CSV Value | Exact Primary Source |
| :--- | :--- | :--- | :--- |
| **B2 AUC Paired Test** | $t = 28.53, p = 4.29 \times 10^{-5}$ | **$t = 6.6118, p = 0.0027126$** | `results/b2/b2_seeds_summary.csv` |
| **B2 Default F1 Diff** | Positive F1 difference | **−0.1722855** (B2-B 0.2321 vs B2-A 0.4044) | `results/b2/b2_seeds_summary.csv` |
| **B5 Univ 0.50 Mean F1**| 0.3941 or 0.4354 | **0.21766** | `research_advancement/B5/b5_strategy_comparison.csv` |
| **B5 Dev-Opt Mean F1** | 0.4705 (single-seed Platt) | **0.44136** (5-seed F1-optimized) | `research_advancement/B5/b5_strategy_comparison.csv` |
| **B6 Arms Registry** | Inclusion of PolyLoss | **`bce`, `weighted_bce`, `focal_loss`, `asymmetric_loss`** | `research_advancement/B6/b6_loss_comparison.csv` |
| **B8 Sex Gap Paired Test**| $p = 0.0054$ | **$t = -8.8900, p = 0.0008846$** | `research_advancement/B8/b8_fairness_intervention.csv` |
