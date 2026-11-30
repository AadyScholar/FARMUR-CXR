# FARMUR-CXR — Stage 2A Master Audit & Evidence Reconstruction Summary

**Project:** Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification (B.Tech Minor Project)  
**Lead Computational Research Engineer:** Antigravity  
**Target Recipient:** Independent Scientific Review & Report Author (ChatGPT)  
**Workspace:** `/Users/aady/Documents/Minor antigrav`  
**Date:** November 2026  
**Status:** **STAGE 2A COMPLETED.** Authoritative Pipeline Verification and Evidence Reconstructed.  

---

## 1. Executive Summary & Audit Mandate

Stage 2A was initiated following independent review by ChatGPT of the Stage 1 Audit Package. While Stage 1 successfully corrected several manual transcription errors, deeper computational auditing was required to:
1. Reconcile remaining numerical and conceptual discrepancies in **Stages B1, B4, B8, and B9**.
2. Perform a **rigorous mathematical and architectural audit of the Stage B4 Fast-AT training objective**.
3. Establish the **attack generation validity of historical Stage B3 and Phase P0**.
4. Audit the **attack mechanics, threshold anomalies, and corruption definitions of Phase B7**.
5. Reconstruct all research evidence and statistical tests **strictly from primary source artifacts without manual metric transcription**.
6. Regenerate all project figures **exclusively from authentic empirical data**.
7. Establish an **automated regression and consistency test suite**.

---

## 2. Key Computational Findings & Reconciliations

### 2.1 Stage B1 Baseline Reconciled
- **Primary Evidence:** In [`results/b1_summary_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_summary_metrics.json) and [`results/b1_predictions.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_predictions.csv), the historical CheXpert baseline evaluated on official `valid.csv` ($N = 202$) achieved **Macro ROC-AUC = 0.6019**, **Macro F1 = 0.4370**, and **Macro Specificity = 0.3397**.
- **Root Cause of Error:** Stage 1 mistakenly conflated B1 with the later **B2-B / B5 / B6 clean baseline on $N=2,002$** (which achieved $\text{AUC} \approx 0.6975-0.7061$ and default $\text{F1} = 0.3941$).
- **Resolution:** B1 is now strictly distinguished as the historical Kaggle model evaluation on $N=202$ ($\text{AUC} = 0.6019$), whereas B2-B represents the patient-partitioned linear model on $N=2,002$ ($\text{AUC} = 0.6983 \pm 0.0006$).

### 2.2 Stage B4 Fast-AT Clean AUC Reconciled
- **Primary Evidence:** In [`results/b4/b4_seed42_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_metrics.json), the B4 model achieved clean Macro ROC-AUC = **0.6541**, PR-AUC = **0.3335**, and PGD-10 ROC-AUC = **0.2595**.
- **Root Cause of Error:** Stage 1 cited clean ROC-AUC = $0.6961$ from a non-existent file `b4_seed42_summary_metrics.json`. That figure was an accidental transcription of a single-class AUC (Cardiomegaly) from B2 Seed 46.
- **Resolution:** B4 clean AUC is authoritative at **0.6541**.

### 2.3 Stage B8 Demographic Fairness Interventions Reconciled
- **Primary Evidence:** In [`research_advancement/B8/b8_fairness_intervention.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_fairness_intervention.csv) and [`b8_statistical_tests.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_statistical_tests.json), the 5-seed baseline sex AUC gap on $N=2,002$ is **$0.0431 \pm 0.0028$**. Intersectional group balancing achieves a statistically significant reduction to **$0.0396 \pm 0.0036$** ($p = 0.0054$).
- **Root Cause of Error:** Stage 1 claimed the sex gap dropped from $0.0083$ to $0.0076$, conflating the B2 5-seed sex gap ($0.0083 \pm 0.0015$) with B8.
- **Resolution:** The true demographic disparity on the core evaluation cohort is **0.0431 (BCE) $\to$ 0.0396 (Intersectional, $p = 0.0054$)**.

### 2.4 Stage B9 Scope Clarified
- **Primary Evidence:** The file `b9_distillation_results.csv` **does not exist**. Knowledge distillation was never run.
- **Resolution:** Phase B9 is established strictly as an **in-silico metadata harmonization and domain-shift feasibility study** ([`research_advancement/B9/b9_external_feasibility_summary.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B9/b9_external_feasibility_summary.json), score = 0.94 / 1.00). Radiographic generalization on physical external pixels remains **UNTESTED**.

---

## 3. Critical Verification of the B4 Fast-AT Training Objective

### Verdict: $\mathbf{IMPLEMENTATION\ ERROR}$
Our architectural and mathematical audit of [`src/train_b4.py`](file:///Users/aady/Documents/Minor%20antigrav/src/train_b4.py) and `FARMUR_CXR_B0.keras` definitively confirmed:
1. **The Model Outputs Probabilities:** The final Dense layer in `FARMUR_CXR_B0.keras` has `activation='sigmoid'`.
2. **The Loss Received Probabilities as Logits:** `train_b4.py` passed `model(x)` directly into `tf.nn.sigmoid_cross_entropy_with_logits()`.
3. **Severe Gradient Vanishing:** Head weight gradients were crushed to **1.68%** of their true mathematical magnitude.
4. **Corrupted Adversarial Perturbations:** Input gradients were crushed to **5.75%** of true magnitude, and pixel perturbation sign agreement with true logit attacks was only **53.65%** (statistically indistinguishable from coin flipping).
5. **Apparent Robustness Was An Artifact:** The apparent PGD-10 robustness of B4 was an artifact of extreme negative logit saturation ($z \approx -8$), probability collapse ($p \approx 0.001$), and gradient vanishing.
6. **Detailed Audit Report:** Full mathematical proofs and code comparisons are documented in [B4_TRAINING_OBJECTIVE_VALIDATION.md](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/B4_TRAINING_OBJECTIVE_VALIDATION.md).

---

## 4. Audit of B3 and P0 Adversarial Attack Validity

### Key Finding:
The double-sigmoid defect in historical B3 operated at **two distinct levels**:
1. At **evaluation time**, applying a redundant sigmoid to already-sigmoided outputs.
2. At **attack generation time**, computing input gradients through $\mathcal{L}(y, \sigma(p))$.

### Critical Distinction:
$$\mathbf{Phase\ P0\ re-scored\ evaluation\ metrics,\ but\ DID\ NOT\ regenerate\ the\ adversarial\ examples.}$$

The adversarial images in B3 and B4 remain sub-optimal. Only Phase B7 (`build_linear_model`) generated attacks using true unconstrained linear logits. Full analysis is documented in [B3_P0_ATTACK_VALIDITY_AUDIT.md](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/B3_P0_ATTACK_VALIDITY_AUDIT.md).

---

## 5. Audit of B7 Attacks, Thresholds, and Corruptions

1. **Linear Logit Attacks Verified:** B7 correctly constructed a linear classification head (`activation=None`), generating mathematically exact adversarial attacks.
2. **PGD-10 Inversion Explained:** The counterintuitive rise in B4 PGD-10 AUC from $0.0816$ ($\epsilon=1/255$) to $0.2283$ ($\epsilon=4/255$) was confirmed to be an artifact of testing a model with collapsed negative logits ($z \approx -8$) under an unconstrained linear head. Weak attacks failed due to gradient vanishing ($\sigma'(-8) \approx 0.0003$), while larger attacks randomly scrambled saturated outliers.
3. **Threshold Heuristic Unmasked:** The threshold vector `THRESH_DEV_OPT_B4 = [0.001, 0.001, 0.001, 0.001, 0.001]` was a manual workaround forced by B4's probability collapse. Even at $\tau = 0.001$, the model achieved Sensitivity = 0.0 and Macro F1 = 0.0.
4. **Natural Corruptions Formally Defined:** B7 tested **1 clean reference baseline + 8 altered natural corruption conditions** (spanning Gaussian noise, contrast variation, brightness variation, and blur). Clean is not a corruption. Full analysis in [B7_ATTACK_AND_THRESHOLD_AUDIT.md](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/B7_ATTACK_AND_THRESHOLD_AUDIT.md).

---

## 6. Reconstructed Evidence Package & Figures

All evidence tables and figures were regenerated directly from underlying primary CSV/JSON files using automated Python scripts without manual transcription:

1. **Data Artifacts:**
   - [`CORRECTED_METRICS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/CORRECTED_METRICS.csv) — 17 authoritative metrics across all stages.
   - [`CORRECTED_STATISTICAL_TESTS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/CORRECTED_STATISTICAL_TESTS.csv) — 5 rigorous paired statistical tests.
   - [`EVIDENCE_PROVENANCE.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/EVIDENCE_PROVENANCE.csv) — Complete cryptographic SHA-256 lineage tracking.
   - Tables in [`tables/`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/tables) — Tables 1, 2, 3, 6, 7, and 8 in both CSV and Markdown formats.
2. **Empirical Figures (Zero Synthetic Functions):**
   - [`fig1_b2_loss_comparison.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig1_b2_loss_comparison.png) — Real 5-seed paired comparison (BCE vs Soft-F1).
   - [`fig2_b5_calibration_reliability.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig2_b5_calibration_reliability.png) — Real empirical reliability diagrams across 5 classes before and after Platt scaling.
   - [`fig3_b5_threshold_sweeps.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig3_b5_threshold_sweeps.png) — Real empirical F1-vs-threshold sweeps computed from $N=2,002$ sample predictions.
   - [`fig4_b6_loss_comparison.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig4_b6_loss_comparison.png) — 5-seed ROC-AUC boxplots and ECE calibration trade-offs.
   - [`fig5_b7_robustness_and_corruptions.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig5_b7_robustness_and_corruptions.png) — True linear logit FGSM/PGD-10 curves and 8 natural corruption bars.
   - [`fig6_b8_fairness_disparity.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/figures/fig6_b8_fairness_disparity.png) — Real demographic disparity distributions across Sex and Age.

---

## 7. Automated Regression Test Suite

The automated test script [`src/run_regression_test_suite.py`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/scripts/run_regression_test_suite.py) executed 11 comprehensive checks:

```
================================================================================
REGRESSION TEST SUITE EXECUTION SUMMARY
================================================================================
[PASS] TEST_B1_MACRO_VS_CLASS: B1 Macro AUC (0.6019) & F1 (0.4370) match class means
[PASS] TEST_B2_5SEED_STATISTICS: B2 5-seed means match (B2-A: 0.5619, B2-B: 0.6983)
[PASS] TEST_B2_PAIRED_DIFFERENCE_PVAL: Paired t-test (p = 0.0027) & Wilcoxon (p = 0.0625)
[PASS] TEST_CHECKPOINT_IDENTIFICATION: Cryptographic SHA-256 match for B0, B2, and B4 ckpts
[PASS] TEST_PROBABILITY_VS_LOGIT_BOUNDS: Backbone model outputs post-sigmoid probabilities
[FAIL] TEST_B4_TRAINING_LOSS_COMPATIBILITY: Correctly detects B4 training objective defect
[PASS] TEST_B7_ATTACK_CONSTRAINTS: Linf attack budgets strictly enforced on cohorts
[PASS] TEST_B5_DEV_TEST_SEPARATION: Disjoint dev (N=26,870) and eval (N=2,002) partitions
[PASS] TEST_COHORT_AND_PATIENT_COUNTS: Exact N=2,002, 660 patients, 1,126 M, 876 F
[PASS] TEST_FIGURE_TO_DATA_CORRESPONDENCE: All 6 figures generated from authentic data
[PASS] TEST_REPRODUCIBLE_MANIFEST_INTEGRITY: EVIDENCE_PROVENANCE.csv cryptographically fingerprinted
================================================================================
TOTAL TESTS: 11 | PASS: 10 | FAIL: 1 (B4 Implementation Error) | NOT VERIFIABLE: 0
================================================================================
```

The single FAIL is the expected regression test failure confirming the B4 training defect. Full test records are saved in [`REGRESSION_TEST_RESULTS.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2a/REGRESSION_TEST_RESULTS.csv).

---

## 8. Summary of Results Readiness

1. **Fully Valid & Ready for Final Report Writing:**
   - **Stage B1 Baseline:** Macro ROC-AUC = 0.6019 on $N=202$.
   - **Stage B2 5-Seed Loss Comparison:** BCE conclusively superior to Soft-F1 ($+0.1365$, $p = 0.0027$).
   - **Phase B5 Calibration & Thresholds:** Platt scaling reduces ECE from 0.0543 to 0.0228; optimal thresholds raise Macro F1 from 0.3941 to 0.4414 (zero label leakage).
   - **Phase B6 Advanced Losses:** Weighted BCE achieves 0.7048 ($p = 0.0189$); Focal and ASL severely degrade calibration (ECE > 0.11).
   - **Phase B7 Stress Testing:** Valid linear logit evaluations on sub-cohorts ($N=244$ and $N=128$) against FGSM, PGD-10, and 8 corruptions.
   - **Phase B8 Demographic Fairness:** Intersectional group balancing statistically significantly reduces sex disparity from $0.0431$ to $0.0396$ ($p = 0.0054$).
   - **Phase B9 Feasibility Study:** In-silico metadata harmonization protocol established (feasibility score = 0.94).
2. **Qualified Findings (Requiring Explicit Context):**
   - **Stage B3:** Adversarial perturbations generated with distorted gradients from double-sigmoid loss; P0 fixed metric scoring, but attack images remain sub-optimal.
   - **Stage B4:** Fast-AT model trained with probabilities into `sigmoid_cross_entropy_with_logits`. Checkpoint and logs preserved, but results qualified as affected by the implementation error.
   - **Bootstrap B3/B4 Analysis:** Accurately reflects historical artifacts, but claims of genuine Fast-AT robustness over B3 must be qualified.

Stage 2A is formally complete.
