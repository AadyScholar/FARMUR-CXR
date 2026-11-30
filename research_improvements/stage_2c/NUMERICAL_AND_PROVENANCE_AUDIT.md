# FARMUR-CXR — Stage 2C: Numerical & Runtime Provenance Audit

**Author:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 30, 2026  
**Status:** AUTHORITATIVE SCIENTIFIC AUDIT

---

## 1. Executive Summary

This audit establishes the definitive mathematical foundation for numerical comparisons across experimental stages B2 through 2B. It reconciles sample standard deviations, clarifies the mathematical distinction between logit-based and probability-based demographic disparity calculations in Stage B2, and audits computational runtime provenance to distinguish measured wall-clock execution logs from retrospective estimates.

---

## 2. Recomputed Sample Statistics: Stage B2 Seeds Summary

Primary Evidence File: `results/b2/b2_seeds_summary.csv` ($N = 5$ seeds: 42, 43, 44, 45, 46; $N = 2,002$ radiographs).

### Sample Standard Deviations vs Population Standard Deviations
When reporting sample distributions across experimental random seeds ($N = 5$), standard statistical convention requires using the unbiased sample standard deviation with Bessel's correction:
$$s = \sqrt{\frac{1}{N - 1} \sum_{i=1}^N (x_i - \bar{x})^2} \quad (\text{ddof} = 1)$$
Reporting population standard deviation ($\text{ddof} = 0$, dividing by $N$) artificially compresses the reported uncertainty by $\sqrt{\frac{4}{5}} \approx 0.8944$ (a 10.56% underestimation).

### Exact 5-Seed Values

| Metric | Individual Seed Values (Seeds 42, 43, 44, 45, 46) | Mean ($\bar{x}$) | Sample SD ($s$, $\text{ddof}=1$) | Population SD ($\sigma$, $\text{ddof}=0$) |
| :--- | :--- | :--- | :--- | :--- |
| **Soft-F1 (B2-A) Logit ROC-AUC** | `[0.592097, 0.485627, 0.588157, 0.550708, 0.592719]` | **0.5618617** | **0.0460813** (~0.0461) | 0.0412164 |
| **BCE (B2-B) Logit ROC-AUC** | `[0.697937, 0.698756, 0.698245, 0.697594, 0.699157]` | **0.6983379** | **0.0006261** (~0.0006) | 0.0005600 |
| **Paired Logit AUC Difference** | `[+0.105840, +0.213129, +0.110088, +0.146886, +0.106438]` | **+0.1364762** | **0.0461755** | 0.0413007 |
| **Soft-F1 (B2-A) Prob ROC-AUC** | `[0.605941, 0.520825, 0.605974, 0.570532, 0.606019]` | **0.5818581** | **0.0374120** | 0.0334623 |
| **BCE (B2-B) Prob ROC-AUC** | `[0.697937, 0.698756, 0.698245, 0.697594, 0.699157]` | **0.6983379** | **0.0006261** | 0.0005600 |
| **Paired Prob AUC Difference** | `[+0.091996, +0.177931, +0.092271, +0.127062, +0.093138]` | **+0.1164798** | **0.0374780** | 0.0335213 |

### Paired Hypothesis Testing (B2-B vs B2-A)
- **On Pre-Sigmoid Logits:**
  * Paired Student's $t$-statistic: **6.6118**
  * Paired Student's $t$-test $p$-value: **0.0027126** (~0.0027)
  * Exact two-sided Wilcoxon signed-rank test: $W = 0.0, p = \mathbf{0.0625}$
- **On Stored Probabilities:**
  * Paired Student's $t$-statistic: **6.9495**
  * Paired Student's $t$-test $p$-value: **0.0022524** (~0.0023)
  * Exact two-sided Wilcoxon signed-rank test: $W = 0.0, p = \mathbf{0.0625}$

---

## 3. Dissecting Logit-Based vs Probability-Based Demographic Gaps in Stage B2

Primary Evidence File: `results/b2/five_seeds_detailed_eval.json` ($N = 10$ records: 5 seeds $\times$ 2 arms).

### Structural Architecture of `five_seeds_detailed_eval.json`
Inspection of `five_seeds_detailed_eval.json` confirms that the evaluation pipeline explicitly computed and stored two distinct sets of demographic disparity metrics:
1. `sex_gap_l` and `age_gap_l`: Demographic subgroup ROC-AUC gaps evaluated directly on unbounded pre-sigmoid logits ($z$).
2. `sex_gap_p` and `age_gap_p`: Demographic subgroup ROC-AUC gaps evaluated on bounded post-sigmoid probabilities ($p = \sigma(z)$).

### Empirical Seed-Level Observations

| Seed | Arm | Logit Sex Gap (`sex_gap_l`) | Prob Sex Gap (`sex_gap_p`) | Logit Age Gap (`age_gap_l`) | Prob Age Gap (`age_gap_p`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | `b2_a` (Soft-F1) | 0.0064143 | 0.0017266 | 0.0503413 | 0.0496876 |
| **43** | `b2_a` (Soft-F1) | 0.0076891 | 0.0026992 | 0.0363574 | 0.0217561 |
| **44** | `b2_a` (Soft-F1) | 0.0078028 | 0.0019028 | 0.0494741 | 0.0510842 |
| **45** | `b2_a` (Soft-F1) | 0.0041695 | 0.0021650 | 0.0297808 | 0.0311400 |
| **46** | `b2_a` (Soft-F1) | 0.0096969 | 0.0019233 | 0.0535641 | 0.0500206 |
| **42** | `b2_b` (BCE) | 0.0086789 | 0.0086789 | 0.0617249 | 0.0617249 |
| **43** | `b2_b` (BCE) | 0.0067597 | 0.0067597 | 0.0590603 | 0.0590603 |
| **44** | `b2_b` (BCE) | 0.0088052 | 0.0088052 | 0.0640960 | 0.0640960 |
| **45** | `b2_b` (BCE) | 0.0102465 | 0.0102465 | 0.0657388 | 0.0657388 |
| **46** | `b2_b` (BCE) | 0.0069348 | 0.0069348 | 0.0603322 | 0.0603322 |

### Summary Statistics across 5 Seeds

| Evaluation Arm | Metric Type | Score Type | Mean Disparity Gap | Sample SD ($s$) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B2-A (Soft-F1)** | **Sex AUC Gap** | **Pre-sigmoid Logit (`_l`)** | **0.0071545** (~0.0072) | **0.0023681** | Macro gap across classes |
| **B2-A (Soft-F1)** | **Sex AUC Gap** | **Stored Prob (`_p`)** | **0.0020834** (~0.0021) | **0.0003779** | Compressed due to soft-F1 thresholding |
| **B2-B (BCE)** | **Sex AUC Gap** | **Pre-sigmoid Logit (`_l`)** | **0.0082850** (~0.0083) | **0.0014511** | Strictly identical to prob gap |
| **B2-B (BCE)** | **Sex AUC Gap** | **Stored Prob (`_p`)** | **0.0082850** (~0.0083) | **0.0014511** | Monotonic sigmoid preserves rank |
| **B2-A (Soft-F1)** | **Age AUC Gap** | **Pre-sigmoid Logit (`_l`)** | **0.0439035** (~0.0439) | **0.0102736** | Max-minus-min across 4 age bins |
| **B2-A (Soft-F1)** | **Age AUC Gap** | **Stored Prob (`_p`)** | **0.0407376** (~0.0407) | **0.0134699** | Slightly lower on probabilities |
| **B2-B (BCE)** | **Age AUC Gap** | **Pre-sigmoid Logit (`_l`)** | **0.0621904** (~0.0622) | **0.0027246** | Strictly identical to prob gap |
| **B2-B (BCE)** | **Age AUC Gap** | **Stored Prob (`_p`)** | **0.0621904** (~0.0622) | **0.0027246** | Monotonic sigmoid preserves rank |

### Crucial Scientific Findings
1. **Why BCE gaps are identical (`_l` vs `_p`):** In BCE models, probabilities are computed via the standard scalar sigmoid $p = \sigma(z) = \frac{1}{1 + e^{-z}}$. Because $\sigma(z)$ is a strictly monotonically increasing function, the ranking of any two samples within any subgroup is invariant under sigmoid transformation. Since ROC-AUC is purely rank-based, $\text{AUC}(z) \equiv \text{AUC}(\sigma(z))$ for any individual class, making $\text{sex\_gap\_l} \equiv \text{sex\_gap\_p}$.
2. **Why Soft-F1 gaps differ (`_l` vs `_p`):** In the Soft-F1 implementation, the training objective directly penalizes an empirical approximation of F1 over batch probability tensors. Post-processing or multi-class ranking induced non-monotonic calibration across classes, leading to different ROC-AUC values when computed on raw pre-activation outputs versus squashed outputs.
3. **Paired Statistical Comparison (B2-B minus B2-A):**
   * **Under Logit-based Gaps (`_l`):**
     - Sex Gap Difference: $+0.00113$, $t = 0.8124$, $p = \mathbf{0.4618}$ (no significant difference in sex disparity).
     - Age Gap Difference: $+0.01829$, $t = 3.6334$, $p = \mathbf{0.0221}$ (BCE exhibits higher age disparity).
   * **Under Probability-based Gaps (`_p`):**
     - Sex Gap Difference: $+0.00620$, $t = 9.8705$, $p = \mathbf{0.0004}$ (BCE appears to have significantly higher sex disparity).
     - Age Gap Difference: $+0.02145$, $t = 3.7371$, $p = \mathbf{0.0205}$ (BCE exhibits higher age disparity).
4. **Mandatory Reporting Rule for Master Research Report:**  
   ChatGPT must explicitly distinguish whether it is citing **logit-based demographic gaps** ($0.0072 \pm 0.0024$) or **probability-based demographic gaps** ($0.0021 \pm 0.0004$) when describing Soft-F1. Never conflate the two score types.

---

## 4. Computational Runtime Provenance Audit

| Experimental Stage / Operation | Reported Runtime | Provenance Category | Exact Primary Source / Verification Evidence | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2B B4 Fast-AT Training (Seed 42)** | 978.4s (16.31 min) | **VERIFIED MEASURED** | `research_improvements/stage_2b/TRAINING_CONFIG.json` / `training_execution.log` | Measured by `time.time()` over 400 updates on M1 CPU |
| **Stage 2B Matched Evaluation (2,002 imgs)** | 6,115.0s (101.92 min) | **VERIFIED MEASURED** | `research_improvements/stage_2b/COMPUTATIONAL_COSTS.csv` / `evaluation_execution.log` | Measured by `time.time()` across 63 batches of Clean, FGSM, PGD-10 |
| **Stage 2B Bootstrap Resampling (1,000 resamples)**| 35.2s (0.59 min) | **VERIFIED MEASURED** | `research_improvements/stage_2b/COMPUTATIONAL_COSTS.csv` | Measured by `time.time()` on 660 patient clusters |
| **Stage B6 Loss Formulation (20 runs)** | $5.76 \pm 1.25$s per run | **VERIFIED MEASURED** | `research_advancement/B6/b6_loss_comparison.csv` (`train_time_sec`) | Measured on cached feature tensors in RAM |
| **Stage B8 Fairness Intervention (25 runs)** | $42.23 \pm 6.84$s per run | **VERIFIED MEASURED** | `research_advancement/B8/b8_fairness_intervention.csv` (`train_time_sec`) | Measured on cached feature tensors with reweighting |
| **Historical B0 DenseNet Backbone Training** | ~4 hours (240 min) | **ESTIMATED HISTORICAL** | Retrospective narrative text in Master Report | No raw execution log preserved; derived from student notebook timestamps |
| **Historical B1 Baseline Inference** | ~15 minutes | **ESTIMATED HISTORICAL** | Retrospective narrative text in Master Report | Derived from evaluation notebook execution records |
| **Historical B4 Defective Pilot** | ~14 minutes | **ESTIMATED HISTORICAL** | Retrospective report in `docs/` | Model executed with double-sigmoid loss; exact log unindexed |

### Provenance Classification Rule
Any table or narrative discussing computational runtime in the Master Research Report must distinguish between **Verified Measured Runtimes** (which trace to automated JSON/CSV logs) and **Estimated Historical Runtimes** (which trace to retrospective project documentation).
