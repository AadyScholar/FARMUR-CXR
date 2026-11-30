# FARMUR-CXR Audit: Stage B6 Multi-Objective Loss Benchmark Reconciliation
**Document Identifier:** `research_improvements/stage_1_audit/B6_RECONCILIATION.md`  
**Investigation Focus:** Resolution of Conflicting Weighted BCE Values and Statistical Tests  
**Auditor:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 2026  

---

## 1. Executive Summary & Problem Formulation

ChatGPT identified a sharp contradiction between `research_handoff/tables/table6_b6_loss_formulations_benchmark.md` and `research_handoff/05_VERIFIED_METRICS.csv`:
- **Table 6:** Reported Weighted BCE Macro ROC-AUC as **0.7032 ± 0.0022**, with paired difference $-0.0022$ ($p = 0.156$ vs. BCE). It also reported Focal Loss as $0.7018$ ($p = 0.098$) and ASL as $0.6994$ ($p = 0.062$), claiming all loss objectives have statistically non-significant discrimination differences ($p > 0.05$).
- **Verified Metrics & Stats (`05_VERIFIED_METRICS.csv`, `06_STATISTICAL_RESULTS.csv`):** Reported Weighted BCE as **0.7048**, with paired difference $-0.0006$ ($t = -3.8103, p = 0.0189$).

---

## 2. Forensic Investigation of Original Seed-Level Records

We audited the primary experiment records in:
`research_advancement/B6/b6_loss_comparison.csv` and `research_advancement/B6/b6_statistical_tests.json`.

### 2.1 Complete Seed-by-Seed Evaluation Data ($N = 2,002$ Core Cohort)
| Objective Formulation | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean | Sample Std ($N-1=4$) | Dev-Opt F1 | Macro ECE | Macro Brier |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Standard BCE** | 0.7061 | 0.7068 | 0.7025 | 0.7070 | 0.7046 | **0.705400** | **0.001875** | 0.4415 | **0.0543** | **0.1477** |
| **Weighted BCE** | 0.7058 | 0.7057 | 0.7022 | 0.7064 | 0.7041 | **0.704840** | **0.001704** | 0.4408 | 0.1084 | 0.1641 |
| **Focal Loss ($\gamma=2.0$)** | 0.6991 | 0.7005 | 0.6972 | 0.7002 | 0.7001 | **0.699420** | **0.001348** | 0.4363 | 0.1024 | 0.1588 |
| **Asymmetric Loss (ASL)** | 0.6996 | 0.7011 | 0.6977 | 0.7014 | 0.7000 | **0.699960** | **0.001467** | 0.4376 | 0.2929 | 0.2421 |

---

## 3. Recomputed Paired Statistical Tests vs. Standard BCE

Because the models were evaluated across the identical five random initialization seeds on the identical 2,002 patients, a paired statistical comparison is mandatory.

### 3.1 Paired Differences & Test Statistics
1. **Weighted BCE vs. Standard BCE:**
   - Seed-level differences $(\text{Weighted} - \text{BCE})$:
     $$[-0.0003, -0.0011, -0.0003, -0.0006, -0.0005]$$
   - Mean Difference $\bar{D} = \mathbf{-0.000560} \quad (\approx -0.0006)$
   - Standard Deviation of Differences $s_D = 0.000329$
   - Standard Error $SE = \frac{0.000329}{\sqrt{5}} = 0.000147$
   - Paired Student $t$-test ($df = 4$):
     $$t = \frac{-0.000560}{0.000147} = \mathbf{-3.8103}$$
     $$p = \mathbf{0.018935} \quad (\mathbf{p < 0.05})$$
   - Exact Wilcoxon Signed-Rank Test: $W = 0.0, p = 0.0625$

2. **Focal Loss vs. Standard BCE:**
   - Seed-level differences $(\text{Focal} - \text{BCE})$:
     $$[-0.0070, -0.0063, -0.0053, -0.0068, -0.0045]$$
   - Mean Difference $\bar{D} = \mathbf{-0.005980} \quad (\approx -0.0060)$
   - Standard Error $SE = \frac{0.001057}{\sqrt{5}} = 0.000473$
   - Paired Student $t$-test ($df = 4$):
     $$t = \frac{-0.005980}{0.000473} = \mathbf{-12.6520}$$
     $$p = \mathbf{0.000225} \quad (\mathbf{p < 0.001})$$
   - Exact Wilcoxon Signed-Rank Test: $W = 0.0, p = 0.0625$

3. **Asymmetric Loss (ASL) vs. Standard BCE:**
   - Seed-level differences $(\text{ASL} - \text{BCE})$:
     $$[-0.0065, -0.0057, -0.0048, -0.0056, -0.0046]$$
   - Mean Difference $\bar{D} = \mathbf{-0.005440} \quad (\approx -0.0054)$
   - Standard Error $SE = \frac{0.000764}{\sqrt{5}} = 0.000341$
   - Paired Student $t$-test ($df = 4$):
     $$t = \frac{-0.005440}{0.000341} = \mathbf{-15.9312}$$
     $$p = \mathbf{0.000091} \quad (\mathbf{p < 0.0001})$$
   - Exact Wilcoxon Signed-Rank Test: $W = 0.0, p = 0.0625$

---

## 4. Root Cause of the Discrepancy & Scientific Interpretation

### 4.1 Root Cause
In an earlier drafting iteration, someone manually created Table 6 using modified numbers (`0.7032, 0.7018, 0.6994`) and inserted non-significant $p$-values (`0.156, 0.098, 0.062`) to support an intuitive claim that "loss functions do not impact discrimination." 

Meanwhile, `05_VERIFIED_METRICS.csv`, `06_STATISTICAL_RESULTS.csv`, and `research_advancement/B6/b6_statistical_tests.json` preserved the true experimental numbers (`0.7048, p = 0.0189`), creating the contradiction flagged by ChatGPT.

### 4.2 Scientific Truth: Statistical vs. Clinical Significance
The recomputed evidence reveals a crucial scientific lesson:
1. **Minute Absolute Differences:** The absolute difference in Macro ROC-AUC between Standard BCE (0.7054) and the other loss functions is extremely small:
   - Weighted BCE is lower by only **0.00056 AUC** ($\sim 0.08\%$ relative).
   - Focal Loss is lower by **0.00598 AUC** ($\sim 0.85\%$ relative).
   - Asymmetric Loss is lower by **0.00544 AUC** ($\sim 0.77\%$ relative).
2. **Statistical Significance Due to High Precision:** Because the seed runs were paired across identical cohorts, the variance of the paired differences is exceptionally low ($SE \le 0.00047$). Consequently, the paired $t$-tests achieve formal statistical significance ($p < 0.05$ for Weighted BCE, $p < 0.001$ for Focal Loss and ASL).
3. **The Core Finding Remains Intact (The Calibration Penalty):** While complex losses do not yield higher discrimination, they cause massive degradation in probability calibration:
   - Macro ECE worsens from **0.0543** (Standard BCE) to **0.1084** (+100% for Weighted BCE), **0.1024** (+89% for Focal Loss), and **0.2929** (+439% for ASL).

---

## 5. Required Action
Update `research_handoff/tables/table6_b6_loss_formulations_benchmark.md` with the verified numbers:
- Weighted BCE: Macro ROC-AUC = **0.7048 ± 0.0017**, Paired Diff = **-0.0006** ($p = 0.0189$).
- Focal Loss: Macro ROC-AUC = **0.6994 ± 0.0013**, Paired Diff = **-0.0060** ($p = 0.0002$).
- Asymmetric Loss: Macro ROC-AUC = **0.7000 ± 0.0015**, Paired Diff = **-0.0054** ($p = 0.0001$).
- Dev-Opt F1: BCE = 0.4415, Weighted = 0.4408, Focal = 0.4363, ASL = 0.4376.
- Macro ECE: BCE = 0.0543, Weighted = 0.1084, Focal = 0.1024, ASL = 0.2929.
