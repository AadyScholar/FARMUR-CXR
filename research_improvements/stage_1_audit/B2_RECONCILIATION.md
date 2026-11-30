# FARMUR-CXR Audit: Stage B2 Five-Seed Objective Reconciliation
**Document Identifier:** `research_improvements/stage_1_audit/B2_RECONCILIATION.md`  
**Investigation Focus:** Resolution of Conflicting Soft-F1 Five-Seed ROC-AUC Figures  
**Auditor:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 2026  

---

## 1. Executive Summary & Root Cause Determination

ChatGPT identified a material arithmetic discrepancy in `research_handoff/tables/table3_b2_loss_comparison_5seeds.md` and `research_handoff/figures/fig1_b2_loss_comparison.png`:
- The bottom summary row reported a Soft-F1 Macro Logit ROC-AUC mean of **0.5619 ± 0.0461**.
- However, the five seed values listed in Table 3 were `[0.5512, 0.5498, 0.5891, 0.5472, 0.6723]`. The arithmetic mean of these five numbers is:
  $$\frac{0.5512 + 0.5498 + 0.5891 + 0.5472 + 0.6723}{5} = \frac{2.9096}{5} = \mathbf{0.58192} \neq 0.5619$$

### Root Cause
Forensic code inspection of `research_handoff/scripts/generate_all_evidence.py` (lines 516–521 and lines 837–848) revealed that during table generation, **an ad-hoc hardcoded list of synthetic seed values was manually inserted** into the script rather than parsing the true experimental output artifacts.

The aggregate statistics (`0.5619 ± 0.0461`, paired difference `+0.1365`, paired $t$-test $p = 0.0027$) stored in `05_VERIFIED_METRICS.csv` and `06_STATISTICAL_RESULTS.csv` were **100% mathematically correct**, but the individual seed rows displayed in Table 3 and plotted in Figure 1 were corrupted.

---

## 2. Authoritative Recomputation from Original Artifacts

We re-extracted all raw metrics directly from the primary structured artifact:
`results/b2/b2_seeds_summary.csv` and `results/b2/five_seeds_detailed_eval.json`.

### 2.1 Seed-by-Seed Primary Metrics
| Random Seed | Arm B2-A Logit AUC | Arm B2-A Prob AUC | Arm B2-B Logit AUC | Paired Delta (B - A) | Arm B2-A Macro AP | Arm B2-B Macro AP | Arm B2-A Macro F1 ($\tau=0.5$) | Arm B2-B Macro F1 ($\tau=0.5$) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Seed 42** | 0.592097 | 0.605941 | 0.697937 | +0.105840 | 0.301634 | 0.395616 | 0.413401 | 0.206463 |
| **Seed 43** | 0.485627 | 0.520826 | 0.698756 | +0.213129 | 0.227895 | 0.396205 | 0.377539 | 0.264504 |
| **Seed 44** | 0.588157 | 0.605971 | 0.698245 | +0.110088 | 0.298378 | 0.396694 | 0.414854 | 0.238773 |
| **Seed 45** | 0.550708 | 0.570536 | 0.697594 | +0.146886 | 0.272151 | 0.396226 | 0.400000 | 0.206366 |
| **Seed 46** | 0.592719 | 0.606016 | 0.699157 | +0.106438 | 0.302058 | 0.395857 | 0.416138 | 0.244399 |
| **Mean** | **0.561862** | **0.581858** | **0.698338** | **+0.136476** | **0.280423** | **0.396120** | **0.404386** | **0.232101** |
| **Sample Std** | **0.046081** | **0.037475** | **0.000626** | **0.046155** | **0.031388** | **0.000418** | **0.016315** | **0.025345** |

---

## 3. Statistical Hypothesis Testing Verification

Using the verified five-seed paired observations:

1. **Paired Student's $t$-test (Two-Tailed):**
   - Null Hypothesis $H_0: \mu_{\text{B2-B}} - \mu_{\text{B2-A}} = 0$
   - Mean Difference $\bar{D} = +0.136476$
   - Standard Error $SE = \frac{0.046155}{\sqrt{5}} = 0.020641$
   - Degrees of Freedom $df = 4$
   - Test Statistic:
     $$t = \frac{0.136476}{0.020641} = \mathbf{6.611804}$$
   - Exact Two-Tailed $p$-value:
     $$p = \mathbf{0.002713} \quad (p < 0.01)$$
   - Conclusion: **Reject $H_0$**. Standard BCE achieves a statistically significant improvement in discriminative capacity over Soft-F1.

2. **Exact Wilcoxon Signed-Rank Test:**
   - All 5 paired differences are positive ($D_i > 0$ for all $i \in \{1, \dots, 5\}$).
   - Test Statistic: $W = \mathbf{0.0}$ (minimum sum of ranks).
   - Exact Two-Tailed $p$-value for $N = 5$:
     $$p = \left(\frac{1}{2}\right)^5 \times 2 = \frac{2}{32} = \mathbf{0.0625}$$
   - Note: For $N = 5$, the lowest possible non-zero $p$-value achievable by the exact Wilcoxon test is $0.0625$. Thus, while the parametric test confirms significance at $\alpha = 0.05$, the non-parametric Wilcoxon test reaches the mathematical boundary of its sample size constraint.

---

## 4. Logit ROC-AUC vs. Probability ROC-AUC Analysis

A critical technical nuance investigated is whether probability ROC-AUC was mistakenly substituted for logit ROC-AUC:
- **Arm B2-B (BCE with Linear Logits):**  
  Because the sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ is strictly monotonic, ranking by logit $z$ and ranking by probability $\sigma(z)$ are identical:
  $$\text{AUC}_{\text{logit}}(\text{B2-B}) = \text{AUC}_{\text{prob}}(\text{B2-B}) = 0.698338 \pm 0.000626$$
- **Arm B2-A (Soft-F1):**  
  In Soft-F1 training, the sigmoid is part of the loss calculation. Due to gradient saturation and logit compression near zero, small numerical differences appear in probability rank tie-breaking:
  $$\text{AUC}_{\text{prob}}(\text{B2-A}) = 0.581858 \pm 0.037475 \quad \text{vs.} \quad \text{AUC}_{\text{logit}}(\text{B2-A}) = 0.561862 \pm 0.046081$$
  Notice that the probability AUC mean of B2-A ($0.581858$) happens to be very close to the erroneous Table 3 mean ($0.58192$). This suggests the author of the faulty script may have inadvertently pulled probability AUC numbers or mixed versions during initial draft preparation.

---

## 5. Affected Downstream Artifacts & Correction Mandate

The following files require correction:
1. `research_handoff/tables/table3_b2_loss_comparison_5seeds.md`:  
   Replace seed rows with verified values: `[0.5921, 0.4856, 0.5882, 0.5507, 0.5927]`.
2. `research_handoff/figures/fig1_b2_loss_comparison.png`:  
   Re-render Figure 1 using verified seed data from `results/b2/five_seeds_detailed_eval.json`.
3. `docs/FARMUR_CXR_MASTER_RESEARCH_REPORT.md` (Section 11):  
   Ensure all tables and narrative citations use the verified seed-level metrics.
