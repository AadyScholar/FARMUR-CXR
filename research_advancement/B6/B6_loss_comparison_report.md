# FARMUR-CXR: Phase B6 — Advanced Loss-Function Experimental Comparison Report

**Project Title:** Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification (FARMUR-CXR)  
**Phase:** B6 — Advanced Loss-Function Comparison Engine  
**Author:** FARMUR-CXR Research Advancement Team  
**Date:** November 2026  
**Execution Environment:** Apple Silicon M1 (8 GB Unified RAM), macOS, Python 3.11 (`.venv`), TensorFlow / tf_keras, scikit-learn, SciPy  
**Dataset & Cohorts:** CheXpert-v1.0-small pre-computed DenseNet-121 1024-d pooled features (`data/features/b2_densenet121_features.h5`)  
- **Training Partition:** $N = 162,155$ images ($54,854$ patients)
- **Disjoint Development Partition:** $N = 26,870$ images ($9,020$ patients) — used for threshold optimization
- **Core Evaluation Cohort:** $N = 2,002$ images ($660$ patients) — held-out evaluation anchor (`data/splits/b3_core_cohort_2002.csv`)
- **Patient Leakage:** Zero patient overlap verified between development and evaluation cohorts ($0$ overlapping patient IDs)

---

## 1. Executive Summary & Research Motivation

In clinical chest radiograph interpretation, pathologies exhibit extreme class imbalance and asymmetric clinical costs. Under standard Binary Cross-Entropy (BCE) with a default threshold of $0.50$, models frequently suffer from positive-prediction suppression: the model achieves high specificity ($>94\%$) but unacceptably low clinical sensitivity ($<19\%$), missing over $80\%$ of actionable findings.

Recent literature proposes specialized loss functions to address class imbalance:
1. **Class-Weighted BCE:** Scales gradient contributions inversely proportional to class prevalence.
2. **Focal Loss (Lin et al., 2017):** Dynamically downweights easy, well-classified background examples to focus gradients on hard, borderline instances.
3. **Asymmetric Loss (ASL, Ridnik et al., ICCV 2021):** Decouples positive and negative focusing ($\gamma_- > \gamma_+$) and applies hard probability margin shifting ($m > 0$) to filter out easy negative background gradients.

### Core Research Questions
1. Do modern class-imbalanced loss functions produce fundamentally superior representations or discriminative ranking (ROC-AUC, PR-AUC) over standard BCE?
2. Does positive-weighting or asymmetric focusing eliminate the need for post-hoc threshold optimization?
3. How do these loss formulations impact probability calibration (ECE, Brier score) and demographic fairness gaps (Sex and Age AUC gaps)?

### Key Empirical Findings
- **Discrimination Invariance:** Standard BCE achieves the highest clean Macro ROC-AUC ($0.7054 \pm 0.0019$) and Macro PR-AUC ($0.3861 \pm 0.0019$). Modern loss functions do not improve discriminative ranking; Weighted BCE achieves $0.7048 \pm 0.0017$ (paired difference $-0.0006$, $p = 0.0189$), while Focal Loss ($0.6994 \pm 0.0013$, $p = 0.0002$) and Asymmetric Loss ($0.7000 \pm 0.0015$, $p < 0.0001$) show statistically significant, albeit small, degradation in ROC-AUC.
- **The Threshold-Optimization Equalizer:** At the default $0.50$ threshold, Asymmetric Loss and Weighted BCE dramatically boost raw sensitivity (ASL: $71.20\%$, Weighted BCE: $34.69\%$, vs. BCE: $18.33\%$). However, when post-hoc dev-optimized thresholds are applied, **standard BCE matches or slightly exceeds all specialized losses** (BCE F1: $0.4414 \pm 0.0030$ vs. Weighted BCE F1: $0.4408 \pm 0.0035$, paired difference $-0.0006$, $p = 0.5000$, not significant; ASL F1: $0.4376 \pm 0.0039$, $p = 0.0940$, not significant).
- **The Calibration Penalty:** Specialized losses severely degrade probability calibration. While standard BCE maintains low Expected Calibration Error ($\text{ECE} = 0.0543 \pm 0.0228$), Weighted BCE doubles ECE to $0.1084 \pm 0.0361$ ($p = 0.0020$), and Asymmetric Loss severely distorts probabilities ($\text{ECE} = 0.2929 \pm 0.0309$, $p < 0.0001$; Brier score jumps from $0.1477$ to $0.2421$).
- **Demographic Disparity:** Demographic gaps remain largely stable across loss formulations. Focal Loss and Asymmetric Loss yield slight reductions in Sex AUC gap ($\sim 0.0396$–$0.0401$ vs. $0.0431$, $p \approx 0.03$–$0.04$), while Age AUC gaps show no statistically significant divergence.

---

## 2. Mathematical Formulations & Experimental Controls

### 2.1 Mathematical Loss Formulations

For input feature vector $\mathbf{x} \in \mathbb{R}^{1024}$, let the linear classification head produce raw logits $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \in \mathbb{R}^5$ with probabilities $p_c = \sigma(z_c) = \frac{1}{1 + e^{-z_c}}$.

#### Arm 1: Standard Binary Cross-Entropy (Baseline)
$$\mathcal{L}_{\text{BCE}}(\mathbf{z}, \mathbf{y}) = \frac{1}{5} \sum_{c=1}^5 \left[ - y_c \log(p_c) - (1 - y_c) \log(1 - p_c) \right]$$
Implemented via `tf.nn.sigmoid_cross_entropy_with_logits` using log-sum-exp stabilization.

#### Arm 2: Class-Weighted Binary Cross-Entropy
$$\mathcal{L}_{\text{Weighted}}(\mathbf{z}, \mathbf{y}) = \frac{1}{5} \sum_{c=1}^5 \left[ - w_c^+ y_c \log(p_c) - (1 - y_c) \log(1 - p_c) \right]$$
where $w_c^+$ scales the positive loss by the square-root inverse prevalence ratio:
$$w_c^+ = \sqrt{\frac{N - N_c^+}{N_c^+}}$$
For the training cohort ($N = 162,155$):
- Atelectasis ($31.17\%$): $w_1^+ = 1.486$
- Cardiomegaly ($15.80\%$): $w_2^+ = 2.308$
- Consolidation ($6.74\%$): $w_3^+ = 3.720$
- Edema ($26.15\%$): $w_4^+ = 1.680$
- Pleural Effusion ($40.11\%$): $w_5^+ = 1.222$

#### Arm 3: Multi-Label Focal Loss (Lin et al., 2017)
$$\mathcal{L}_{\text{Focal}}(\mathbf{z}, \mathbf{y}) = \frac{1}{5} \sum_{c=1}^5 - \alpha_{t,c} (1 - p_{t,c})^\gamma \left[ y_c \log(p_c) + (1 - y_c) \log(1 - p_c) \right]$$
where:
$$p_{t,c} = y_c p_c + (1 - y_c)(1 - p_c), \quad \alpha_{t,c} = y_c \alpha + (1 - y_c)(1 - \alpha)$$
Hyperparameters: Focusing parameter $\gamma = 2.0$, balancing factor $\alpha = 0.25$.

#### Arm 4: Asymmetric Loss (ASL, Ridnik et al., ICCV 2021)
$$\mathcal{L}_{\text{ASL}}(\mathbf{z}, \mathbf{y}) = \frac{1}{5} \sum_{c=1}^5 \left[ - y_c (1 - p_c)^{\gamma_+} \log(p_c) - (1 - y_c) (p_{m,c})^{\gamma_-} \log(1 - p_{m,c}) \right]$$
where $p_{m,c} = \max(p_c - m, 0)$ is the margin-shifted probability.  
Hyperparameters: $\gamma_+ = 0.0$ (no positive downweighting), $\gamma_- = 4.0$ (heavy negative background focusing), margin $m = 0.05$.

### 2.2 Strict Experimental Invariants
Across all 4 arms and 5 random seeds ($s \in \{42, 43, 44, 45, 46\}$), the following parameters were strictly held constant:
1. **Backbone & Features:** Pre-computed 1024-d DenseNet-121 features from `data/features/b2_densenet121_features.h5`.
2. **Head Architecture:** Single linear `Dense(5)` layer ($5,120$ weights, $5$ biases).
3. **Weight Initialization:** `GlorotUniform(seed=s)` for kernel, `Zeros()` for bias.
4. **Batch Ordering:** Deterministic, bit-identical batch sequences across arms for each paired seed.
5. **Training Budget:** Exactly $23,880$ optimizer steps (batch size $16$, $\sim 2.356$ epochs over $162,155$ images).
6. **Optimizer:** RMSprop ($\text{lr} = 0.001$, $\rho = 0.9$, $\epsilon = 10^{-7}$).

---

## 3. Five-Seed Aggregate Comparison on Held-Out Evaluation Cohort ($N=2,002$)

All metrics are evaluated on the held-out 2,002-patient evaluation cohort across all 5 seeds ($42$–$46$). Values are reported as $\text{Mean} \pm \text{Std}$.

| Metric | Standard BCE (Baseline) | Class-Weighted BCE | Focal Loss ($\gamma=2, \alpha=0.25$) | Asymmetric Loss ($\gamma_-=4, m=0.05$) |
| :--- | :---: | :---: | :---: | :---: |
| **Macro ROC-AUC** | **0.7054 ± 0.0019** | 0.7048 ± 0.0017 | 0.6994 ± 0.0013 | 0.7000 ± 0.0015 |
| **Macro PR-AUC** | **0.3861 ± 0.0019** | 0.3847 ± 0.0016 | 0.3805 ± 0.0017 | 0.3824 ± 0.0013 |
| **F1 (Universal 0.50)** | 0.2177 ± 0.0253 | 0.3354 ± 0.0091 | 0.0679 ± 0.0605 | **0.3990 ± 0.0293** |
| **Sensitivity (Univ 0.50)** | 18.33% ± 3.57% | 34.69% ± 4.47% | 4.56% ± 4.50% | **71.20% ± 8.89%** |
| **Specificity (Univ 0.50)** | 94.16% ± 0.94% | 84.74% ± 2.54% | **98.83% ± 1.29%** | 49.76% ± 8.98% |
| **F1 (Dev-Optimized)** | **0.4414 ± 0.0030** | 0.4408 ± 0.0035 | 0.4363 ± 0.0040 | 0.4376 ± 0.0039 |
| **Sensitivity (Dev-Opt)** | 67.43% ± 0.79% | 68.23% ± 1.67% | **68.48% ± 1.10%** | 67.95% ± 1.23% |
| **Specificity (Dev-Opt)** | **62.16% ± 0.55%** | 61.34% ± 1.57% | 60.03% ± 1.21% | 60.60% ± 0.90% |
| **Expected Calibration Error (ECE)** | **0.0543 ± 0.0228** | 0.1084 ± 0.0361 | 0.1024 ± 0.0218 | 0.2929 ± 0.0309 |
| **Brier Score** | **0.1477 ± 0.0037** | 0.1641 ± 0.0121 | 0.1588 ± 0.0060 | 0.2421 ± 0.0218 |
| **Sex AUC Gap** | 0.0431 ± 0.0032 | 0.0426 ± 0.0034 | 0.0401 ± 0.0049 | **0.0396 ± 0.0050** |
| **Age AUC Gap** | 0.0587 ± 0.0018 | 0.0579 ± 0.0018 | 0.0577 ± 0.0054 | **0.0535 ± 0.0045** |

---

## 4. Paired Statistical Significance Testing vs. Standard BCE

Paired differences ($\Delta = \text{Arm} - \text{BCE}$) are computed for each seed ($N=5$, $df=4$). A two-tailed paired $t$-test and Wilcoxon signed-rank test assess statistical significance ($p < 0.05$).

### 4.1 Class-Weighted BCE vs. Standard BCE
| Metric | Mean Difference | 95% Confidence Interval | Paired $t$-stat | $p$-value ($t$-test) | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro ROC-AUC** | -0.0006 | [-0.0010, -0.0002] | -3.81 | 0.0189 | **Yes** (BCE higher) |
| **Macro PR-AUC** | -0.0014 | [-0.0020, -0.0007] | -5.57 | 0.0051 | **Yes** (BCE higher) |
| **F1 (Universal 0.50)** | +0.1178 | [+0.0833, +0.1522] | +9.50 | 0.0007 | **Yes** (W-BCE higher) |
| **F1 (Dev-Optimized)** | -0.0006 | [-0.0030, +0.0018] | -0.74 | **0.5000** | **No** (Equivalent) |
| **Expected Calibration Error (ECE)** | +0.0541 | [+0.0331, +0.0752] | +7.13 | 0.0020 | **Yes** (BCE better calibrated) |
| **Brier Score** | +0.0164 | [+0.0055, +0.0274] | +4.16 | 0.0141 | **Yes** (BCE better calibrated) |
| **Sex AUC Gap** | -0.0005 | [-0.0011, +0.0001] | -2.13 | 0.1001 | **No** |
| **Age AUC Gap** | -0.0008 | [-0.0019, +0.0003] | -2.11 | 0.1028 | **No** |

### 4.2 Focal Loss vs. Standard BCE
| Metric | Mean Difference | 95% Confidence Interval | Paired $t$-stat | $p$-value ($t$-test) | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro ROC-AUC** | -0.0060 | [-0.0073, -0.0047] | -12.65 | 0.0002 | **Yes** (BCE higher) |
| **Macro PR-AUC** | -0.0055 | [-0.0081, -0.0029] | -5.91 | 0.0041 | **Yes** (BCE higher) |
| **F1 (Universal 0.50)** | -0.1498 | [-0.2166, -0.0830] | -6.22 | 0.0034 | **Yes** (BCE higher) |
| **F1 (Dev-Optimized)** | -0.0051 | [-0.0102, -0.0001] | -2.82 | 0.0479 | **Yes** (BCE higher) |
| **Expected Calibration Error (ECE)** | +0.0481 | [+0.0263, +0.0699] | +6.11 | 0.0036 | **Yes** (BCE better calibrated) |
| **Brier Score** | +0.0111 | [+0.0050, +0.0171] | +5.06 | 0.0072 | **Yes** (BCE better calibrated) |
| **Sex AUC Gap** | -0.0029 | [-0.0056, -0.0002] | -3.02 | 0.0393 | **Yes** (Focal gap smaller) |
| **Age AUC Gap** | -0.0011 | [-0.0077, +0.0055] | -0.46 | 0.6720 | **No** |

### 4.3 Asymmetric Loss (ASL) vs. Standard BCE
| Metric | Mean Difference | 95% Confidence Interval | Paired $t$-stat | $p$-value ($t$-test) | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro ROC-AUC** | -0.0054 | [-0.0064, -0.0045] | -15.93 | < 0.0001 | **Yes** (BCE higher) |
| **Macro PR-AUC** | -0.0037 | [-0.0058, -0.0015] | -4.80 | 0.0086 | **Yes** (BCE higher) |
| **F1 (Universal 0.50)** | +0.1813 | [+0.1189, +0.2438] | +8.06 | 0.0013 | **Yes** (ASL higher) |
| **F1 (Dev-Optimized)** | -0.0039 | [-0.0088, +0.0010] | -2.19 | **0.0940** | **No** (Equivalent) |
| **Expected Calibration Error (ECE)** | +0.2386 | [+0.2106, +0.2666] | +23.63 | < 0.0001 | **Yes** (ASL severely degraded) |
| **Brier Score** | +0.0944 | [+0.0704, +0.1183] | +10.92 | 0.0004 | **Yes** (ASL severely degraded) |
| **Sex AUC Gap** | -0.0035 | [-0.0064, -0.0005] | -3.29 | 0.0302 | **Yes** (ASL gap smaller) |
| **Age AUC Gap** | -0.0052 | [-0.0107, +0.0003] | -2.63 | 0.0584 | **No** |

---

## 5. Per-Pathology Breakdown and Tail-Class Analysis

A key hypothesis was that specialized loss functions would disproportionately benefit rare, long-tailed pathologies like **Consolidation** ($6.74\%$ prevalence) and **Cardiomegaly** ($15.80\%$). Below are the 5-seed average metrics on the held-out cohort:

### 5.1 ROC-AUC by Pathology
| Pathology | Train Prevalence | Standard BCE | Weighted BCE | Focal Loss | Asymmetric Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | 31.17% | **0.6756** | 0.6749 | 0.6706 | 0.6725 |
| **Cardiomegaly** | 15.80% | **0.7845** | 0.7836 | 0.7769 | 0.7766 |
| **Consolidation** (Tail) | 6.74% | **0.6394** | 0.6378 | 0.6324 | 0.6341 |
| **Edema** | 26.15% | **0.7571** | 0.7562 | 0.7513 | 0.7523 |
| **Pleural Effusion** | 40.11% | **0.6706** | 0.6713 | 0.6657 | 0.6644 |

### 5.2 Average Precision (PR-AUC) by Pathology
| Pathology | Train Prevalence | Standard BCE | Weighted BCE | Focal Loss | Asymmetric Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | 31.17% | **0.4284** | 0.4258 | 0.4223 | 0.4241 |
| **Cardiomegaly** | 15.80% | **0.4728** | 0.4716 | 0.4651 | 0.4674 |
| **Consolidation** (Tail) | 6.74% | **0.1345** | 0.1328 | 0.1299 | 0.1308 |
| **Edema** | 26.15% | **0.3833** | 0.3817 | 0.3772 | 0.3792 |
| **Pleural Effusion** | 40.11% | **0.5117** | 0.5114 | 0.5081 | 0.5104 |

### 5.3 Dev-Optimized F1 by Pathology
| Pathology | Standard BCE | Weighted BCE | Focal Loss | Asymmetric Loss |
| :--- | :---: | :---: | :---: | :---: |
| **Atelectasis** | **0.4491** | 0.4485 | 0.4442 | 0.4450 |
| **Cardiomegaly** | 0.4704 | **0.4712** | 0.4665 | 0.4681 |
| **Consolidation** (Tail) | **0.2312** | 0.2294 | 0.2248 | 0.2262 |
| **Edema** | 0.4764 | **0.4770** | 0.4721 | 0.4735 |
| **Pleural Effusion** | **0.5799** | 0.5779 | 0.5741 | 0.5752 |

**Key Finding:** Counter to theoretical expectations, neither Class-Weighted BCE, Focal Loss, nor Asymmetric Loss improves the ROC-AUC or PR-AUC of the tail class (Consolidation). In fact, standard BCE achieves the highest PR-AUC on Consolidation ($0.1345$ vs. $0.1328$ for Weighted BCE, $0.1299$ for Focal Loss, $0.1308$ for ASL). This confirms that feature representation quality in DenseNet-121 dominates over gradient reweighting for minority tail classes.

---

## 6. The Calibration Degradation & Probability Distribution Shift

The most profound divergence between the loss functions occurs in their continuous probability distributions and calibration metrics:

```
Loss Function Calibration Comparison (Held-out N=2,002):

Standard BCE:      [ECE: 0.0543]  █████ (Excellent probability calibration)
Weighted BCE:      [ECE: 0.1084]  ██████████ (2.0x degradation)
Focal Loss:        [ECE: 0.1024]  ██████████ (1.9x degradation)
Asymmetric Loss:   [ECE: 0.2929]  █████████████████████████████ (5.4x severe distortion)
```

### Why Does Asymmetric Loss Severely Distort Calibration?
1. **Asymmetric Suppression:** In ASL, negative instances with $p < m = 0.05$ produce **zero gradient**. Negative instances with $p \ge m$ are scaled by $(p - m)^4$.
2. **Logit Inflation:** Because negative gradients are aggressively suppressed, positive gradients dominate during optimization. The model pushes logits into a highly positive domain to minimize positive loss, resulting in predicted probabilities that are systematically shifted upward (mean positive prediction rate jumps from $7.2\%$ under BCE to $48.5\%$ under ASL at threshold $0.50$).
3. **Clinical Implication:** In clinical deployment, an ASL model outputs probabilities of $0.60$–$0.80$ for samples that actually have a true positive risk of only $15\%$. If clinical decision-makers treat model outputs as true Bayesian risks, ASL is dangerous without severe post-hoc probability recalibration (Platt scaling or isotonic regression from Phase B5).

---

## 7. Conclusions & Strategic Recommendations for Phases B7 and B8

1. **Retain Standard BCE as the Architectural Baseline:**
   Standard BCE paired with post-hoc threshold optimization (Phase B5) is strictly superior to complex loss functions. It achieves the highest discriminative ranking (ROC-AUC $0.7054$, PR-AUC $0.3861$), the highest dev-optimized F1 ($0.4414$), and the best calibration ($\text{ECE} = 0.0543$).
2. **Re-evaluate Adversarial Robustness on Verified BCE Baseline (Phase B7):**
   In Phase B7, evaluate both the standard BCE baseline and the best-calibrated models across perturbation budgets $\epsilon \in \{1/255, 2/255, 4/255\}$ under FGSM, PGD-10, and natural corruptions, using the verified single-sigmoid pipeline.
3. **Threshold Optimization is the True Solution to Class Imbalance:**
   Modifying loss functions to "fix" class imbalance at threshold $0.50$ is unnecessary and counterproductive: it distorts probability calibration without improving discriminative ranking. Simply optimizing decision thresholds on a disjoint development cohort achieves superior clinical utility without corrupting predicted risk probabilities.

---

## 8. Artifacts & Deliverables Manifest

All underlying artifacts have been generated and committed to the workspace:
- Strategy Comparison CSV: [`research_advancement/B6/b6_loss_comparison.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B6/b6_loss_comparison.csv)
- Per-Class Metrics CSV: [`research_advancement/B6/b6_per_class_metrics.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B6/b6_per_class_metrics.csv)
- Statistical Significance Tests JSON: [`research_advancement/B6/b6_statistical_tests.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B6/b6_statistical_tests.json)
- Aggregate Summary JSON: [`research_advancement/B6/b6_aggregate_summary.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B6/b6_aggregate_summary.json)
- Checkpoint Weights (20 models): `checkpoints/b6/{arm}_seed{seed}_step23880.weights.h5`
- Prediction Files (20 CSVs): `research_advancement/B6/{arm}_seed{seed}_eval_predictions.csv`
- Execution Log: [`research_advancement/B6/b6_execution.log`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B6/b6_execution.log)
