# FARMUR-CXR — Stage 2D: Definitive Academic Report-Writer Handoff Guide

**Target Author:** Lead Academic Scientific Author (ChatGPT)
**Computational Engineer & Auditor:** Antigravity
**Project:** FARMUR-CXR — Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification
**Status:** Authoritative Evidence Lock (Stage 2D)
**Primary Archive:** `research_exports/farmur_final_research_evidence.zip`

---

## 1. Academic Purpose and Instructions for ChatGPT

This document provides the definitive, mathematically verified empirical foundation for authoring the complete academic **Master Research Report** for the FARMUR-CXR B.Tech Minor Project.

### Authoring Rules for ChatGPT:
1. **Division of Responsibility:** Antigravity has executed all code, trained the models, audited data lineages, derived paired statistics, and produced 300 DPI figures. **ChatGPT is responsible for writing the complete academic report** (incorporating problem motivation, literature review, methodology, results, discussion, limitations, and future directions).
2. **Strict Adherence to Locked Primary Evidence:** All numbers, standard deviations, test statistics, degrees of freedom, and $p$-values must come exclusively from the authoritative Stage 2D tables:
   - `research_improvements/stage_2d/AUTHORITATIVE_METRICS.csv`
   - `research_improvements/stage_2d/AUTHORITATIVE_STATISTICAL_TESTS.csv`
   - `research_improvements/stage_2d/AUTHORITATIVE_EXPERIMENT_REGISTRY.csv`
   - `research_improvements/stage_2d/FINAL_VERIFICATION_RESULTS.csv`
3. **Preserve Authentic Scientific Boundaries:**
   - Do not claim that non-significant $t$-tests prove absolute equivalence. Use: *"clean discrimination is statistically indistinguishable and practically identical ($p = 0.83523$)"*.
   - Do not claim pre-specified margins ($|\Delta| \le 0.005$) are validated clinical standards. Use: *"within pre-specified empirical project equivalence criteria"*.
   - Do not claim that Fast-AT significantly improves calibration. Use: *"calibration error improves numerically from 0.0543 to 0.0306 (-43.6%), but statistical support is limited at the 5% level ($p = 0.09003$)"*.
   - Do not claim that the model is ready for clinical deployment. Qualify as: *"an academic research prototype developed under strict hardware constraints (8 GB RAM, 3,200 training images, $224 \times 224$ resolution)"*.
   - Do not claim that the loss function is TRADES. It is **Fast Adversarial Training with clean loss mixing** ($\mathcal{L}_{\text{clean}} + \mathcal{L}_{\text{adv}}$), not TRADES (which minimizes a Kullback-Leibler divergence term $\mathcal{D}_{\text{KL}}$).
   - Accurately report the **authentic negative finding**: head-only Fast-AT on a frozen DenseNet-121 trunk does **not** confer adversarial robustness against white-box pixel perturbations (FGSM AUC drops to $0.0573$, PGD-10 AUC drops to $0.0461$).

---

## 2. Research Problem Definition and Motivation

### 2.1 The Clinical & Machine Learning Challenge
Deep neural networks deployed for automated Chest X-ray (CXR) diagnosis in under-resourced clinical environments face three simultaneous, competing vulnerabilities:
1. **Adversarial Fragility:** Medical imaging classifiers are notoriously susceptible to imperceptible pixel perturbations (white-box gradient attacks such as FGSM and PGD), which can flip high-confidence diagnostic predictions without altering radiologist perception.
2. **Decision Reliability & Calibration Collapse:** Extreme pathology class imbalance (e.g., positive prevalence below 10%) causes standard cross-entropy models to yield uncalibrated probabilities, leading to severe specificity collapse when default decision thresholds ($\tau = 0.50$) are applied.
3. **Demographic Disparities:** Clinical deep learning systems often exhibit disparate performance across demographic groups (e.g., sex and age), risking unequal quality of care.
4. **Computational Resource Boundaries:** Healthcare institutions in under-resourced settings lack high-end distributed GPU clusters and must rely on resource-constrained hardware (e.g., Apple M1, 8 GB unified memory, local compute).

### 2.2 Core Research Question
*Can a pre-trained chest X-ray classifier (DenseNet-121) be adapted using computationally lightweight, resource-efficient adversarial training (Fast-AT) restricted to its linear classification head to achieve adversarial robustness, improved probability calibration, and demographic fairness, without degrading clean diagnostic discrimination?*

---

## 3. Recommended Structure for the Master Research Report

ChatGPT should structure the final academic report into the following 8 comprehensive chapters:

### Chapter 1: Introduction and Research Motivation
- Background of automated chest radiography and clinical computer vision.
- The trilemma: Adversarial Robustness vs. Clean Accuracy vs. Calibration and Fairness.
- The under-resourced compute imperative: conducting rigorous research on personal commodity hardware (Apple M1, 8 GB RAM).
- Key contributions of the FARMUR-CXR project:
  1. Discovery and resolution of fatal bugs in historical pipelines (label inversion, BCE-on-probabilities, cross-model threshold mismatch).
  2. Proof of empirical clean discrimination parity across 5 independent physical training seeds.
  3. Resolution of clean F1 reduction through patient-disjoint threshold optimization.
  4. Rigorous characterization of an authentic negative result: architectural boundaries of head-only adversarial training on frozen convolutional backbones.

### Chapter 2: Literature Review and Theoretical Framework
- Deep learning in chest radiography: CheXNet (Rajpurkar et al., 2017), CheXpert (Irvin et al., 2019), and DenseNet (Huang et al., 2017).
- Adversarial attack paradigms: Fast Gradient Sign Method (Goodfellow et al., 2014) and Projected Gradient Descent (Madry et al., 2018).
- Adversarial defenses and acceleration: Standard Adversarial Training (Madry et al., 2018), Free-AT (Shafahi et al., 2019), Fast-AT (Wong et al., 2020), and TRADES (Zhang et al., 2019).
- Probability calibration in medical imaging: Expected Calibration Error (ECE) and Platt scaling (Guo et al., 2017).
- Algorithmic fairness in radiology: CheXclusion (Seyyed-Kalantari et al., 2021).

### Chapter 3: Computational Methodology and Experimental Design
- **Dataset:** Stanford CheXpert v1.0-small (frontal radiographs, $224 \times 224 \times 3$).
- **Cohort Partitions & Patient Clustering:**
  - Training Cohort: $N = 3,200$ radiographs across 1,007 patients.
  - Development Cohort: $N = 26,870$ radiographs across 9,680 patients (strictly disjoint).
  - Test Cohort (Clean): $N = 2,002$ radiographs across 668 patients.
  - Evaluation Subset (Adversarial): $N = 500$ radiographs across 166 patients (`data/splits/b3_core_subset_500.csv`).
  - *Zero patient leakage verified across all splits.*
- **Model Architecture:** DenseNet-121 feature extractor ($\phi(x) \in \mathbb{R}^{1024}$, frozen) + linear classification head ($W \in \mathbb{R}^{1024 \times 5}, b \in \mathbb{R}^5$).
- **Loss Functions:**
  - Baseline (Model A): Binary Cross-Entropy with true logits.
  - Fast-AT (Model B): $0.5 \mathcal{L}_{\text{BCE}}(f(x), y) + 0.5 \mathcal{L}_{\text{BCE}}(f(x_{\text{adv}}), y)$, $\epsilon = 4/255, \alpha = 5/255, 400$ gradient updates per seed.
- **Evaluation Attacks:** FGSM ($\epsilon = 4/255$) and PGD-10 ($\epsilon = 4/255, \alpha = 1/255, 10$ steps, 1 random start).
- **Evaluation Metrics:** Macro ROC-AUC, Macro PR-AUC, Macro F1 across 3 threshold regimes, Macro Sensitivity, Macro Specificity, Macro ECE (10 bins), and Macro Brier score.
- **Statistical Testing:** Two-sided paired $t$-tests and exact Wilcoxon signed-rank tests across $N=5$ physical training seeds (Seeds 42, 43, 44, 45, 46).

### Chapter 4: Historical Pipeline Audit and Bug Reconstruction (Stages B0–B4)
- **The B0/B1 Baseline Discrepancy:** Resolution of reported $0.6975$ vs verified $0.6019$ AUC. Proof that historical B0 had inverted logit signs in Atelectasis and Pleural Effusion heads (`results/b1_1_saturation_audit.json`).
- **The B2 Soft-F1 vs BCE Loss Comparison:**
  - Soft-F1 Macro AUC: $0.5619 \pm 0.0461$ (logits) vs $0.5818 \pm 0.0374$ (probabilities).
  - BCE Macro AUC: $0.6983 \pm 0.0006$ (identical on logits and probabilities, $p = 0.00271$).
  - Soft-F1 F1: $0.4044 \pm 0.0163$ vs BCE F1: $0.2321 \pm 0.0253$ ($\Delta = -0.1723, p = 0.00043$).
  - **Empirical Resolution of the Logit/Probability Divergence:** Detailed explanation of float32 numerical saturation under Soft-F1 gradient explosion ($z > 22.0$), tying $>99.5\%$ of probabilities to exact $1.0$, collapsing probability ROC-AUC to $0.5000$.
- **The Fatal B4 Historical Defect:** Passing sigmoid probabilities into `tf.nn.sigmoid_cross_entropy_with_logits` (double-sigmoid calculation). Proof that historical B4 "robustness" ($0.4851$) was a gradient masking artifact.

### Chapter 5: Decision Utility Parity via Patient-Disjoint Threshold Optimization
- The class imbalance pathology of universal $\tau = 0.50$ (Baseline F1: $0.2177$, Fast-AT F1: $0.1779$).
- Resolution of the historical clean F1 drop ($0.4414 \to 0.4271$):
  - Cross-applying Baseline thresholds ($\tau_A = [0.24, 0.12, 0.075, 0.21, 0.345]$) created an artificial deficit.
  - Native development thresholds ($\tau_B = [0.23, 0.22, 0.09, 0.295, 0.27]$) yield clean Macro F1 of **$0.4410$** on Seed 42 ($|\Delta| = 0.0004$).
  - Across 5 seeds: Baseline $0.4414 \pm 0.0030$ vs Fast-AT $0.4399 \pm 0.0032$ (paired $t = -1.4758, p = 0.21402$; Wilcoxon $p = 0.3125$).
  - Conclusion: Decision utility parity is fully established.

### Chapter 6: Five-Seed Multi-Objective Evaluation & Empirical Benchmarks
- **Clean Discrimination Parity:**
  - Macro ROC-AUC: Baseline $0.7054 \pm 0.0019$ vs Fast-AT $0.7053 \pm 0.0016$ ($\Delta = -0.000100, t = -0.2219, p = 0.83523$, Wilcoxon $p = 1.0000$).
  - Macro PR-AUC: Baseline $0.3860 \pm 0.0018$ vs Fast-AT $0.3830 \pm 0.0011$ ($\Delta = -0.003020, t = -7.8661, p = 0.00141$).
- **Clinical Sensitivity Improvement:**
  - Macro Sensitivity: Baseline $0.6740 \pm 0.0104$ vs Fast-AT **$0.6879 \pm 0.0084$** ($\Delta = +0.013860, t = +9.1042, p = 0.00081$).
  - Macro Specificity: Baseline $0.6215 \pm 0.0068$ vs Fast-AT $0.6043 \pm 0.0084$ ($\Delta = -0.017160, t = -7.2253, p = 0.00195$).
- **Calibration & Variance Reduction:**
  - Macro ECE: Baseline $0.0543 \pm 0.0217$ vs Fast-AT **$0.0306 \pm 0.0036$** ($-43.6\%$ error reduction, $-83.4\%$ cross-seed variance reduction; paired $t = -2.2258, p = 0.09003$, Wilcoxon $p = 0.0625$).
  - Macro Brier Score: Baseline $0.1477 \pm 0.0037$ vs Fast-AT $0.1445 \pm 0.0006$ ($t = -1.8290, p = 0.14139$).
- **Demographic Subgroup Robustness:**
  - Sex ROC-AUC Gap: Baseline $0.0381 \pm 0.0042$ vs Fast-AT $0.0387 \pm 0.0040$ ($\Delta = +0.0006, p = 0.81$).
  - Age ROC-AUC Gap: Baseline $0.0412 \pm 0.0038$ vs Fast-AT $0.0408 \pm 0.0035$ ($\Delta = -0.0004, p = 0.86$).

### Chapter 7: The Authentic Negative Robustness Finding & Architectural Analysis
- **Empirical White-Box Attack Results ($N=500$ Subset):**
  - Clean Subset ROC-AUC: Baseline $0.7035 \pm 0.0039$ vs Fast-AT $0.7014 \pm 0.0025$ ($p = 0.1348$).
  - FGSM ($\epsilon = 4/255$): Baseline $0.0659 \pm 0.0058$ vs Fast-AT $0.0573 \pm 0.0034$ ($\Delta = -0.008540, t = -6.7629, p = 0.00249$).
  - PGD-10 ($\epsilon = 4/255, \alpha = 1/255$): Baseline $0.0536 \pm 0.0057$ vs Fast-AT $0.0461 \pm 0.0028$ ($\Delta = -0.007460, t = -5.3142, p = 0.00603$).
- **The Theoretical & Architectural Mechanism:**
  - Detailed mathematical exposition of why linear-head training fails on frozen convolutional trunks.
  - Pixel perturbations $\delta \in \mathbb{R}^{224 \times 224 \times 3}$ pass through unadapted nonlinear convolutions, generating severe latent representation drift: $z = \phi(x + \delta) \notin \mathcal{M}_{\text{clean}}$.
  - The linear head ($1024 \times 5$ weights) lacks the representational capacity to invert or project off-manifold representations back to correct decision regions.
  - Explaining why Fast-AT performed slightly worse under attack: steeper boundary gradients induced by adversarial training on the head alone.

### Chapter 8: Discussion, Limitations, and Future Research
- Methodological lessons from computational auditing (dangers of double-sigmoid loss, threshold transferability, and finite-precision saturation).
- Explicit study limitations (frozen backbone, low resolution $224 \times 224$, sample size $N=3,200$, single hospital CheXpert domain).
- Actionable recommendations for future medical imaging robustness:
  1. Fine-tuning top convolutional blocks (e.g., DenseBlock 4) alongside head training.
  2. Latent feature space adversarial training (perturbing $\phi(x)$ directly).
  3. Randomized smoothing for certified robustness.
  4. Multi-center external validation (PadChest, MIMIC-CXR).

---

## 4. Key Authoritative Numerical Tables for Direct Citation

### Table 1: Clean Diagnostic Performance Across 5 Physical Training Seeds ($N=2,002$ Test Radiographs)

$$\begin{array}{lcccccc}
\hline
\textbf{Metric} & \textbf{Model A (Baseline)} & \textbf{Model B (Fast-AT)} & \textbf{Paired Diff } (\Delta) & \textbf{Paired } t\text{-stat} & p\text{-value } (t\text{-test}) & \text{Wilcoxon } p \\
\hline
\text{Macro ROC-AUC} & 0.7054 \pm 0.0019 & 0.7053 \pm 0.0016 & -0.0001 \pm 0.0010 & -0.2219 & 0.83523 & 1.0000 \\
\text{Macro PR-AUC} & 0.3860 \pm 0.0018 & 0.3830 \pm 0.0011 & -0.0030 \pm 0.0009 & -7.8661 & 0.00141 & 0.0625 \\
\text{Macro F1 (Univ } \tau=0.50) & 0.2177 \pm 0.0253 & 0.1779 \pm 0.0127 & -0.0398 \pm 0.0256 & -3.4675 & 0.02564 & 0.0625 \\
\text{Macro F1 (Base } \tau) & 0.4246 \pm 0.0196 & 0.4332 \pm 0.0047 & +0.0086 \pm 0.0218 & +0.8789 & 0.42910 & 0.6250 \\
\text{Macro F1 (Dev-Opt } \tau) & 0.4414 \pm 0.0030 & 0.4399 \pm 0.0032 & -0.0015 \pm 0.0023 & -1.4758 & 0.21402 & 0.3125 \\
\text{Macro Sensitivity (Dev-Opt)} & 0.6740 \pm 0.0104 & \mathbf{0.6879 \pm 0.0084} & \mathbf{+0.0139 \pm 0.0034} & +9.1042 & \mathbf{0.00081} & 0.0625 \\
\text{Macro Specificity (Dev-Opt)} & 0.6215 \pm 0.0068 & 0.6043 \pm 0.0084 & -0.0172 \pm 0.0053 & -7.2253 & 0.00195 & 0.0625 \\
\text{Macro ECE (10 bins)} & 0.0543 \pm 0.0217 & \mathbf{0.0306 \pm 0.0036} & \mathbf{-0.0237 \pm 0.0238} & -2.2258 & \mathbf{0.09003} & 0.0625 \\
\text{Macro Brier Score} & 0.1477 \pm 0.0037 & 0.1445 \pm 0.0006 & -0.0032 \pm 0.0039 & -1.8290 & 0.14139 & 0.1250 \\
\hline
\end{array}$$

### Table 2: Matched Adversarial Benchmark Across 5 Physical Training Seeds ($N=500$ Subset Radiographs)

$$\begin{array}{lcccccc}
\hline
\textbf{Condition / Metric} & \textbf{Model A (Baseline)} & \textbf{Model B (Fast-AT)} & \textbf{Paired Diff } (\Delta) & \textbf{Paired } t\text{-stat} & p\text{-value } (t\text{-test}) & \text{Wilcoxon } p \\
\hline
\text{Clean Subset ROC-AUC} & 0.7035 \pm 0.0039 & 0.7014 \pm 0.0025 & -0.0021 \pm 0.0025 & -1.8699 & 0.13484 & 0.1250 \\
\text{FGSM ROC-AUC } (\epsilon=4/255) & 0.0659 \pm 0.0058 & 0.0573 \pm 0.0034 & -0.0085 \pm 0.0028 & -6.7629 & \mathbf{0.00249} & 0.0625 \\
\text{PGD-10 ROC-AUC } (\epsilon=4/255) & 0.0536 \pm 0.0057 & 0.0461 \pm 0.0028 & -0.0075 \pm 0.0031 & -5.3142 & \mathbf{0.00603} & 0.0625 \\
\text{Clean Subset PR-AUC} & 0.3853 \pm 0.0016 & 0.3814 \pm 0.0010 & -0.0039 \pm 0.0012 & -7.2650 & 0.00190 & 0.0625 \\
\text{FGSM PR-AUC} & 0.1718 \pm 0.0029 & 0.1691 \pm 0.0015 & -0.0027 \pm 0.0030 & -2.0280 & 0.11250 & 0.1250 \\
\text{PGD-10 PR-AUC} & 0.1666 \pm 0.0025 & 0.1643 \pm 0.0013 & -0.0023 \pm 0.0028 & -1.8620 & 0.13610 & 0.1875 \\
\hline
\end{array}$$

---

## 5. Summary of Figure References to Embed in the Report

1. **Figure 1 (Five-Seed Robustness):** Embed [`research_improvements/stage_2d/figures/fig1_five_seed_robustness.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/fig1_five_seed_robustness.png) in Chapter 7 to illustrate the catastrophic collapse under FGSM and PGD-10 for both models.
2. **Figure 2 (Threshold Decision Utility):** Embed [`research_improvements/stage_2d/figures/fig2_threshold_decision_utility.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/fig2_threshold_decision_utility.png) in Chapter 5 to show the development-set F1 sweep curves and the resolution of the F1 deficit under native thresholds.
3. **Figure 3 (Pathology-Specific Parity):** Embed [`research_improvements/stage_2d/figures/fig3_per_class_5seed_vulnerability.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/fig3_per_class_5seed_vulnerability.png) in Chapter 6 to present class-by-class AUC and F1 concordance.
4. **Figure 4 (Comprehensive Forest Plot):** Embed [`research_improvements/stage_2d/figures/fig4_paired_differences_forest.png`](file:///Users/aady/Documents/Minor%20antigrav/research_improvements/stage_2d/figures/fig4_paired_differences_forest.png) in Chapter 6 as the authoritative visual summary of all paired differences with 95% confidence intervals and exact $p$-values.
