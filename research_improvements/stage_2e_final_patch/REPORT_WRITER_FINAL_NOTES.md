# FARMUR-CXR: Definitive Report Writer Instructions & Methodological Briefing

**To**: Lead Academic Scientific Author (ChatGPT)
**From**: Computational Research Engineer & Auditor (Antigravity)
**Subject**: Authoritative Guidance, Numerical Authority, and Scientific Guardrails for Master Research Report
**Status**: Final Evidence Lock (Stage 2E Final Patch)

---

## 1. Primary Objectives and Division of Responsibility

This document provides the definitive, mathematically audited guidance for authoring the final academic Master Research Report for **FARMUR-CXR** (*Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification*).

All numerical figures presented here derive directly from physically executed verification scripts, primary prediction manifests, and audited CSV tables. **Never invent, project, or interpolate any values.**

---

## 2. Mandatory Numerical Corrections: Universal vs Dev-Optimized F1

### 2.1 The Universal Threshold ($\tau = 0.50$) Result
In earlier exploratory drafts, default-threshold Macro F1 was mistakenly transcribed as $0.4682$ and $0.4357$. **These numbers are obsolete and must never appear in the final report.**

The physically computed five-seed results across the 202 expert-annotated frontal radiographs at universal threshold $\tau = 0.50$ are:

| Metric | Model A (B2-B Baseline) | Model B (Corrected Fast-AT) | Paired Difference ($\Delta = B - A$) | Paired $t$-stat | Paired $t$-test $p$ | Wilcoxon $p$ | 95% Confidence Interval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Macro F1 ($\tau = 0.50$)** | **$0.1996574 \pm 0.0306619$** | **$0.1596036 \pm 0.0235297$** | **$-0.0400538 \pm 0.0300855$** | **$-2.9770$** | **$p = 0.040862$** | **$p = 0.0625$** | **$[-0.077410, -0.002698]$** |

#### Per-Seed Breakdown for Universal F1 ($\tau = 0.50$)
- **Seed 42**: Model A = $0.173633$, Model B = $0.171974$ ($\Delta = -0.001659$)
- **Seed 43**: Model A = $0.235902$, Model B = $0.160771$ ($\Delta = -0.075131$)
- **Seed 44**: Model A = $0.221364$, Model B = $0.159445$ ($\Delta = -0.061919$)
- **Seed 45**: Model A = $0.163834$, Model B = $0.121524$ ($\Delta = -0.042310$)
- **Seed 46**: Model A = $0.203554$, Model B = $0.184304$ ($\Delta = -0.019250$)

### 2.2 Clinical Context of the Universal Threshold Collapse
Why does Macro F1 collapse to $\sim 0.20$ (Baseline) and $\sim 0.16$ (Fast-AT) under $\tau = 0.50$?
1. **Severe Multi-Label Class Imbalance**: In clinical medical imaging, pathologies have low base prevalences (Consolidation is $15.8\%$, Edema is $20.8\%$).
2. **Probability Shift Under Fast-AT**: Adversarial perturbation training regularizes logit magnitudes towards flatter probability landscapes. Consequently, fewer predictions exceed the rigid, uncalibrated threshold of $0.50$, causing sensitivity collapse (especially on Consolidation).
3. **Medical Unsuitability of $\tau = 0.50$**: An arbitrary $0.50$ cutoff is clinically invalid for multi-label diagnosis without calibration.

### 2.3 The Development-Optimized Threshold ($\tau_{\text{dev}}$) Parity
When models operate at clinically calibrated thresholds selected independently on the internal development cohort (`THRESHOLDS_DEV_OPT`):

| Metric | Model A (Baseline) | Model B (Fast-AT) | Paired Difference ($\Delta$) | Paired $t$-stat | Paired $t$-test $p$ | Wilcoxon $p$ | 95% Confidence Interval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Macro F1 ($\tau_{\text{dev}}$)** | **$0.565759 \pm 0.002897$** | **$0.569519 \pm 0.009973$** | **$+0.003760 \pm 0.009854$** | **$+0.8532$** | **$p = 0.441619$** | **$p = 0.6250$** | **$[-0.008475, +0.015995]$** |

#### Reporting Directive:
The report must present **both** metrics:
- Use the $\tau = 0.50$ result ($0.1997$ vs $0.1596$, $p = 0.0409$) to demonstrate the clinical pitfall of applying uncalibrated default thresholds to multi-label models.
- Use the $\tau_{\text{dev}}$ result ($0.5658$ vs $0.5695$, $p = 0.4416$) to demonstrate that under calibrated clinical operating points, Fast-AT achieves complete decision parity with baseline models.

---

## 3. Validation Cohort Accounting & Scope

### 3.1 Accurate Study & Patient Accounting
- **Total Frontal Images**: Exactly **202** (excluded 32 lateral examinations from `valid.csv`).
- **Unique Patients**: Exactly **200**.
- **Unique Studies**: Exactly **200**.
- **Repeat Examinations**: Exactly 2 patients (`patient64547` and `patient64581`) have two frontal images. **Both repeat views belong to `study1`** (two consecutive PA views acquired in the same clinical session), NOT separate imaging studies.

### 3.2 Geographical and Institutional Scope
- The official CheXpert validation cohort was acquired at **Stanford University Medical Center**, the exact same clinical institution where the training data were collected.
- **Do NOT claim external cross-hospital generalization.** The evaluation benchmarks generalization to clean radiologist consensus ground truth within the same clinical system, not domain transfer across hospitals or scanner manufacturers.

---

## 4. Scientific Guardrails: Causal Attribution & Statistical Nuance

### 4.1 Causal Attribution Boundary on the $+0.072$ AUC Gain
When moving from the internal test set (NLP report labels, $N=2,002$) to the official validation cohort (expert radiologist consensus, $N=202$), Macro ROC-AUC increases substantially:
- Baseline: $0.7054 \rightarrow 0.7704$ ($+0.0650$ AUC)
- Fast-AT: $0.7053 \rightarrow 0.7774$ ($+0.0721$ AUC)

**CRITICAL GUARDRAIL**: The report must **NOT** claim that this $+0.072$ increase *proves* that NLP report label noise caused the entire difference.
- The two cohorts differ in multiple observational dimensions:
  1. **Positive Prevalence**: Mean pathology prevalence on the expert cohort is $27.6\%$ (vs $22.8\%$ in test, with Consolidation at $15.8\%$ vs $6.0\%$, and Cardiomegaly at $32.7\%$ vs $13.4\%$).
  2. **Case Selection & Curation**: The 200 validation patients were specifically curated for diagnostic clarity and educational utility.
  3. **Label Quality**: Expert consensus from 3 board-certified radiologists vs rule-based regex parsing of reports.
- **Academic Formulation**: State that the $+0.072$ performance elevation reflects the *joint influence* of ground-truth consensus annotation, enriched pathology prevalence, and selective clinical case curation.

### 4.2 Distinguishing Training-Seed Variance from Patient-Cluster Uncertainty
The report must carefully distinguish two distinct sources of statistical variance:
1. **Physical Training Seed Variance ($N = 5$ seeds)**:
   - Paired $t$-test on Macro ROC-AUC across seeds yields $\Delta = +0.006974$, $t = 10.5538, p = 0.000456$.
   - **What this measures**: Initialization stability and training stochasticity across random weight initializations and batch orderings on the fixed 202-image sample.
2. **Patient Cluster Sampling Uncertainty ($N = 200$ clusters)**:
   - Dynamic patient-clustered bootstrap on Seed 42 ($1,000$ cluster resamples) yields 95% CI $[+0.0006, +0.0130]$ (covering $[+0.0002, +0.0131]$ across runs).
   - **What this measures**: Population sampling uncertainty across patient clusters, confirming that the performance advantage is not an artifact of 1 or 2 outlier patients.

### 4.3 Multiple Comparisons Note Across Pathologies
When evaluating individual pathologies on the expert cohort:
- **Pleural Effusion**: $\Delta = +0.00928, t = 35.639, p < 0.0001$ (Survives Bonferroni $\alpha = 0.01$)
- **Cardiomegaly**: $\Delta = +0.01154, t = 4.163, p = 0.0141$ (Nominally significant; does not survive conservative Bonferroni correction)
- **Consolidation**: $\Delta = +0.01605, t = 3.149, p = 0.0346$ (Nominally significant; does not survive conservative Bonferroni correction)
- **Atelectasis**: $\Delta = +0.00195, t = 0.564, p = 0.6028$ (Not significant)
- **Edema**: $\Delta = -0.00396, t = -2.088, p = 0.1051$ (Not significant)

Authors must highlight that after controlling family-wise error rate across the 5 pathologies, only Pleural Effusion demonstrates statistically robust improvement.

---

## 5. Methodological Invariants Quick Reference

| Methodological Dimension | Verified Implementation |
| :--- | :--- |
| **Model Backbone** | DenseNet-121 (pre-computed 1024-dimensional global average pooled features) |
| **Model Classification Head** | Single linear projection layer (`Dense(5, activation=None)`), true linear logits |
| **Activation Function** | Single `tf.nn.sigmoid` applied once during inference for probabilities |
| **Optimizer** | `legacy.RMSprop(learning_rate=1e-4, rho=0.9, momentum=0.0, epsilon=1e-7)` |
| **Training Uncertainty Policy** | CheXpert Mixed Policy ($U \rightarrow 1$ for Atelectasis/Cardiomegaly; $U \rightarrow 0$ for Consolidation/Edema/Effusion) |
| **Cohort Patient Counts** | Train: 54,854; Full Val: 9,680; Dev: 9,020; Internal Test: 660; Fast Subset: 166; Expert Val: 200 |
| **Adversarial Training Formulation** | Corrected Fast-AT: $\min_\theta \mathbb{E} [\mathcal{L}_{\text{BCE}}(f(x + \delta), y)]$ where $\delta = \text{clip}(\epsilon \cdot \text{sign}(\nabla_x \mathcal{L}_{\text{BCE}}))$ with true gradient backpropagation into features |

---

## 6. Authoritative Citations & Source Artifacts

All numbers in this brief are backed by physical artifacts in `research_improvements/stage_2e_final_patch/`:
- `CORRECTED_EXPERT_METRICS.csv`: Raw 5-seed metric table.
- `CORRECTED_STATISTICAL_RESULTS.csv`: Full 13-test statistical inference table.
- `VALIDATION_COHORT_AUDIT.md`: Patient and study level audit.
- `VERIFICATION_RESULTS.csv`: 13/13 passing automated checks.
- Figures: `fig1_expert_vs_internal_discrimination.png`, `fig2_expert_per_class_performance.png`, `fig3_expert_paired_forest_plot.png`.
