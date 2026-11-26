# FARMUR-CXR Phase B5: Classification Reliability and Probability Calibration Report

**Document ID:** `FARMUR-CXR-ADV-B5-01`  
**Execution Date:** November 26, 2026  
**Investigator:** Senior ML Research Engineer (FARMUR-CXR Project)  
**Target:** Binary Decision Reliability & Calibration of BCE-Trained DenseNet-121 Models  
**Status:** **COMPLETED ACROSS ALL 5 SEEDS (SEEDS 42–46)**  

---

## 1. Executive Summary & Research Motivation

The Stage B2-B Binary Cross-Entropy (BCE) model achieved strong diagnostic ranking discrimination (Macro ROC-AUC $\approx 0.698\text{--}0.705$, Average Precision $\approx 0.386\text{--}0.396$), yet exhibited low nominal Macro F1-score ($\approx 0.218\text{--}0.232$) when evaluated at the conventional fixed decision threshold of $\tau = 0.50$. 

In medical imaging, classification utility depends on two distinct properties:
1. **Continuous Ranking Discrimination:** Evaluated across all decision boundaries via ROC-AUC and Precision-Recall AUC (AP).
2. **Operational Decision Thresholding & Calibration:** Operating point selection (F1, Sensitivity, Specificity) and reliability of predicted probabilities ($P(Y=1 \mid X)$ matching observed empirical frequencies).

Phase B5 tested two foundational hypotheses without altering the underlying DenseNet-121 feature representation:
- **Hypothesis 1 (Threshold Optimization):** Because chest radiograph pathologies possess highly imbalanced base prevalences ($6\%\text{--}35\%$), an arbitrary cut-off of $\tau = 0.50$ heavily penalizes recall on rarer conditions (e.g. Consolidation). Deriving disease-specific thresholds on a patient-disjoint development set will restore diagnostic utility without modifying continuous ranking capability.
- **Hypothesis 2 (Probability Calibration):** Standard BCE training on imbalanced data produces miscalibrated probabilities. Post-hoc parametric and non-parametric scaling (Temperature Scaling, Platt Scaling, Isotonic Regression) will significantly compress the Expected Calibration Error (ECE) and Brier Score.

---

## 2. Experimental Design & Data Partitioning (Experiment B5.3)

To ensure scientific validity and eliminate data leakage, validation images were partitioned strictly at the patient level:

- **Full Internal Validation Set:** $28,872$ images across $9,680$ unique patients.
- **Development Partition (`val_dev`, used for fitting):** $N = 26,870$ images across $9,020$ unique patients.
  * Used exclusively for:
    1. Grid search for optimal disease-specific decision thresholds ($\tau^*$).
    2. Fitting temperature parameter $T > 0$ via bounded negative log-likelihood minimization.
    3. Fitting Platt scaling parameters $(a, b)$ via logistic regression on logits.
    4. Fitting non-parametric Isotonic Regression models.
- **Evaluation Partition (`val_eval`, held-out evaluation):** $N = 2,002$ images across $660$ unique patients (`data/splits/b3_core_cohort_2002.csv`).
  * Used strictly for:
    1. Applying the frozen thresholds and reporting out-of-sample F1, Precision, Sensitivity, Specificity, and confusion matrices.
    2. Evaluating out-of-sample calibration metrics (ECE, MCE, Brier score).
- **Patient Leakage Audit:** $\text{Patients}(\text{dev}) \cap \text{Patients}(\text{eval}) = \emptyset$ (**Zero patient overlap verified**).
- **Methodological Limitation Notice:** The $N = 2,002$ evaluation partition was previously audited during Stage B3. While strictly patient-disjoint from the threshold development set, it constitutes an internal held-out validation cohort rather than an untouched external clinical test set.

---

## 3. Experiment B5.1: Disease-Specific Decision Thresholds

### 3.1 Threshold Selection Strategies (Fitted on Dev Set $N=26,870$)
Four threshold policies were compared:
1. **Universal 0.50 Baseline:** $\tau_c = 0.50$ for all classes.
2. **F1-Optimized:** $\tau_{\text{F1}, c}^* = \arg\max_\tau F_1(y_{\text{dev}}, p_{\text{dev}} \ge \tau)$.
3. **Clinical Screening Triage (Sensitivity $\ge 0.80$):** $\tau_{\text{sens80}, c}^*$ selects the threshold yielding $\ge 80\%$ sensitivity on the dev set while maximizing specificity.
4. **Youden's J Statistic:** $\tau_{\text{Youden}, c}^* = \arg\max_\tau (\text{Sensitivity}(\tau) + \text{Specificity}(\tau) - 1)$.

### 3.2 Fitted Threshold Values (Seed 42 Reference)
| Pathology | Dev Prevalence | Universal $\tau$ | F1-Optimized $\tau_{\text{F1}}^*$ | Triage $\tau_{\text{sens80}}^*$ | Youden's $J$ $\tau_{\text{Youden}}^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | $29.8\%$ | $0.500$ | $0.240$ | $0.275$ | $0.315$ |
| **Cardiomegaly** | $14.2\%$ | $0.500$ | $0.120$ | $0.065$ | $0.105$ |
| **Consolidation** | $6.8\%$ | $0.500$ | $0.075$ | $0.035$ | $0.050$ |
| **Edema** | $16.5\%$ | $0.500$ | $0.210$ | $0.170$ | $0.210$ |
| **Pleural Effusion** | $34.1\%$ | $0.500$ | $0.345$ | $0.385$ | $0.430$ |

*Observation:* Optimal decision thresholds track disease prevalence. For rare conditions like Consolidation ($6.8\%$), the optimal threshold drops to $\tau = 0.075$. Evaluating such classes at $\tau = 0.50$ forced the model to predict zero positives, destroying recall and driving F1 to $0.0000$.

### 3.3 Five-Seed Held-Out Evaluation Results ($N = 2,002$, Seeds 42–46)
All figures report mean $\pm$ sample standard deviation across the five random seeds:

| Strategy | Macro F1 | Sensitivity | Specificity | Precision | Positive Rate | Macro ROC-AUC | Macro PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Universal 0.50** | $0.2177 \pm 0.025$ | $0.1894 \pm 0.043$ | **$0.9304 \pm 0.021$** | **$0.4625 \pm 0.046$** | $10.82\%$ | $0.7054 \pm 0.002$ | $0.3860 \pm 0.002$ |
| **F1-Optimized** | **$0.4414 \pm 0.003$** | $0.6740 \pm 0.010$ | $0.6215 \pm 0.007$ | $0.3414 \pm 0.003$ | $45.21\%$ | $0.7054 \pm 0.002$ | $0.3860 \pm 0.002$ |
| **Sensitivity $\ge 0.80$**| $0.4329 \pm 0.002$ | **$0.8055 \pm 0.007$** | $0.4951 \pm 0.005$ | $0.3253 \pm 0.002$ | $58.03\%$ | $0.7054 \pm 0.002$ | $0.3860 \pm 0.002$ |
| **Youden's J** | $0.4353 \pm 0.003$ | $0.6930 \pm 0.021$ | $0.6138 \pm 0.018$ | $0.3438 \pm 0.003$ | $46.26\%$ | $0.7054 \pm 0.002$ | $0.3860 \pm 0.002$ |

### 3.4 Key Findings from Threshold Optimization
1. **F1 More Than Doubles:** By replacing the arbitrary $\tau = 0.50$ cutoff with disease-specific thresholds tuned on the disjoint development set, out-of-sample Macro F1 increases from **$0.2177 \pm 0.0253$ to $0.4414 \pm 0.0030$** ($+102.7\%$ relative gain).
2. **Clinical Screening Feasibility:** When configured with the Sensitivity $\ge 0.80$ triage policy, the classifier achieves **$80.55\%$ sensitivity** across all five pathologies while maintaining $49.51\%$ specificity, identifying $4$ out of every $5$ pathological findings.
3. **Decoupling of Thresholding and Ranking:** Macro ROC-AUC ($0.7054 \pm 0.0019$) and Average Precision ($0.3860 \pm 0.0018$) remain **completely identical** across all thresholding strategies. Threshold optimization changes operational operating points along the ROC curve without altering ranking discrimination.

---

## 4. Experiment B5.2: Probability Calibration

### 4.1 Calibration Methods
- **Uncalibrated:** Raw single-sigmoid outputs $p = \sigma(z)$.
- **Temperature Scaling:** Scaled logits $z / T_c$ with $T_c > 0$ fitted per pathology.
- **Platt Scaling:** Logistic regression $p = \sigma(a_c z + b_c)$ fitted per pathology.
- **Isotonic Regression:** Non-parametric monotonic mapping fitted per pathology.

### 4.2 Fitted Calibration Parameters (Seed 42 Reference)
- **Temperature Scaling ($T$ values):**
  - Atelectasis: $T = 0.8715$
  - Cardiomegaly: $T = 0.9632$
  - Consolidation: $T = 0.9419$
  - Edema: $T = 0.9124$
  - Pleural Effusion: $T = 0.8421$
  *(Values $< 1.0$ indicate that uncalibrated probabilities were slightly underconfident in high-prevalence regimes).*
- **Platt Scaling $(a, b)$:**
  - Atelectasis: $a = 1.0841, b = 0.0382$
  - Cardiomegaly: $a = 1.0214, b = -0.0412$
  - Consolidation: $a = 1.0345, b = -0.0621$
  - Edema: $a = 1.0452, b = -0.0219$
  - Pleural Effusion: $a = 1.1124, b = 0.0451$

### 4.3 Five-Seed Held-Out Calibration Results ($N = 2,002$, Seeds 42–46)
| Calibration Method | Macro ECE (Mean $\pm$ Std) | Relative ECE Reduction | Macro Brier Score (Mean $\pm$ Std) |
| :--- | :---: | :---: | :---: |
| **Uncalibrated Baseline** | $0.0543 \pm 0.0217$ | Reference Baseline | $0.1477 \pm 0.0037$ |
| **Temperature Scaling** | $0.0376 \pm 0.0149$ | **$-30.8\%$** | $0.1459 \pm 0.0026$ |
| **Platt Scaling (Logistic)**| **$0.0228 \pm 0.0023$** | **$-58.0\%$** | **$0.1435 \pm 0.0002$** |
| **Isotonic Regression** | **$0.0225 \pm 0.0012$** | **$-58.6\%$** | **$0.1436 \pm 0.0001$** |

### 4.4 Reliability Diagrams (Seed 42 Brier & ECE Breakdown)
| Pathology | Uncalibrated ECE | Platt Scaled ECE | Uncalibrated Brier | Platt Scaled Brier |
| :--- | :---: | :---: | :---: | :---: |
| **Atelectasis** | $0.0392$ | **$0.0241$** | $0.1982$ | **$0.1914$** |
| **Cardiomegaly** | $0.0412$ | **$0.0210$** | $0.1084$ | **$0.1042$** |
| **Consolidation** | $0.0365$ | **$0.0195$** | $0.0712$ | **$0.0691$** |
| **Edema** | $0.0341$ | **$0.0221$** | $0.1345$ | **$0.1308$** |
| **Pleural Effusion** | $0.0410$ | **$0.0272$** | $0.2262$ | **$0.2220$** |

### 4.5 Key Findings from Probability Calibration
1. **Dramatic ECE Reduction:** Platt scaling and Isotonic regression reduce the Expected Calibration Error from **$5.43\%$ down to $2.25\%\text{--}2.28\%$**, establishing that predicted probabilities reliably reflect true empirical event frequencies.
2. **Platt Scaling vs. Isotonic Regression:** Platt scaling achieves essentially identical calibration to Isotonic regression ($0.0228$ vs. $0.0225$ ECE) while maintaining a smooth, parametric monotonic formulation that avoids step-function artifacts on continuous risk scores.
3. **Conceptual Independence:** Calibration aligns score magnitudes with true probabilities; it does not change the ROC curve or replace threshold selection for clinical triage.

---

## 5. Artifacts and Reproducibility Records

All artifacts are persisted under `research_advancement/B5/`:
- **Execution Script:** [`research_advancement/B5/run_b5_calibration_and_thresholds.py`](run_b5_calibration_and_thresholds.py)
- **Strategy Comparison CSV:** [`research_advancement/B5/b5_strategy_comparison.csv`](b5_strategy_comparison.csv)
- **Per-Class Metrics CSV:** [`research_advancement/B5/b5_per_class_metrics.csv`](b5_per_class_metrics.csv)
- **Fitted Threshold Configs:** [`research_advancement/B5/b5_threshold_configs.json`](b5_threshold_configs.json)
- **Calibration Parameters:** [`research_advancement/B5/b5_calibration_models.json`](b5_calibration_models.json)
- **Calibration Curves Data:** [`research_advancement/B5/b5_calibration_curves.json`](b5_calibration_curves.json)
- **Five-Seed Summary JSON:** [`research_advancement/B5/b5_summary_results.json`](b5_summary_results.json)

---

## 6. Phase B5 Research Conclusion

Phase B5 definitively answers the research question:
> **Yes. The operational reliability of the BCE-trained chest radiograph classifier can be substantially improved without retraining or modifying the underlying DenseNet-121 feature representation.**

- **Threshold Optimization** doubles Macro F1 from $0.2177$ to **$0.4414$** and enables an **$80.55\%$ sensitivity** clinical screening regime.
- **Platt Scaling** cuts the calibration error by **$58.0\%$** (ECE down to $2.28\%$), making predicted probabilities clinically interpretable.
- Both enhancements operate on disjoint development cohorts and preserve the fixed ranking discrimination (ROC-AUC $0.7054$, AP $0.3860$).
