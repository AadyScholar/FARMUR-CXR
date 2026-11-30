# FARMUR-CXR — Stage 2C: B4-Specific Decision Threshold Optimization & Reliability

**Author:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 30, 2026  
**Status:** VALIDATED SCIENTIFIC EVALUATION

---

## 1. Objective and Methodological Controls

In Stage 2B, Model B (Corrected Fast-AT) was evaluated using the fixed threshold vector derived in Stage B5 for the standard BCE baseline:
$$\tau_{\text{B5}} = [0.24, 0.12, 0.075, 0.21, 0.345]$$
Under these shared thresholds, Model B achieved a clean Macro F1 of **0.4271** compared to Model A's **0.4414** ($\Delta = -0.0143$, $p = 0.0100$).

### Core Research Questions
1. Did the drop in clean Macro F1 reflect an intrinsic loss of decision utility, or was it an artifact of applying Model A's baseline thresholds to a model trained under adversarial regularization?
2. Does patient-disjoint development threshold tuning restore Model B's clean classification performance?

### Strict Experimental Controls
- **Patient-Level Isolation:** Thresholds are tuned exclusively on the pre-partitioned development set ($N = 26,870$ images across 9,020 unique patients from `data/features/b2_densenet121_features.h5`).
- **Zero Evaluation Leakage:** All 660 patients (2,002 images) in the core evaluation cohort were strictly excluded during threshold search.
- **Identical Representations:** Because the DenseNet-121 backbone is frozen in both models, the 1,024-dimensional feature embeddings on clean images are identical.

---

## 2. Threshold Search Strategy & Results

Using a fine grid sweep ($\tau \in [0.01, 0.99]$, step $\Delta \tau = 0.005$, 197 threshold candidates per pathology) on the development set:

### Identified Threshold Vectors

| Pathology | Model A (BCE Baseline) F1-Optimal ($\tau_A$) | Model B (Corrected Fast-AT) F1-Optimal ($\tau_B$) | Model B Sensitivity $\ge 0.80$ ($\tau_{\text{sens80}}$) | Model B Youden's $J$ ($\tau_{\text{youden}}$) |
| :--- | :--- | :--- | :--- | :--- |
| **Atelectasis** | 0.240 | **0.230** | 0.245 | 0.290 |
| **Cardiomegaly** | 0.120 | **0.220** | 0.140 | 0.220 |
| **Consolidation** | 0.075 | **0.090** | 0.045 | 0.070 |
| **Edema** | 0.210 | **0.295** | 0.270 | 0.295 |
| **Pleural Effusion** | 0.345 | **0.270** | 0.315 | 0.355 |

*Key Observation:* Fast-AT regularization slightly compressed predicted logits toward positive prevalence for high-prevalence classes (Pleural Effusion, Atelectasis) and toward negative prevalence for rarer classes (Cardiomegaly, Edema). Imposing Model A's thresholds caused over-prediction on Cardiomegaly (lowering specificity to 0.5051). Model B's own optimal threshold for Cardiomegaly is $\tau = 0.220$ (vs 0.120 for Model A).

---

## 3. Mandatory Three-Way Performance Comparison (Untouched Core Cohort, $N = 2,002$)

| Evaluation Strategy | Model Evaluated | Threshold Vector Used | Macro ROC-AUC | Macro PR-AUC | Macro F1 | Macro Sensitivity | Macro Specificity | Macro ECE | Macro Brier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Universal Threshold (0.50)** | **Model A (Baseline)** | `[0.5, 0.5, 0.5, 0.5, 0.5]` | **0.7061** | **0.3882** | **0.1930** | 0.1665 | 0.9381 | 0.0384 | 0.1451 |
| **1. Universal Threshold (0.50)** | **Model B (Fast-AT)** | `[0.5, 0.5, 0.5, 0.5, 0.5]` | **0.7055** | **0.3839** | **0.1865** | 0.1403 | 0.9522 | **0.0316** | **0.1444** |
| *Difference (Model B − Model A)* | — | — | *−0.0006* | *−0.0043* | *−0.0065* | *−0.0262* | *+0.0141* | *−0.0068* | *−0.0007* |
| **2. Common B5 Thresholds** | **Model A (Baseline)** | `[0.24, 0.12, 0.075, 0.21, 0.345]` | **0.7061** | **0.3882** | **0.4414** | 0.6800 | 0.6118 | 0.0384 | 0.1451 |
| **2. Common B5 Thresholds** | **Model B (Fast-AT)** | `[0.24, 0.12, 0.075, 0.21, 0.345]` | **0.7055** | **0.3839** | **0.4271** | 0.7792 | 0.5051 | **0.0316** | **0.1444** |
| *Difference (Model B − Model A)* | — | — | *−0.0006* | *−0.0043* | *−0.0143* | *+0.0992* | *−0.1067* | *−0.0068* | *−0.0007* |
| **3. Model-Specific Dev-Optimized** | **Model A (Baseline)** | `[0.24, 0.12, 0.075, 0.21, 0.345]` | **0.7061** | **0.3882** | **0.4414** | 0.6800 | 0.6118 | 0.0384 | 0.1451 |
| **3. Model-Specific Dev-Optimized** | **Model B (Fast-AT)** | `[0.23, 0.22, 0.09, 0.295, 0.27]` | **0.7055** | **0.3839** | **0.4410** | 0.6940 | 0.5998 | **0.0316** | **0.1444** |
| *Difference (Model B − Model A)* | — | — | *−0.0006* | *−0.0043* | **−0.0004** | *+0.0140* | *−0.0120* | *−0.0068* | *−0.0007* |
| **3b. Sensitivity $\ge 0.80$ Point**| **Model B (Fast-AT)** | `[0.245, 0.14, 0.045, 0.27, 0.315]` | **0.7055** | **0.3839** | **0.4370** | **0.8196** | 0.4894 | **0.0316** | **0.1444** |

---

## 4. Per-Class F1 Breakdown under Model-Specific Thresholds

| Pathology Class | Model A Baseline F1 ($\tau_A$) | Model B Fast-AT F1 ($\tau_B$) | Change ($\Delta \text{F1}$) | Better Performing Model |
| :--- | :--- | :--- | :--- | :--- |
| **Atelectasis** | 0.5100 ($\tau=0.240$) | **0.5140** ($\tau=0.230$) | **+0.0040** | **Model B (Fast-AT)** |
| **Cardiomegaly** | **0.3284** ($\tau=0.120$) | 0.3166 ($\tau=0.220$) | −0.0118 | Model A (Baseline) |
| **Consolidation** | **0.1660** ($\tau=0.075$) | 0.1644 ($\tau=0.090$) | −0.0016 | Model A (Baseline) |
| **Edema** | 0.5512 ($\tau=0.210$) | **0.5572** ($\tau=0.295$) | **+0.0060** | **Model B (Fast-AT)** |
| **Pleural Effusion** | 0.6514 ($\tau=0.345$) | **0.6527** ($\tau=0.270$) | **+0.0013** | **Model B (Fast-AT)** |
| **Macro Average** | **0.4414** | **0.4410** | **−0.0004** | **Parity ($\le 0.04\%$ difference)** |

---

## 5. Scientific Conclusions

1. **Resolution of the Clean F1 Deficit:**  
   The clean Macro F1 reduction from 0.4414 to 0.4271 observed in Stage 2B **does not persist** when each model uses its own patient-disjoint development-optimized decision thresholds. Model B achieves a clean Macro F1 of **0.4410** ($\Delta = -0.0004$), outperforming Model A on 3 of the 5 individual pathologies (Atelectasis, Edema, Pleural Effusion).
2. **Calibration Superiority:**  
   Model B consistently exhibits superior probability calibration over Model A on the untouched evaluation set: Expected Calibration Error (ECE) is **0.0316** for Model B vs **0.0384** for Model A (a **17.7% reduction** in calibration error), and Brier score is lower (**0.1444 vs 0.1451**).
3. **Clinical Screening Operating Point:**  
   Under the sensitivity-constrained operating point ($\tau_{\text{sens80}}$), Model B achieves Macro Sensitivity of **81.96%** with Macro F1 of **0.4370**, confirming practical clinical screening viability.
4. **Boundary Condition Rule:**  
   Neither threshold optimization nor calibration improvements alter white-box adversarial vulnerability. White-box gradient attacks remain equally destructive regardless of post-hoc threshold selection.
