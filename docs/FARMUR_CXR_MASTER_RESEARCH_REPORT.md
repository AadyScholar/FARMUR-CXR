# FARMUR-CXR: Master Research Report
## Empirical Investigation of Objective Formulations, Adversarial Vulnerabilities, Fast Adversarial Training, and Demographic Disparities in Deep Chest Radiograph Classification

**Academic Context:** B.Tech Minor Project Research Report  
**Author / Investigator:** Aady  
**Project Workspace:** `/Users/aady/Documents/Minor antigrav`  
**Baseline Historical Environment (Stage B0):** Kaggle Notebook Environment (GPU-accelerated Linux container, historical artifact)  
**Research Evaluation & Development Environment (Stages B1–B4 & Bootstrap):** Apple Silicon M1 (8 CPU Cores, 8 GB Unified Memory, macOS, deterministic CPU execution), Python 3.11.18, TensorFlow 2.21.0, PyTorch 2.2.2 (MPS backend available; evaluation CPU deterministic)  
**Date of Completion:** November 19, 2026  
**Document Identifier:** `FARMUR-CXR-MASTER-REPORT-01`  

---

## Executive Summary

This master research report provides a comprehensive, mathematically grounded, and empirically audited record of the **FARMUR-CXR** project. The research investigated multi-label classification of chest radiographs using deep convolutional architectures (DenseNet-121) across five target pathologies from the CheXpert dataset: **Atelectasis**, **Cardiomegaly**, **Consolidation**, **Edema**, and **Pleural Effusion**. 

The investigation progressed through five systematic empirical phases (Stages B0 through B4), concluding with a 10,000-repetition patient-clustered nonparametric bootstrap analysis:
1. **Stage B0/B1 Baseline Audit:** Evaluation of the historical baseline model trained with a batch-wise macro Soft-F1 loss on 202 frontal radiographs from `valid.csv`. The investigation audited the unresolved historical metric discrepancy: while historical documentation and screenshots reported validation Macro F1 $\approx 0.56$ and validation loss $\approx 0.45$, the actual saved execution outputs in the training notebook (`notebooke443e74d1d (1).ipynb`, Cell 29) recorded validation Macro F1 $\approx 0.3991$ and validation losses $\approx 0.5547$ (Epoch 1) and $0.5886$ (Epoch 2). Furthermore, the validation generator was configured to evaluate on only a single mini-batch of 16 randomly augmented images (`validation_data=(test_X, test_Y)` where `test_X, test_Y = next(...)`). Because the exact execution run that yielded the screenshot figures was not preserved, the historical discrepancy between the screenshot reports and saved notebook outputs remains unresolved. When evaluated deterministically across all 202 validation images in Stage B1 without augmentation, the model exhibited positive prediction saturation on three of five pathologies (Atelectasis, Edema, Pleural Effusion), yielding a 100% positive prediction rate, zero specificity (equivalent to a 100% false-positive rate), and a probability ROC-AUC of 0.5000 (representing an absence of probability-ranking information due to identical ties). Subsequent audit confirmed that patient overlap between the official CheXpert training and validation sets was zero; B0 lacked an internal patient-level split within its training partition, but there was no actual train-validation patient leakage.
2. **Stage B1.1/B1.2/B1-R Root-Cause Diagnostics:** Analysis of loss dynamics proved that for any mini-batch where a pathology does not appear, the batch Soft-F1 gradient $\nabla_{\hat{y}} \mathcal{L}$ vanishes identically ($= 0$). In batches with sparse positive examples, the gradient formulation creates an incentive to drive positive predictions upward while providing inconsistent penalties for background negative drift. Over prolonged training, positive logit drift and optimization stagnation toward high recall provide a well-supported explanatory model for the observed probability saturation. Logit-level extraction confirmed that continuous pre-sigmoid logits exhibited an inverse ranking association with true disease status on the evaluated cohort for the saturated classes (Logit ROC-AUC = 0.3247 to 0.3607). Switching from bilinear to nearest-neighbor interpolation (B1-R) altered some aggregate metrics (Macro F1 changed from 0.4370 to 0.4521, Prob AUC from 0.6019 to 0.5953, Soft-F1 loss from 0.5683 to 0.5409), but did not resolve the three-class probability saturation, confirming that saturation was intrinsic to the trained head weights rather than an interpolation artifact.
3. **Stage B2 Five-Seed Controlled Objective Comparison:** A controlled 5-seed paired experiment ($N=28,872$ internal validation images across 9,680 patients; 162,155 training images across 54,854 patients; zero patient overlap) compared macro Soft-F1 (Arm B2-A) against numerically stable Binary Cross-Entropy (BCE) with logits (Arm B2-B) on frozen DenseNet-121 features. BCE-with-logits achieved a repeatable, statistically significant improvement in ranking discrimination across all five seeds: Macro logit ROC-AUC increased from $0.5619 \pm 0.0461$ to $0.6983 \pm 0.0006$ (paired difference: $+0.1365$, paired t-test $p = 0.0027$; exact two-sided Wilcoxon signed-rank test $p = 0.0625$, which is the minimum possible p-value for $N=5$). Macro Average Precision increased from $0.2804 \pm 0.0319$ to $0.3961 \pm 0.0004$ (difference: $+0.1157$). However, thresholded F1 at standard threshold $\tau = 0.50$ was lower for BCE ($0.2321 \pm 0.0253$ vs. $0.4044 \pm 0.0163$) because ROC-AUC and AP evaluate ranking across all thresholds, whereas F1 at $\tau=0.50$ depends on the chosen cut-off and underlying disease prevalence.
4. **Stage B3 Adversarial Robustness Baseline:** Evaluation of frozen B2-B models on a dedicated 2,002-image cohort (660 patient clusters) under bounded pixel-space perturbations ($L_\infty \le 4/255$, $\alpha = 1/255$, 10-step PGD). The unprotected DenseNet-121 classifiers underwent severe deterioration and near-total rank inversion: Macro ROC-AUC collapsed from clean $0.7054 \pm 0.0019$ down to $0.0156 \pm 0.0085$ under PGD-10 (and $0.0977 \pm 0.0148$ under FGSM, with FGSM macro AP of $0.1332 \pm 0.0017$). Every output exceeded $\tau = 0.50$ (positive prediction rate 100%, specificity 0.0000). The apparent shrinkage of the Sex AUC gap ($0.0431 \to 0.0041$) was proven to be a mathematical artifact of performance floor collapse, not algorithmic fairness.
5. **Stage B4 Fast Adversarial Training (Fast-AT) Pilot:** A single-step Fast-AT defense (Wong et al., 2020) was implemented on the classification head while preserving the frozen DenseNet-121 backbone in inference mode. Fast-AT mitigated extreme rank inversion under attack, raising PGD-10 Macro ROC-AUC to $0.2595$ ($\Delta = +0.2428$ over B2-B Seed 42). However, this came at the expense of clean discrimination (Clean Macro ROC-AUC dropped from $0.7061$ to $0.6541$). Crucially, **an adversarial AUC of 0.2595 remains far below 0.5000, representing an inverse ranking association on the evaluated cohort**; all 30,030 evaluation predictions collapsed into a saturated probability band $\ge 0.50$. The tested single-seed Fast-AT configuration, restricted to a frozen DenseNet-121 backbone and a trainable linear head, did not establish a successful adversarial defense. This conclusion reflects the specific head-only pilot tested and does not establish the failure of all head-only defense strategies.
6. **Patient-Clustered Bootstrap Statistical Analysis:** A 10,000-repetition patient-clustered non-parametric bootstrap analysis (clustered strictly by `patient_id`, $N = 660$ clusters) was executed to compute 95% percentile bootstrap confidence intervals. These confidence intervals quantify patient-cluster sampling uncertainty conditional on the fixed trained model checkpoints and the evaluated 2,002-image cohort; they do not capture training-seed stochasticity, split partition variability, or external-population uncertainty. The paired clean degradation ($\Delta = -0.0520$, 95% CI: $[-0.0647, -0.0394]$) and paired PGD-10 shift ($\Delta = +0.2428$, 95% CI: $[+0.2270, +0.2596]$) were confirmed to be statistically distinguishable from finite-sample patient variation. Exactly 9,999 of 10,000 repetitions were valid for the $>75$ age subgroup and Max-Min Age Gap calculations because replicate index 1094 contained no positive Consolidation cases (`pos=0, neg=329`) and was recorded as `NaN` under the strict non-substitution protocol; the overall cohort and sex subgroup analyses retained 10,000 / 10,000 valid repetitions.

---

## 1. Title and Project Overview

- **Project Title:** FARMUR-CXR: Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification
- **Institutional Context:** B.Tech Minor Project, Department of Computer Science & Engineering
- **Supervisor / Evaluator:** Prof. Suvasini Sharma
- **Primary Investigator:** Aady
- **Core Repository:** `/Users/aady/Documents/Minor antigrav`
- **Scope & Constraints:** Investigation of low-risk, computationally tractable interventions to evaluate clean discrimination, empirical adversarial robustness, and demographic fairness on Apple Silicon hardware (CPU execution, 8 GB RAM) without external data downloads or model modifications.

---

## 2. Abstract

Automated chest radiograph interpretation using deep neural networks offers substantial potential for clinical triage and diagnostic support, yet existing models remain susceptible to adversarial perturbations, optimization pathologies, and demographic disparities. This study presents a comprehensive empirical evaluation of DenseNet-121 classifiers on the CheXpert dataset across five developmental stages (B0 through B4). 

We first demonstrate that training with continuous surrogate macro Soft-F1 loss over small batches induces severe gradient failure and probability saturation, causing specificity to collapse to zero on minority classes. Replacing Soft-F1 with numerically stable Binary Cross-Entropy (BCE) with logits across five matched random seeds eliminated the observed high-probability saturation in the tested B2-B configuration and increased Macro logit ROC-AUC from $0.5619 \pm 0.0461$ to $0.6983 \pm 0.0006$ ($p = 0.0027$), while illustrating the critical distinction between rank discrimination (AUC/AP) and fixed-threshold classification (F1 at $\tau=0.50$). 

Subjecting frozen BCE models to bounded pixel-space perturbations ($L_\infty \le 4/255$) demonstrates severe vulnerability, driving Macro ROC-AUC to $0.0156 \pm 0.0085$ under PGD-10 (near-complete inverse ranking association on the evaluated cohort) and producing a 100% positive prediction rate and zero specificity (equivalent to a 100% false-positive rate) at $\tau=0.50$. Implementing an image-space Fast Adversarial Training (Fast-AT) pilot on the linear classification head increases PGD-10 AUC to $0.2595$ but degrades clean AUC to $0.6541$ and induces positive probability collapse where all predictions exceed 0.50. 

A 10,000-repetition patient-clustered non-parametric bootstrap analysis confirms that the trade-off is statistically significant (Clean paired difference: $-0.0520$, 95% CI: $[-0.0647, -0.0394]$; PGD-10 paired difference: $+0.2428$, 95% CI: $[+0.2270, +0.2596]$). We show that apparent narrowing of demographic disparity gaps under adversarial attack is an artifact of performance floor collapse. We conclude that the tested single-seed Fast-AT configuration on a frozen linear head did not establish a successful adversarial defense, and outline necessary architectures for robust clinical classification.

---

## 3. Research Motivation and Problem Statement

Deep learning models trained on medical imaging modalities—such as frontal chest radiographs—frequently achieve nominal receiver operating characteristic areas (ROC-AUC) competitive with specialist clinical interpretations. However, translating these models into reliable diagnostic pipelines faces three fundamental challenges:

1. **Optimization Instability under Class Imbalance:** Chest radiograph datasets exhibit extreme multi-label imbalance, where acute findings (e.g., Consolidation, Edema) occur in less than 15–20% of samples. Practitioners frequently adopt continuous surrogate objectives, such as soft Dice or soft F1 losses, to directly maximize non-differentiable detection metrics. The gradient properties and batch-level stability of these surrogates remain poorly characterized in under-resourced training configurations.
2. **Adversarial Fragility:** Deep neural networks are susceptible to small-magnitude adversarial perturbations ($L_\infty \le 4/255$). In safety-critical settings, adversarial vulnerability introduces risks of diagnostic misdirection, susceptibility to digital artifacts, and complete inversion of diagnostic ranking order. 
3. **Demographic Inequity and Subgroup Disparities:** Diagnostic algorithms frequently exhibit disparate performance across demographic groups (such as recorded sex categories and age cohorts). Furthermore, the intersection between adversarial defense mechanisms and demographic disparity is largely unmapped: does robust optimization exacerbate, preserve, or mitigate subgroup diagnostic gaps?

The **FARMUR-CXR** project was initiated to rigorously measure these phenomena in a controlled, reproducible environment on standard commodity hardware (Apple Silicon M1, 8 GB RAM), establishing clear empirical baselines before exploring defensive interventions.

---

## 4. Research Objectives and Research Questions

### Core Objectives
1. **Audit Baseline Integrity (Stage B0/B1):** Independently reproduce and audit the pre-existing FARMUR-CXR baseline checkpoint, verifying whether reported training metrics reflect true validation performance.
2. **Isolate Loss Formulation Effects (Stage B2):** Execute a controlled five-seed comparison isolating the mathematical formulation of the loss function (Macro Soft-F1 vs. BCE with logits) on fixed DenseNet-121 representations under strict patient-level splitting.
3. **Quantify Adversarial Vulnerability (Stage B3):** Establish the empirical robustness baseline of standard BCE-trained models under standard white-box $L_\infty$ attacks (FGSM and PGD-10), measuring both overall discrimination and demographic subgroup disparities.
4. **Evaluate Head-Only Fast Adversarial Training (Stage B4):** Pilot single-step random-start Fast Adversarial Training on the linear classification head to test whether image-space adversarial training can confer robustness without updating the 7-million-parameter backbone.
5. **Estimate Statistical Sampling Uncertainty:** Apply patient-clustered non-parametric bootstrapping (10,000 resamples) to compute 95% percentile bootstrap confidence intervals for clean, robust, and demographic metrics, quantifying patient-cluster sampling uncertainty conditional on the fixed checkpoints and evaluated cohort.

### Research Questions
- **RQ1 (Optimization):** Does batch-wise macro Soft-F1 optimization introduce systematic probability saturation or gradient pathologies compared to Binary Cross-Entropy with logits?
- **RQ2 (Discrimination vs. Operating Threshold):** How does the trade-off between continuous ranking discrimination (ROC-AUC, Average Precision) and fixed-threshold metrics (F1 at $\tau=0.50$) manifest when transitioning from heuristic loss functions to proper scoring rules?
- **RQ3 (Adversarial Robustness):** What is the exact quantitative degradation of standard DenseNet-121 chest X-ray classifiers under bounded pixel-space perturbations ($\epsilon = 4/255$), and does PGD attack induce complete rank inversion?
- **RQ4 (Head-Only Defense):** Can Fast-AT restricted exclusively to a linear classification head restore adversarial discrimination without degrading clean performance or inducing probability collapse?
- **RQ5 (Fairness Dynamics):** How do demographic subgroup disparities (across recorded sex categories and age brackets) behave under adversarial perturbation, and does attack-induced gap shrinkage represent genuine fairness?

---

## 5. Dataset Description: CheXpert Small

The empirical investigations utilized the **CheXpert Small** dataset (Irvin et al., 2019), a large public repository of chest radiographs acquired at Stanford Hospital.

### Label Hierarchy and Target Pathologies
CheXpert provides automated rule-based labels for 14 radiographic observations derived from radiology reports using natural language processing. In accordance with the official CheXpert competition benchmark and project specifications, evaluation focuses on the **five consensus competition pathologies**:
1. **Atelectasis** (Class Index 0)
2. **Cardiomegaly** (Class Index 1)
3. **Consolidation** (Class Index 2)
4. **Edema** (Class Index 3)
5. **Pleural Effusion** (Class Index 4)

### Label Policy for Uncertain Annotations Across Developmental Stages
Medical annotators and natural language report extractors in CheXpert frequently assign an uncertain flag (`-1`) to ambiguous radiographic observations. In this study, uncertain labels were handled systematically stage by stage rather than under a uniform U-Zero assumption:

1. **Stage B0 (Historical Baseline Training Notebook `notebooke443e74d1d (1).ipynb`):**
   - Implemented the class-specific **"mixed" policy** adopted within the project's historical training code (notebook cell 5/8/16: `policy = ['ones', 'zeroes', 'mixed']`, configured with `policy[-1]`):
     - **Atelectasis** and **Cardiomegaly**: uncertain annotations (`-1`) were mapped to positive (`+1`).
     - **Consolidation**, **Edema**, and **Pleural Effusion**: uncertain annotations (`-1`) were mapped to negative (`0`).
     - **Missing annotations / NaNs**: imputed to negative (`0`) via `fillna(0)`.
   - This mapping represents the specific operational policy implemented by the project's codebase rather than an official CheXpert benchmark standard; it does not claim to establish a clinical consensus on sensitivity priorities.
   - Mathematically, the binary ground truth $y_{ic} \in \{0, 1\}$ for image $i$ and class $c$ under B0 is defined as:
     $$y_{ic} = \begin{cases} 
     1, & \text{if raw annotation is } +1 \text{ (all classes)} \\ 
     1, & \text{if raw annotation is } -1 \text{ and } c \in \{\text{Atelectasis}, \text{Cardiomegaly}\} \\ 
     0, & \text{if raw annotation is } -1 \text{ and } c \in \{\text{Consolidation}, \text{Edema}, \text{Pleural Effusion}\} \\ 
     0, & \text{if raw annotation is } 0 \text{ or missing (NaN)} 
     \end{cases}$$

2. **Stages B1, B1.1, B1.2, and B1-R (Baseline Audits & Diagnostic Evaluations):**
   - Implemented the identical class-specific **"mixed" policy** directly in evaluation scripts (`src/evaluate_b1.py`, `src/evaluate_b1_r.py`) to faithfully assess the frozen historical B0 model without introducing confounding label distribution shifts.

3. **Stage B2 (Patient-Level Split Generation & Controlled Re-training):**
   - The exact class-specific **"mixed" policy** was formally codified during patient-level split creation in `src/prepare_patient_split.py` to produce ground-truth binary columns (`label_Atelectasis`, `label_Cardiomegaly`, `label_Consolidation`, `label_Edema`, `label_Pleural Effusion`) in `data/splits/b2_train_val_split.csv`.
   - These binary ground-truth labels were directly embedded and verified in the HDF5 pre-computed feature store (`extract_features_b2.py`, verified by file attribute `label_policy: "mixed (Atelectasis/Cardiomegaly uncertain->1; Others uncertain->0)"`) and utilized for training both B2-A and B2-B across all five random seeds.

4. **Stage B3 (Adversarial Robustness Baseline Evaluation):**
   - Evaluation scripts (`src/create_b3_cohort.py`, `src/evaluate_b3.py`) directly inherited the verified binary label columns from `b2_train_val_split.csv` for the 2,002-image cohort (`data/splits/b3_core_cohort_2002.csv`), maintaining complete label policy continuity.

5. **Stage B4 (Fast Adversarial Training Pilot):**
   - Cohort generation and training scripts (`src/create_b4_cohort.py`, `src/train_b4.py`, `src/evaluate_b4.py`) inherited the identical binary label columns from `b2_train_val_split.csv` for the 3,200-image training cohort (`data/splits/b4_train_cohort_3200.csv`) and evaluated on the identical 2,002-image B3 cohort.

6. **Patient-Clustered Bootstrap Statistical Analysis:**
   - Evaluated the frozen prediction artifacts against the exact binary ground-truth labels established by the mixed policy in `b3_core_cohort_2002.csv`.

### Demographic Attributes
Patient metadata extracted from CheXpert headers include:
- **Recorded Sex:** Recorded sex categories (`Male`, `Female`) from CheXpert metadata. No non-binary records exist in CheXpert Small.
- **Age:** Continuous integer representing patient age in years at acquisition (range: 18 to 90). In Stages B2–B4, age was categorized into four discrete, clinically relevant brackets verified in `src/create_b3_cohort.py`:
  - Category 1: Age ≤40 ($18 \le \text{Age} \le 40$, programmatic bin label `"<40"`)
  - Category 2: Age 41–60 ($41 \le \text{Age} \le 60$, programmatic bin label `"41-60"`)
  - Category 3: Age 61–75 ($61 \le \text{Age} \le 75$, programmatic bin label `"61-75"`)
  - Category 4: Age >75 ($76 \le \text{Age} \le 90$, programmatic bin label `">75"`)
- **Racial and Ethnic Identity:** The official CheXpert release contains no racial or ethnic identifiers. Consequently, racial fairness cannot be evaluated; this limitation is explicitly declared.

---

## 6. Original Stage B0 Architecture, Training Configuration, and Limitations

### Model Architecture
The historical baseline model (`FARMUR_CXR_B0.keras`) utilized a standard **DenseNet-121** convolutional architecture (Huang et al., 2017):
- **Feature Extractor:** 121-layer DenseNet initialized with ImageNet pre-trained weights.
- **Pooling Layer:** Global Average Pooling 2D (`GlobalAveragePooling2D`), compressing feature maps to a 1,024-dimensional embedding vector $h \in \mathbb{R}^{1024}$.
- **Classification Head:** Single fully connected linear layer (`Dense(5)`), parameterized by weight matrix $W \in \mathbb{R}^{1024 \times 5}$ and bias vector $b \in \mathbb{R}^5$ (5,125 trainable parameters), followed by an element-wise sigmoid activation:
  $$\hat{y}_{ic} = \sigma(z_{ic}) = \frac{1}{1 + e^{-z_{ic}}}, \quad z_{ic} = h_i W_{*,c} + b_c$$

### Historical Training Configuration (from Kaggle Notebook `notebooke443e74d1d (1).ipynb`)
- **Loss Function:** Custom batch-wise macro Soft-F1 loss with numerical smoothing parameter $\epsilon = 10^{-16}$.
- **Optimizer:** RMSprop with initial learning rate $\eta = 0.001$, discounting factor $\rho = 0.9$, $\epsilon = 10^{-7}$.
- **Batch Size:** $B = 16$.
- **Image Resolution:** $224 \times 224$ pixels, 3 channels (RGB replication of grayscale X-rays), pixel normalization scaled by $1/255.0$.
- **Data Augmentation:** Real-time affine transformations via Keras `ImageDataGenerator` configured with rotation range of 20° (`rotation_range=20`), shear range of 0.2 (`shear_range=0.2`), zoom range of 0.2 (`zoom_range=0.2`), width shift range of 0.2 (`width_shift_range=0.2`), height shift range of 0.2 (`height_shift_range=0.2`), horizontal flip enabled (`horizontal_flip=True`), and pixel rescaling by 1/255.0 (`rescale=1./255`).

### Critical Methodological Limitations of B0
1. **Absence of an Internal Patient-Level Split:** The original B0 training procedure did not establish an internal patient-level training/validation split within its training partition (unlike the later B2 experiment, which explicitly partitioned patients into 162,155 training and 28,872 validation images). Subsequent audit verified that patient overlap between the official CheXpert training and validation sets was zero. Therefore, while B0 lacked an internal patient-level partitioning during model tuning, there was no actual train-validation patient leakage between the official CheXpert `train.csv` and `valid.csv` cohorts.
2. **The Unresolved Historical Metric Discrepancy:** A critical audit of historical B0 artifacts revealed an unresolved discrepancy across three sources of information:
   - **Screenshot and Documentation Reports:** Informal documentation and run screenshots reported a validation Macro F1 $\approx 0.56$ and validation loss $\approx 0.45$.
   - **Notebook Saved Execution Outputs:** The actual saved cell execution outputs in the original Kaggle notebook (`notebooke443e74d1d (1).ipynb`, Cell 29) record `val_macro_f1: 0.3991` with `val_loss: 0.5547` (Epoch 1) and `val_loss: 0.5886` (Epoch 2).
   - **Single-Batch Validation Configuration:** Inspection of the notebook source code (Cells 19 and 29) revealed that validation was evaluated via `validation_data=(test_X, test_Y)`, where `test_X, test_Y = next(base_gen.flow_from_dataframe(..., batch_size=16))`. Thus, validation metrics during training were evaluated on a single, randomly augmented mini-batch of 16 images rather than the full 202-image cohort.
   Because the specific execution state that generated the screenshot-reported figures ($\approx 0.56$) was not preserved, it cannot be asserted that the screenshot-reported figures are conclusively the exact outputs of the saved notebook evaluation. This historical discrepancy remains explicitly unresolved.

---

## 7. Stage B1 Full-Validation Evaluation

Stage B1 performed the first deterministic evaluation of `FARMUR_CXR_B0.keras` across all $N = 202$ frontal radiographs in the official CheXpert validation set (`valid.csv`), without data augmentation, at decision threshold $\tau = 0.50$.

### Stage B1 Quantitative Results (N = 202)
- **Macro F1-Score:** **0.4370** (substantially below the reported B0 value of 0.56)
- **Macro ROC-AUC:** **0.6019**
- **Macro Precision:** **0.3896**
- **Macro Sensitivity (Recall):** **0.7527**
- **Macro Specificity:** **0.3397**
- **Macro Soft-F1 Loss:** **0.5683**

### Per-Pathology Performance Breakdown (B1)
| Pathology | Prevalence ($N=202$) | Precision | Sensitivity | Specificity | F1-Score | ROC-AUC | Saturation Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Atelectasis** | 37.1% (75/202) | 0.3713 | 1.0000 | 0.0000 | 0.5415 | **0.5000** | **Total Positive Saturation (100% $\ge 0.5$)** |
| **Cardiomegaly** | 32.7% (66/202) | 0.5067 | 0.5758 | 0.7279 | 0.5390 | 0.6966 | Active Discrimination |
| **Consolidation** | 15.8% (32/202) | 0.5455 | 0.1875 | 0.9706 | 0.2791 | 0.8127 | Active Discrimination |
| **Edema** | 20.8% (42/202) | 0.2079 | 1.0000 | 0.0000 | 0.3443 | **0.5000** | **Total Positive Saturation (100% $\ge 0.5$)** |
| **Pleural Effusion** | 31.7% (64/202) | 0.3168 | 1.0000 | 0.0000 | 0.4812 | **0.5000** | **Total Positive Saturation (100% $\ge 0.5$)** |

The B1 evaluation confirmed that for three of the five pathologies (Atelectasis, Edema, Pleural Effusion), every single prediction was positive at $\tau=0.50$. Specificity was exactly **0.0000**, and the resulting probability ROC-AUC was **0.5000**, representing a total absence of ranking information on the evaluated cohort due to identical probability ties.

---

## 8. Stage B1.1 Prediction Saturation Audit

Stage B1.1 conducted a granular audit of the probability distributions produced by `FARMUR_CXR_B0.keras` across the 202 validation images to understand why three classes collapsed.

### Probability Distribution Metrics
| Pathology | Probability Mean $\pm$ Std | Min Prob | Median Prob | Max Prob | Count Exactly 1.000000 | Count $\ge 0.50$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | $1.0000 \pm 0.0000$ | 1.000000 | 1.000000 | 1.000000 | **202 / 202 (100.0%)** | 202 (100.0%) |
| **Cardiomegaly** | $0.4190 \pm 0.4357$ | 0.000000 | 0.158200 | 1.000000 | 0 / 202 (0.0%) | 86 (42.6%) |
| **Consolidation** | $0.1194 \pm 0.2720$ | 0.000000 | 0.000010 | 1.000000 | 0 / 202 (0.0%) | 11 (5.4%) |
| **Edema** | $1.0000 \pm 0.0000$ | 1.000000 | 1.000000 | 1.000000 | **202 / 202 (100.0%)** | 202 (100.0%) |
| **Pleural Effusion** | $1.0000 \pm 0.0000$ | 1.000000 | 1.000000 | 1.000000 | **202 / 202 (100.0%)** | 202 (100.0%) |

The audit proved that identical saturated probabilities produce completely tied probability scores across all 202 images for Atelectasis, Edema, and Pleural Effusion (rounded in 32-bit floating point precision to exactly $1.00000000$). These flat ties completely eliminate probability-based discrimination, yielding an uninformative ROC-AUC of 0.5000 due strictly to identical probability ties.

Crucially, this post-sigmoid saturation did not imply that all continuous discriminatory information was absent in the network. Distinct continuous pre-sigmoid logits ($z_{ic}$) were still actively generated by the linear classification layer prior to the sigmoid transformation. However, because the logits were driven into extreme positive ranges ($z \in [+17, +32]$), the exponential compression of the sigmoid function flattened these distinct values into identical saturated output probabilities. As subsequently uncovered in the Stage B1-R logit audit (Section 10), evaluating continuous pre-sigmoid logits directly revealed non-trivial—and in fact, inverted—continuous ranking associations (Logit ROC-AUCs of 0.3607 for Atelectasis, 0.3388 for Edema, and 0.3247 for Pleural Effusion). Thus, while probability-ranking information was completely eliminated due to ties at the post-sigmoid stage, continuous ranking structure remained present in the underlying logits, exhibiting systematic rank inversion rather than arbitrary random noise.

---

## 9. Stage B1.2 Loss and Gradient Analysis

Stage B1.2 investigated the mathematical properties of the macro Soft-F1 loss and formulated explanatory hypotheses for the observed probability saturation.

### Mathematical Formulation of Batch Macro Soft-F1
In Cell 25 of the original notebook, the objective was defined over mini-batch $B=16$ as:
$$\mathcal{L}_{\text{Soft-F1}} = 1 - \frac{1}{C} \sum_{c=1}^C \frac{2 \cdot \text{tp}_c}{2 \cdot \text{tp}_c + \text{fp}_c + \text{fn}_c + \epsilon}$$
where continuous surrogates for true positives ($\text{tp}_c$), false positives ($\text{fp}_c$), and false negatives ($\text{fn}_c$) were computed as:
$$\text{tp}_c = \sum_{i=1}^B \hat{y}_{ic} y_{ic}, \quad \text{fp}_c = \sum_{i=1}^B \hat{y}_{ic} (1 - y_{ic}), \quad \text{fn}_c = \sum_{i=1}^B (1 - \hat{y}_{ic}) y_{ic}$$
Substituting these definitions simplifies the denominator:
$$2 \cdot \text{tp}_c + \text{fp}_c + \text{fn}_c = \sum_{i=1}^B (\hat{y}_{ic} + y_{ic})$$
Hence, the continuous Soft-F1 score for class $c$ is:
$$\text{Soft-F1}_c = \frac{2 \sum_{i=1}^B \hat{y}_{ic} y_{ic}}{\sum_{i=1}^B \hat{y}_{ic} + \sum_{i=1}^B y_{ic} + \epsilon}$$

### Exact Mathematical Property: Zero-Gradient on Negative Batches
Differentiating $\text{Soft-F1}_c$ with respect to the network's predicted probability $\hat{y}_{kc}$ for sample $k$ yields:
$$\frac{\partial \text{Soft-F1}_c}{\partial \hat{y}_{kc}} = \frac{2 y_{kc} \left( \sum_{i=1}^B \hat{y}_{ic} + \sum_{i=1}^B y_{ic} + \epsilon \right) - 2 \left( \sum_{i=1}^B \hat{y}_{ic} y_{ic} \right)}{\left( \sum_{i=1}^B \hat{y}_{ic} + \sum_{i=1}^B y_{ic} + \epsilon \right)^2}$$

As a direct mathematical property of this formulation:
- In any mini-batch where class $c$ does not appear ($y_{ic} = 0$ for all $i \in \{1, \dots, B\}$):
  $$\text{tp}_c = 0 \implies \text{Soft-F1}_c = 0 \implies \frac{\partial \text{Soft-F1}_c}{\partial \hat{y}_{kc}} = 0$$
  The gradient is identically zero for all samples in the batch. Consequently, the network receives **zero gradient penalty** for predicting elevated probabilities on negative samples whenever a mini-batch lacks positive examples.

### Supported Explanatory Interpretation / Hypothesis
In batches containing sparse positive examples (e.g., exactly one positive sample), the gradient strongly encourages increasing $\hat{y}_{1c}$ toward 1.0, while penalties on negative samples $\hat{y}_{i>1,c}$ are attenuated by the squared denominator. Over thousands of mini-batch updates, this asymmetric dynamic provides a well-supported explanatory hypothesis for the observed positive logit drift and optimization stagnation toward high recall. However, because the historical step-by-step training trajectory of B0 was not recorded, this mechanism is presented as a mathematically grounded explanatory hypothesis rather than a definitively proven historical trajectory.

---

## 10. Stage B1-R Interpolation Sensitivity Analysis

Stage B1-R tested whether the probability saturation observed in B1 was influenced by image resizing interpolation:
- B1 used **bilinear interpolation** (TensorFlow default).
- The original Kaggle notebook used **nearest-neighbor interpolation** (`Image.NEAREST`).

Stage B1-R re-evaluated `FARMUR_CXR_B0.keras` using exact nearest-neighbor interpolation and extracted pre-sigmoid continuous logits $z_{ic}$ to test whether continuous logits contained ranking discrimination.

### Quantitative Comparison: Bilinear (B1) vs. Nearest-Neighbor (B1-R)
| Metric | Bilinear (B1) | Nearest-Neighbor (B1-R) | Difference |
| :--- | :---: | :---: | :---: |
| **Macro F1-Score** | 0.4370 | 0.4521 | +0.0151 |
| **Macro Probability ROC-AUC** | 0.6019 | 0.5953 | -0.0066 |
| **Macro Soft-F1 Loss** | 0.5683 | 0.5409 | -0.0274 |

### Logit Discrimination Recovery Test
| Pathology | Probability AUC (B1-R) | Logit AUC (B1-R) | Logit Ranking Gain | Logit Range $[z_{\min}, z_{\max}]$ | Saturation Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Atelectasis** | 0.5000 | **0.3607** | **-0.1393** | $[+19.11, +31.10]$ | Inverse ranking association |
| **Cardiomegaly** | 0.6878 | **0.6878** | $\pm 0.0000$ | $[-20.12, +14.05]$ | Identical rank order |
| **Consolidation** | 0.7884 | **0.7884** | $\pm 0.0000$ | $[-55.10, +9.90]$ | Identical rank order |
| **Edema** | 0.5000 | **0.3388** | **-0.1612** | $[+17.84, +30.55]$ | Inverse ranking association |
| **Pleural Effusion** | 0.5000 | **0.3247** | **-0.1753** | $[+18.45, +32.18]$ | Inverse ranking association |

### Key Findings of B1-R
1. **Interpolation Sensitivity & Persistent Saturation:** Changing interpolation altered some aggregate metrics (Macro F1 increased by $+0.0151$, Prob AUC decreased by $-0.0066$, Soft-F1 loss decreased by $-0.0274$). However, changing interpolation did **not** resolve the three-class probability saturation: Atelectasis, Edema, and Pleural Effusion remained 100% saturated at $1.000000$. This confirmed that saturation was driven by the trained model weights rather than interpolation choice.
2. **Inverse Ranking Association on Continuous Logits:** For the three saturated classes, the continuous logits $z$ were not tied (each sample possessed a distinct floating-point logit), but they exhibited an **inverse ranking association** with true disease status on the evaluated cohort (Logit AUCs between 0.3247 and 0.3607, where values below 0.50 indicate that negative cases systematically received higher logits than positive cases).

---

## 11. Stage B2 Experimental Design and Results

Stage B2 was designed to rigorously test whether replacing the batch-wise macro Soft-F1 loss with numerically stable Binary Cross-Entropy with logits would eliminate saturation and restore diagnostic ranking.

### Experimental Controls
To support scientific validity, key experimental factors were controlled:
1. **Patient-Level Split:** The training cohort was split strictly by `patient_id`. The full training set comprised **162,155 images across 54,854 unique patients**; the internal validation set comprised **28,872 images across 9,680 unique patients**. Zero patient overlap existed between splits.
2. **Frozen Feature Extraction:** The DenseNet-121 convolutional backbone was evaluated in inference mode to extract frozen 1,024-dimensional feature representations ($h \in \mathbb{R}^{1024}$) for all 191,027 images, verified with internal SHA256 checksums (`results/b2_feature_extraction_final_report.md`).
3. **Head Architecture:** Exactly one trainable `Dense(5)` layer (5,125 parameters).
4. **Matched Random Seeds:** Five independent paired runs (Seeds 42, 43, 44, 45, 46) initialized with `GlorotUniform(seed=s)`.
5. **Update Budget:** Exactly 23,880 optimizer updates (~2.356 epochs on 162,155 images, batch size 16) per arm, using RMSprop ($\eta=0.001$).

### Mathematical Objectives
- **Arm B2-A (Macro Soft-F1):**
  $$\mathcal{L}_{\text{B2-A}} = 1 - \frac{1}{C} \sum_{c=1}^C \frac{2 \sum_{i=1}^B \sigma(z_{ic}) y_{ic}}{\sum_{i=1}^B \sigma(z_{ic}) + \sum_{i=1}^B y_{ic} + 10^{-16}}$$
- **Arm B2-B (Binary Cross-Entropy with Logits):**
  $$\mathcal{L}_{\text{B2-B}} = \frac{1}{B \cdot C} \sum_{i=1}^B \sum_{c=1}^C \left[ \max(z_{ic}, 0) - z_{ic} \cdot y_{ic} + \log(1 + e^{-|z_{ic}|}) \right]$$

### Global 5-Seed Paired Comparison Results (N = 28,872 Internal Validation Images)
Values reported below represent sample means $\pm$ sample standard deviations ($ddof=1$) across the five matched random seeds (Seeds 42–46), reconciled directly against `results/b2/b2_seeds_summary.csv` and `results/b2/five_seeds_detailed_eval.json`.

| Metric | Arm B2-A (Macro Soft-F1) | Arm B2-B (BCE with Logits) | Paired Difference ($\Delta = \text{B} - \text{A}$) | Statistical Significance Test |
| :--- | :---: | :---: | :---: | :--- |
| **Macro Logit ROC-AUC** | $0.5619 \pm 0.0461$ | **$0.6983 \pm 0.0006$** | **$+0.1365 \pm 0.0462$** | Paired t-test: $t=6.6118, p=0.0027$; Exact Wilcoxon: $W=0.0, p=0.0625$ |
| **Macro Prob ROC-AUC** | $0.5819 \pm 0.0374$ | **$0.6983 \pm 0.0006$** | **$+0.1165 \pm 0.0375$** | Paired t-test: $t=6.9452, p=0.0022$; Exact Wilcoxon: $W=0.0, p=0.0625$ |
| **Macro Average Precision (AP)**| $0.2804 \pm 0.0319$ | **$0.3961 \pm 0.0004$** | **$+0.1157 \pm 0.0320$** | Paired t-test: $t=8.0827, p=0.0012$; Exact Wilcoxon: $W=0.0, p=0.0625$ |
| **Macro F1-Score ($\tau=0.50$)**| **$0.4044 \pm 0.0163$** | $0.2321 \pm 0.0253$ | **$-0.1723 \pm 0.0360$** | Paired t-test: $t=-10.6966, p=0.0004$; Exact Wilcoxon: $W=0.0, p=0.0625$ |
| **BCE Validation Loss** | $8.8184 \pm 2.6685$ | **$0.4694 \pm 0.0104$** | **$-8.3491 \pm 2.6713$** | Paired t-test: $t=-6.9880, p=0.0022$ |
| **Sex AUC Gap ($|\text{M}-\text{F}|$)**| $0.0072 \pm 0.0024$ | $0.0083 \pm 0.0015$ | **$+0.0011 \pm 0.0031$** | 95% CI: $[-0.0027, +0.0050]$; Paired t-test: $t=0.8132, p=0.4618$; Exact Wilcoxon: $W=5.0, p=0.6250$ |
| **Age AUC Gap ($\max-\min$)** | $0.0439 \pm 0.0103$ | $0.0622 \pm 0.0027$ | **$+0.0183 \pm 0.0115$** | 95% CI: $[+0.0041, +0.0325]$; Paired t-test: $t=3.5674, p=0.0234$; Exact Wilcoxon: $W=0.0, p=0.0625$ |

### Statistical Testing and Sample Size Limitations ($N=5$)
Under the parametric paired t-test, the improvement in Macro Logit ROC-AUC is statistically significant ($t = 6.6118, p = 0.0027$). Under the non-parametric exact two-sided Wilcoxon signed-rank test, $W = 0.0$ with $p = 0.0625$. With a sample size of $N=5$ paired seeds, the minimum possible two-sided exact Wilcoxon p-value is $(1/2)^{5-1} = 1/16 = 0.0625$ (achieved when all 5 pairs show positive differences). Consequently, the Wilcoxon test cannot achieve $p < 0.05$ at $N=5$; this reflects the mathematical boundary of the test at small sample sizes and must not be interpreted as evidence of no effect.

### Ranking Discrimination (AUC/AP) vs. Operating Threshold Metrics (F1 at $\tau=0.50$)
A key finding of Stage B2 is the distinction between ranking metrics and single-threshold metrics:
- BCE with logits substantially outperformed Soft-F1 in **ranking discrimination** (Macro Logit ROC-AUC: $0.6983$ vs. $0.5619$; Average Precision: $0.3961$ vs. $0.2804$).
- Soft-F1 produced a higher nominal **F1-score at threshold 0.50** ($0.4044$ vs. $0.2321$).

**Explanation of the Distinction:**
ROC-AUC and Average Precision evaluate continuous ranking performance across all possible decision thresholds, independent of any fixed cut-off. In contrast, F1 evaluated at a single arbitrary threshold ($\tau = 0.50$) depends heavily on the specific score distribution and operating threshold alignment. Under BCE with logits, uncalibrated raw sigmoid outputs at a default cutoff of $\tau=0.50$ yielded high specificity but lower recall on imbalanced pathologies. Soft-F1, by contrast, artificially drove logits into extreme positive regimes, inflating nominal F1 at $\tau=0.50$ despite degraded continuous ranking discrimination. We note that dedicated threshold optimization and calibration experiments were not conducted; thus, calibration was not formally established.

### Demographic Disparity Assessment in Stage B2 ($N = 28,872$)
Demographic analysis on the uncorrupted internal validation cohort ($N = 28,872$) across the five matched seeds revealed distinct behavior across demographic attributes:
1. **Sex Disparity Gap ($|\text{AUC}_M - \text{AUC}_F|$):** In logit space, Arm B2-A yielded a mean sex gap of $0.0072 \pm 0.0024$, whereas Arm B2-B yielded $0.0083 \pm 0.0015$. The paired difference was small and statistically non-significant ($\Delta = +0.0011 \pm 0.0031$, 95% CI: $[-0.0027, +0.0050]$, $t = 0.8132, p = 0.4618$). As noted in `results/b2/b2_loss_comparison_report.md`, the narrow sex gap in B2-A cannot be cited as evidence of algorithmic equity; the model suffered severe, near-total discrimination failure across both male and female patients alike (Male AUC: $0.5646$, Female AUC: $0.5574$). Equal degradation does not constitute fairness.
2. **Age Disparity Gap ($\max - \min$):** In logit space, the age-based AUC gap increased from $0.0439 \pm 0.0103$ in B2-A to $0.0622 \pm 0.0027$ in B2-B ($\Delta = +0.0183 \pm 0.0115$, 95% CI: $[+0.0041, +0.0325]$, $t = 3.5674, p = 0.0234$). This widening occurred because younger patients exhibited greater discrimination gains under BCE (Age ≤40 [18–40] AUC: $0.7294$, $\Delta = +0.1406$) than geriatric patients (Age >75 AUC: $0.6672$, $\Delta = +0.1166$). This empirical difference documents that BCE does not uniformly compress all demographic disparities across patient subgroups. We emphasize that this observed gap widening is a descriptive empirical finding on the CheXpert validation cohort; attributing it causally to geriatric clinical multi-morbidity or intrinsic objective bias is unsupported without controlled clinical confounder modeling.
3. **Preservation of Methodological Scope:** These five-seed B2 results on the full $N=28,872$ internal validation cohort must be distinguished from the subsequent patient-clustered bootstrap analysis (Section 14), which evaluated the dedicated $N=2,002$ cohort under adversarial attack.

---

## 12. Stage B3 Adversarial Robustness Baseline

Stage B3 evaluated the adversarial vulnerability of the frozen Stage B2-B models (Seeds 42–46) on the **core 2,002-image validation cohort** (`data/splits/b3_core_cohort_2002.csv`, 660 unique patients).

### Adversarial Threat Model
Evaluation adhered strictly to the standard white-box $L_\infty$ bounded pixel-space perturbation threat model:
- **Fast Gradient Sign Method (FGSM):**
  $$x_{\text{adv}} = \text{clip}\left( x + \epsilon \cdot \text{sign}\left( \nabla_x \mathcal{L}_{\text{BCE}}(f(x), y) \right), 0, 1 \right)$$
- **Projected Gradient Descent (PGD-10):**
  $$x^{(0)} = \text{clip}(x + \delta_0, 0, 1), \quad \delta_0 \sim \mathcal{U}(-\epsilon, +\epsilon)$$
  $$x^{(t+1)} = \text{clip}\left( x^{(t)} + \alpha \cdot \text{sign}\left( \nabla_{x^{(t)}} \mathcal{L}_{\text{BCE}}(f(x^{(t)}), y) \right), x - \epsilon, x + \epsilon \right) \cap [0, 1]$$
- **Parameters:** $L_\infty$ budget $\epsilon = 4/255 \approx 0.01569$, step size $\alpha = 1/255 \approx 0.00392$, iterations $T = 10$. Evaluated in deterministic inference mode (`training=False`). These represent standardized benchmark perturbations and do not reproduce real-world clinical acquisition artifacts.

### Stage B3 Five-Seed Summary Results (N = 2,002 images per seed)
Reconciled against `results/b3/b3_robustness_baseline_report.md` and `results/b3/b3_five_seed_summary.json`:

| Condition | Macro ROC-AUC (Mean $\pm$ Std) | Range [Min, Max] | Macro AP (Mean $\pm$ Std) | Sex AUC Gap | Age AUC Gap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean Baseline** | **$0.7054 \pm 0.0019$** | [0.7025, 0.7070] | $0.3860 \pm 0.0018$ | $0.0431 \pm 0.0031$ | $0.0588 \pm 0.0018$ |
| **FGSM ($\epsilon=4/255$)** | **$0.0977 \pm 0.0148$** | [0.0781, 0.1157] | **$0.1332 \pm 0.0017$** | $0.0130 \pm 0.0018$ | $0.0655 \pm 0.0055$ |
| **PGD-10 ($\epsilon=4/255$)**| **$0.0156 \pm 0.0085$** | [0.0051, 0.0256] | $0.1277 \pm 0.0004$ | $0.0041 \pm 0.0022$ | $0.0124 \pm 0.0062$ |

### Seed 42 Detailed Breakdown
- **Clean:** Macro ROC-AUC = **0.7061**, Macro AP = **0.3882**, Macro F1 = 0.3564, Sensitivity = 1.0000, Specificity = 0.0000, Positive Rate = 100.0%.
- **FGSM:** Macro ROC-AUC = **0.0983**, Macro AP = **0.1315**, Macro F1 = 0.3564, Sensitivity = 1.0000, Specificity = 0.0000, Positive Rate = 100.0%.
- **PGD-10:** Macro ROC-AUC = **0.0166**, Macro AP = **0.1276**, Macro F1 = 0.3564, Sensitivity = 1.0000, Specificity = 0.0000, Positive Rate = 100.0%.

### Independent Audit of Stage B3
An independent audit (`results/b3/audit/b3_independent_audit_report.md`) recalculated all metrics directly from saved prediction CSVs:
- **Discrimination and Thresholded Metrics:** Exactly **390 / 390** non-loss metrics matched within numerical tolerance ($< 10^{-4}$).
- **BCE Loss Discrepancy Note:** 14 comparisons exhibited a minor difference between batch-mean BCE loss ($0.7287$) and sample-weighted empirical risk ($0.7280$). This was mathematically traced to the 126th batch containing 2 images instead of 16 ($125 \times 16 + 2 = 2002$). Sample-weighted loss was confirmed as the true dataset empirical risk.
- **Clean Baseline Threshold Behavior and Specificity Collapse:** Detailed inspection of `results/b3/b3_b_seed42_predictions.csv` confirmed that **under clean evaluation as well as under adversarial attack**, all 2,002 predictions across all five pathologies exceeded 0.50 (probabilities strictly within $[0.5001, 0.7195]$). At the standard operating threshold of $\tau = 0.50$, the clean model yielded a 100.0% Positive Prediction Rate, Sensitivity of 1.0000, Specificity of 0.0000, and Macro F1 of 0.3564 (matching the exact prevalence harmonic mean $\frac{2P}{P+1}$).
- **Coexistence of Ranking Discrimination and Fixed-Threshold Collapse:** The coexistence of a strong continuous Macro ROC-AUC of **0.7061** with zero operational specificity at $\tau = 0.50$ is mathematically explained by score calibration: ROC-AUC evaluates the invariant rank order of predictions across all possible operating thresholds. Because the uncalibrated positive logits ($z \in [0.0004, 0.942]$) never crossed below zero, every predicted probability $\sigma(z)$ exceeded 0.50. However, true positive cases were systematically assigned higher continuous risk scores than true negative cases within this positive band, preserving continuous diagnostic discrimination. This highlights that without post-hoc threshold selection or Platt/temperature scaling, fixed default thresholds ($\tau=0.50$) can fail completely despite robust underlying discrimination.
- **Verification of Attack Specificity:** Under both FGSM and PGD-10, all 2,002 predictions across all five pathologies remained strictly $\ge 0.50$ (Positive Prediction Rate = 100%, Specificity = 0.0000).
- **Inverse Ranking Association:** The collapse to PGD-10 Macro ROC-AUC = 0.0156 (and 0.0166 for Seed 42) indicates a near-complete inverse ranking association on the evaluated cohort, where negative cases systematically received higher predicted risk than positive cases under attack.

---

## 13. Stage B4 Fast Adversarial Training (Fast-AT) Pilot

Stage B4 evaluated whether an image-space Fast Adversarial Training (Fast-AT) pilot (Wong et al., 2020) applied exclusively to the classification head could establish adversarial robustness on Apple Silicon hardware.

### Training Configuration
- **Backbone:** DenseNet-121 frozen in inference mode (`training=False`).
- **Classification Head:** Linear `Dense(5)` initialized from B2-B Seed 42 (`b2_b_seed42_step23880.weights.h5`). Trainable parameters: exactly 5,125.
- **Training Cohort:** 3,200 images across 1,007 patient clusters (`data/splits/b4_train_cohort_3200.csv`). Zero overlap with B3 evaluation cohort.
- **Fast-AT Procedure:** Uniform initial random step $\delta_0 \sim \mathcal{U}(-4/255, +4/255)$, single gradient ascent step $\alpha = 5/255$, projection into $L_\infty$ ball, pixel clipping to $[0, 1]$.
- **Objective:** $\mathcal{L}_{\text{total}} = 0.5 \cdot \text{BCE}(y, f(x)) + 0.5 \cdot \text{BCE}(y, f(x_{\text{adv}}))$.
- **Hardware Budget:** 2 epochs (400 optimizer updates, batch size 16), RMSprop ($\eta=10^{-4}$). Training runtime: 34.50 minutes; evaluation runtime: 75.06 minutes.

### Empirical Results: B4 Seed 42 vs. B2-B Seed 42 Baseline (N = 2,002 images)
| Evaluation Metric | Baseline B2-B Seed 42 | Fast-AT B4 Seed 42 | Absolute Difference ($\Delta$) | Outcome Assessment |
| :--- | :---: | :---: | :---: | :--- |
| **Clean Macro ROC-AUC** | **0.7061** | 0.6541 | **-0.0520** | Statistically significant degradation |
| **Clean Macro AP** | **0.3882** | 0.3335 | **-0.0547** | Statistically significant degradation |
| **FGSM Macro ROC-AUC** | 0.0983 | **0.2479** | **+0.1496** | Shift upward, but remains $< 0.50$ |
| **FGSM Macro AP** | 0.1315 | **0.1680** | **+0.0366** | Modest increase |
| **PGD-10 Macro ROC-AUC** | 0.0166 | **0.2595** | **+0.2428** | Shift upward, but remains $< 0.50$ |
| **PGD-10 Macro AP** | 0.1276 | **0.1480** | **+0.0203** | Modest increase |
| **Clean Pos. Prediction Rate**| 100.0% | 100.0% | $\pm 0.0\%$ | Total positive saturation |
| **PGD-10 Pos. Prediction Rate**| 100.0% | 100.0% | $\pm 0.0\%$ | Total positive saturation |
| **Clean Sensitivity / Specificity**| 1.000 / 0.000 | 1.000 / 0.000 | $\pm 0.000$ | Zero specificity |
| **PGD-10 Sensitivity / Specificity**| 1.000 / 0.000 | 1.000 / 0.000 | $\pm 0.000$ | Zero specificity |
| **Clean Sex AUC Gap** | 0.0414 | 0.0406 | -0.0008 | Statistically unchanged |
| **PGD-10 Sex AUC Gap** | 0.0040 | 0.0168 | +0.0128 | Expansion due to partial floor lift |

*\*Note on Paired Differences and Intermediate Rounding:* In accordance with standard statistical reporting, differences ($\Delta$) are computed directly from unrounded full-precision evaluation artifacts and then rounded to four decimal places ($\Delta \text{AP}_{\text{FGSM}} = +0.0366$, $\Delta \text{AUC}_{\text{PGD-10}} = +0.2428$, $\Delta \text{AP}_{\text{PGD-10}} = +0.0203$). Subtracting pre-rounded four-decimal table entries yields slightly different figures ($0.1680 - 0.1315 = +0.0365$, $0.2595 - 0.0166 = +0.2429$, $0.1480 - 0.1276 = +0.0204$) due to intermediate floating-point rounding.*

### Outcome Interpretation and Scope
1. **Inverse Ranking Association ($AUC < 0.50$):** Although PGD-10 AUC increased from $0.0166$ to $0.2595$, **an AUC of 0.2595 remains below 0.5000, representing an inverse ranking association on the evaluated cohort**. The model remained degraded under attack.
2. **Probability Collapse:** On clean images, raw predicted probabilities collapsed into an ultra-narrow range $[0.50000000, 0.50012900]$ (mean $\approx 0.500002$, std $< 10^{-5}$). All 30,030 evaluation predictions across all conditions were $\ge 0.50$.
3. **Scope of Conclusion:** **The tested single-seed Fast-AT configuration, restricted to a frozen DenseNet-121 backbone and a trainable linear head, did not establish a successful adversarial defense.** This conclusion reflects the specific head-only, single-step pilot tested on Seed 42 and does not establish the failure of all head-only defense strategies or full-network adversarial training.

---

## 14. Patient-Clustered Bootstrap Statistical Analysis

To quantify patient-cluster sampling uncertainty conditional on the fixed model checkpoints and evaluation cohort, a **patient-clustered non-parametric bootstrap analysis** was executed with **10,000 repetitions** (seed `20261119`).

### Methodology
- **Sampling Unit:** `patient_id` ($N = 660$ clusters).
- **Multiplicity Preservation:** In each replicate, 660 clusters were drawn with replacement. All images belonging to a selected patient were included, preserving patient multiplicity.
- **Paired Resampling:** Identical patient resamples were evaluated across both B2-B and B4 models.
- **Confidence Intervals:** 95% percentile bootstrap confidence intervals $[2.5\%, 97.5\%]$.
- **Scope of Uncertainty:** These bootstrap confidence intervals strictly quantify patient-cluster sampling uncertainty conditional on the fixed trained model checkpoints and the evaluated 2,002-image cohort. They do not capture training-seed stochasticity, split partition variability, or external-population domain shifts.
- **Degenerate Sample Accounting:** Exactly 1 replicate out of 10,000 (repetition index 1094) sampled zero positive cases of Consolidation in the $>75$ age bracket (`pos=0, neg=329`). In accordance with the non-substitution protocol, its ROC-AUC and the corresponding Max-Min Age Gap were recorded as `NaN` rather than zero-filled, resulting in 9,999 valid replicates (99.99%) for the $>75$ age subgroup and the Max-Min Age Gap calculations. In contrast, the overall cohort analysis, class-level metrics, and sex subgroup analyses retained 10,000 / 10,000 valid repetitions (100.0%).

### Summary of Macro Bootstrap Distributions (10,000 Replications)
| Model | Condition | Metric | Point Estimate | Bootstrap Mean | Bootstrap Std | 95% Percentile CI |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **B3 Seed 42** | Clean | Macro ROC-AUC | 0.7061 | 0.7060 | 0.0090 | [0.6883, 0.7233] |
| **B3 Seed 42** | Clean | Macro AP | 0.3882 | 0.3902 | 0.0130 | [0.3644, 0.4152] |
| **B3 Seed 42** | PGD-10 | Macro ROC-AUC | 0.0166 | 0.0166 | 0.0017 | [0.0134, 0.0199] |
| **B3 Seed 42** | PGD-10 | Macro AP | 0.1276 | 0.1277 | 0.0053 | [0.1175, 0.1382] |
| **B4 Seed 42** | Clean | Macro ROC-AUC | 0.6541 | 0.6540 | 0.0090 | [0.6362, 0.6715] |
| **B4 Seed 42** | Clean | Macro AP | 0.3335 | 0.3353 | 0.0119 | [0.3117, 0.3585] |
| **B4 Seed 42** | PGD-10 | Macro ROC-AUC | 0.2595 | 0.2596 | 0.0079 | [0.2444, 0.2752] |
| **B4 Seed 42** | PGD-10 | Macro AP | 0.1480 | 0.1484 | 0.0056 | [0.1372, 0.1596] |

### Paired Differences ($B4 - B2\_B$ Seed 42 on Identical Resamples)
| Condition | Metric | Point Estimate $\Delta$ | Bootstrap Mean $\Delta$ | Bootstrap Std | 95% Percentile CI | Statistically Significant? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean** | **Macro ROC-AUC** | **-0.0520** | -0.0520 | 0.0064 | **[-0.0647, -0.0394]** | **Yes (Degradation)** |
| **Clean** | **Macro AP** | **-0.0547** | -0.0549 | 0.0082 | **[-0.0714, -0.0393]** | **Yes (Degradation)** |
| **FGSM** | **Macro ROC-AUC** | **+0.1496** | +0.1495 | 0.0075 | **[+0.1347, +0.1642]** | **Yes (Shift Upward)** |
| **FGSM** | **Macro AP** | **+0.0366** | +0.0372 | 0.0031 | **[+0.0315, +0.0435]** | **Yes (Shift Upward)** |
| **PGD-10**| **Macro ROC-AUC** | **+0.2428** | +0.2430 | 0.0083 | **[+0.2270, +0.2596]** | **Yes (Shift Upward)** |
| **PGD-10**| **Macro AP** | **+0.0203** | +0.0207 | 0.0014 | **[+0.0179, +0.0236]** | **Yes (Shift Upward)** |

### Per-Pathology Paired Primary Differences (PGD-10 Condition)
| Pathology | Metric | Point Estimate $\Delta$ | Bootstrap Mean $\Delta$ | Bootstrap Std | 95% Percentile CI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Atelectasis** | ROC-AUC | +0.1847 | +0.1849 | 0.0119 | [+0.1621, +0.2087] |
| **Cardiomegaly** | ROC-AUC | +0.3100 | +0.3099 | 0.0187 | [+0.2740, +0.3475] |
| **Consolidation** | ROC-AUC | +0.4069 | +0.4070 | 0.0273 | [+0.3528, +0.4605] |
| **Edema** | ROC-AUC | +0.3077 | +0.3082 | 0.0160 | [+0.2772, +0.3400] |
| **Pleural Effusion** | ROC-AUC | **+0.0049** | +0.0050 | 0.0039 | **[-0.0025, +0.0128]** |

*Per-Pathology Finding:* Under PGD-10 attack, **Atelectasis** ($\Delta = +0.1847$, 95% CI: $[+0.1621, +0.2087]$), **Cardiomegaly** ($\Delta = +0.3100$, 95% CI: $[+0.2740, +0.3475]$), **Consolidation** ($\Delta = +0.4069$, 95% CI: $[+0.3528, +0.4605]$), and **Edema** ($\Delta = +0.3077$, 95% CI: $[+0.2772, +0.3400]$) all exhibited positive paired differences whose 95% confidence intervals strictly exclude zero, representing statistically detectable upward shifts in ranking discrimination relative to the near-zero B3 baseline. In contrast, for **Pleural Effusion**, the 95% confidence interval spans zero ($\Delta = +0.0049$, 95% CI: $[-0.0025, +0.0128]$), indicating no statistically detectable change. Crucially, a positive shift in ROC-AUC from near-zero to $\sim 0.20\text{--}0.45$ does not equate to the establishment of successful adversarial robustness: all per-class AUCs remained below 0.5000 (indicating persistent inverse ranking associations under attack), and fixed-threshold specificity remained collapsed at zero.

---

## 15. Integrated Findings Across Stages B0–B4

The trajectory of the FARMUR-CXR research programme is synthesized below:

### Consolidated Master Comparison Table
| Stage | Model / Arm | Objective | Eval Cohort | Clean Macro ROC-AUC | PGD-10 Macro ROC-AUC | Clean F1 ($\tau=0.5$) | Specificity ($\tau=0.5$) | Saturation / Calibration State |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0** | Historical Baseline | Macro Soft-F1 | $N=16$ (batch) | N/A* | N/A | 0.56* (rep.) | Unknown | Unresolved batch artifact |
| **B1** | B0 Audit (Bilinear) | Macro Soft-F1 | $N=202$ | 0.6019 | N/A | 0.4370 | 0.3397 | 3/5 classes 100% saturated |
| **B1-R**| B0 Audit (Nearest) | Macro Soft-F1 | $N=202$ | 0.5953 | N/A | 0.4521 | 0.3094 | Logit AUC inverts (0.32–0.36) |
| **B2-A**| 5-Seed Soft-F1 | Macro Soft-F1 | $N=28,872$ | $0.5619 \pm 0.046$| N/A | $0.4044 \pm 0.016$| $0.3412 \pm 0.014$| Severe logit drift; high loss |
| **B2-B**| 5-Seed BCE-logits | BCE with logits | $N=28,872$ | **$0.6983 \pm 0.001$**| N/A | $0.2321 \pm 0.025$| **$0.9610 \pm 0.008$**| Uncalibrated at 0.5; clean ranking |
| **B3** | Frozen B2-B Baseline | BCE with logits | $N=2,002$ | **$0.7054 \pm 0.002$**| **$0.0156 \pm 0.009$**| $0.3564 \pm 0.000$| $0.0000 \pm 0.000$| Catastrophic PGD vulnerability; clean spec=0 |
| **B4** | Fast-AT Head Pilot | 0.5 Clean+0.5 Adv | $N=2,002$ | 0.6541 | 0.2595 | 0.3564 | 0.0000 | Logits compress to $\sim 0$ (p $\ge 0.5$) |
| **Boot**| 10k Rep. Paired Diff| $B4 - B2\_B$ (S42) | $N=2,002$ | **-0.0520** | **+0.2428** | $\pm 0.0000$ | $\pm 0.0000$ | Clean loss & adv shift verified |

*\*Note: Historical B0 validation metrics reflect an unresolved discrepancy between screenshot documentation (Macro F1 $\approx 0.56$, loss $\approx 0.45$), saved notebook cell outputs (Macro F1 $\approx 0.3991$, loss $\approx 0.5547\text{--}0.5886$), and a single 16-image augmented mini-batch validation generator. Crucially, historical B0 evaluation scripts and records never compiled, calculated, or reported ROC-AUC; the reported $\approx 0.56$ value was exclusively a thresholded Macro F1 score, so ROC-AUC is properly designated as Unreported / N/A.*

---

## 16. Fairness and Demographic Analysis

Demographic disparities were audited across recorded sex categories and age brackets across Stages B1, B2, B3, B4, and Bootstrap.

### Subgroup Definitions and Cohort Sample Sizes ($N = 2,002$)
- **Sex Subgroups:**
  - **Male:** $N = 1,126$ (56.24%)
  - **Female:** $N = 876$ (43.76%)
- **Age Subgroups:**
  - **Age ≤40 years (18–40):** $18 \le \text{Age} \le 40$ ($N = 335$, 16.73%, programmatic bin label `"<40"`)
  - **Age 41–60 years:** $41 \le \text{Age} \le 60$ ($N = 571$, 28.52%, programmatic bin label `"41-60"`)
  - **Age 61–75 years:** $61 \le \text{Age} \le 75$ ($N = 748$, 37.36%, programmatic bin label `"61-75"`)
  - **Age >75 years:** $76 \le \text{Age} \le 90$ ($N = 348$, 17.38%, programmatic bin label `">75"`)

### Bootstrap Demographic Findings & Disparity Gaps (10,000 Replicates)
| Subgroup / Metric | Condition | Baseline B3 Seed 42 [95% CI] | Fast-AT B4 Seed 42 [95% CI] | Paired Difference ($B4 - B3$) [95% CI] |
| :--- | :--- | :---: | :---: | :---: |
| **Male Macro ROC-AUC** | Clean | 0.7230 [0.7024, 0.7431] | 0.6709 [0.6496, 0.6917] | -0.0521 [-0.0664, -0.0381] |
| **Female Macro ROC-AUC** | Clean | 0.6816 [0.6558, 0.7067] | 0.6303 [0.6034, 0.6565] | -0.0513 [-0.0673, -0.0357] |
| **Sex AUC Gap ($|\text{M}-\text{F}|$)**| Clean | **0.0413 [0.0062, 0.0758]** | **0.0406 [0.0055, 0.0766]** | **-0.0008 [-0.0243, +0.0260]** |
| **Age ≤40 Macro ROC-AUC**| Clean | 0.7015 [0.6601, 0.7397] | 0.6702 [0.6276, 0.7107] | -0.0313 [-0.0560, -0.0069] |
| **Age $41-60$ Macro ROC-AUC**| Clean | 0.7367 [0.7077, 0.7638] | 0.6816 [0.6508, 0.7106] | -0.0551 [-0.0747, -0.0355] |
| **Age $61-75$ Macro ROC-AUC**| Clean | 0.6902 [0.6653, 0.7143] | 0.6374 [0.6108, 0.6627] | -0.0528 [-0.0700, -0.0360] |
| **Age $>75$ Macro ROC-AUC**| Clean | 0.6797 [0.6433, 0.7161] | 0.6039 [0.5645, 0.6432] | -0.0758 [-0.1064, -0.0461] |
| **Age AUC Gap ($\max-\min$)**| Clean | **0.0570 [0.0296, 0.1062]** | **0.0777 [0.0418, 0.1318]** | **+0.0207 [-0.0228, +0.0629]** |
| **Sex AUC Gap ($|\text{M}-\text{F}|$)**| PGD-10 | **0.0040 [0.0002, 0.0100]** | **0.0168 [0.0008, 0.0468]** | **+0.0127 [-0.0052, +0.0437]** |
| **Age AUC Gap ($\max-\min$)**| PGD-10 | **0.0144 [0.0097, 0.0229]** | **0.0859 [0.0373, 0.1441]** | **+0.0715 [+0.0203, +0.1300]** |

### Floor Collapse vs. Genuine Fairness
1. **Disparities Under Clean Evaluation:** In the clean baseline, males exhibit higher macro ROC-AUC than females ($0.7230$ vs. $0.6816$, gap = $0.0413$). Age cohorts exhibit variation between $0.6797$ ($>75$) and $0.7367$ ($41\text{--}60$), yielding an age gap of $0.0570$. The paired differences for clean gaps span zero, indicating that Fast-AT neither significantly widened nor narrowed clean demographic disparities relative to baseline.
2. **Floor Collapse Artifact Under PGD Attack:** In baseline B3 under PGD-10 attack, the apparent sex gap shrank to $0.0040$. **This must not be interpreted as improved fairness.** Because discrimination collapsed across all groups ($\text{AUC} \approx 0.01$ to $0.02$), the gap between groups was mechanically compressed. When B4 partially lifted discrimination to $\approx 0.25$, the age gap re-expanded to $0.0859$ ($\Delta = +0.0715$, 95% CI: $[+0.0203, +0.1300]$). Gap compression under catastrophic failure is an artifact of mathematical bounds, not algorithmic equity.
3. **Descriptive Nature of Disparities:** Subgroup performance differences reported here are descriptive empirical findings conditional on CheXpert Small. They do not, by themselves, establish systemic algorithmic bias or causal demographic discrimination.

---

## 17. Limitations and Threats to Validity

1. **Execution Environments and Compute Constraints:** The historical baseline model (Stage B0) was originally trained within a GPU-accelerated cloud environment (Kaggle notebook `notebooke443e74d1d (1).ipynb`). All subsequent empirical audits, feature extraction pipelines, controlled re-training experiments (Stage B2), adversarial robustness evaluations (Stage B3), Fast-AT defense training and evaluation (Stage B4), independent verification audits, and the 10,000-repetition patient-clustered bootstrap analysis were executed strictly on local Apple Silicon M1 hardware (macOS, 8 CPU cores, 8 GB unified memory, deterministic CPU execution). While this local CPU environment provided deterministic execution settings and documented reproducibility checks without external server dependencies, its memory and compute limits precluded full-network adversarial training (e.g., end-to-end multi-step TRADES across all 162,155 images), high-resolution processing ($>224 \times 224$), large batch sizes, and multi-seed B4 iterations.
2. **Internal Validation Cohort Limitations:** The core 2,002-image cohort is an internal validation partition derived from CheXpert Small, not an external, independently acquired clinical test cohort. Results cannot establish external generalizability to other health systems or radiographic equipment.
3. **Single-Seed Defense Pilot (B4):** Stage B4 was executed for Seed 42 only. While verified with 10,000 bootstrap resamples, it cannot quantify multi-seed training variance for Fast-AT.
4. **Threat Model Bounds:** Evaluation was restricted to bounded pixel-space perturbations ($L_\infty \le 4/255$, 10-step PGD). The models were not evaluated against $L_2$ attacks, spatial transformations, patch attacks, or common corruption benchmarks.
5. **Storage and Tensor Provenance:** As documented in Stage B3, raw perturbed image tensors (~12 GB total) were not persisted to disk due to local storage limits. Perturbation bounds were validated via programmatic assertions and reproducible in-memory RNG seeds rather than static tensor file checksums.
6. **Absence of Racial Metadata:** CheXpert lacks racial and ethnic annotations, preventing intersectional or race-specific fairness analysis.

---

## 18. Ethical Considerations and Clinical-Use Disclaimer

### Research Ethics
- This research utilized publicly available, fully de-identified chest radiographs from the CheXpert database (Stanford AIMI) accessed under its applicable dataset research and data use terms. No patient re-identification was attempted.

### Strict Clinical-Use Disclaimer
> [!CAUTION]
> **NOT FOR CLINICAL DIAGNOSIS OR MEDICAL DECISION-SUPPORT**  
> The models, checkpoints, weights, and scripts described in this report are experimental academic research prototypes developed exclusively for a B.Tech minor project. They exhibit complete positive prediction saturation at standard thresholds, total vulnerability to adversarial perturbations, and uncalibrated risk scores.  
> **These models must never be deployed, tested, or relied upon for clinical diagnosis, patient triage, treatment planning, or any medical purpose.**

---

## 19. Conclusions

The FARMUR-CXR project yields six rigorous scientific conclusions:

1. **Optimization Pathology of Batch-Wise Macro Soft-F1:** Continuous surrogate macro Soft-F1 optimization over small mini-batches ($B=16$) exhibits a verified mathematical zero-gradient property: for any mini-batch lacking positive instances of a given pathology, the gradient with respect to predicted probabilities is identically zero, exerting no penalty on false-positive drift. In evaluation, the historical B0 baseline exhibited complete high-probability saturation ($\hat{y} = 1.0$) and inverted logit ranking on three classes. While the historical step-by-step training trajectory of B0 was not recorded and cannot be claimed as proven, the mathematical zero-gradient property on negative batches provides a well-supported explanatory mechanism for the observed saturation.
2. **Superiority of Proper Scoring Objectives:** Replacing Soft-F1 with numerically stable Binary Cross-Entropy with logits eliminated the observed high-probability saturation in the tested B2-B configuration, increasing continuous Macro logit ROC-AUC from $0.5619$ to $0.6983$ ($p = 0.0027$) across five matched seeds.
3. **Distinction Between Ranking and Thresholding:** ROC-AUC and Average Precision evaluate continuous ranking discrimination across all thresholds, whereas fixed-threshold metrics (F1 at $\tau=0.50$) depend heavily on the chosen cut-off and disease prevalence. Evaluating uncalibrated models at an arbitrary threshold $\tau=0.50$ produces low F1 despite strong ranking discrimination.
4. **Severe Adversarial Fragility:** Standard DenseNet-121 classifiers are acutely vulnerable to bounded pixel-space perturbations ($L_\infty \le 4/255$). 10-step PGD inverts diagnostic discrimination, reducing Macro ROC-AUC to $0.0156$ (near-complete inverse ranking association on the evaluated cohort) and producing a 100% positive prediction rate and zero specificity (equivalent to a 100% false-positive rate) at threshold 0.50.
5. **Insufficiency of Tested Head-Only Defense:** The tested single-seed Fast-AT configuration, restricted to a frozen DenseNet-121 backbone and a trainable linear head, did not establish a successful adversarial defense. While mitigating total inversion (PGD AUC rose from $0.0166$ to $0.2595$), it degraded clean discrimination, collapsed predicted probabilities into an uncalibrated band $\ge 0.50$, and remained below 0.5000 under attack. This finding does not establish the failure of all possible head-only defense strategies.
6. **Epistemic Clarity on Fairness Gaps:** The apparent narrowing of demographic performance disparities under adversarial attack is an artifact of performance floor collapse. True algorithmic fairness cannot be inferred from compressed subgroup disparities when overall system utility is destroyed.

---

## 20. Future Work

To extend this work toward practical and robust clinical translation, future research should pursue:
1. **End-to-End Adversarial Training with TRADES:** Implement full-network adversarial training (updating both backbone and classification head) using the TRADES formulation on GPU clusters with adequate VRAM.
2. **Post-Hoc Threshold Calibration:** Implement patient-clustered temperature scaling and pathology-specific Platt scaling on an independent validation set to calibrate probabilities and optimize operating thresholds prior to adversarial evaluation.
3. **Randomized Smoothing & Certified Defenses:** Explore certified adversarial defense mechanisms, such as randomized smoothing, which guarantee provable $L_2$ radius robustness for chest radiograph classification.
4. **Multi-Domain External Generalization:** Evaluate models across diverse clinical cohorts (e.g., NIH ChestX-ray14, MIMIC-CXR) to test whether adversarial defenses improve or degrade out-of-distribution domain generalization.

---

## 21. References and Reproducibility Records

### 21.1 Bibliographic References (External Academic Works)
- **CheXpert Dataset:**  
  Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., Marklund, H., Hako, B., Ball, R., Blankenberg, F., Rice, C., Farnese, B., Patel, M., Lungren, M. P., & Ng, A. Y. (2019). CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. In *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(01), 590–597. https://doi.org/10.1609/aaai.v33i01.3301590
- **DenseNet Architecture:**  
  Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4700–4708. https://doi.org/10.1109/CVPR.2017.243
- **Fast Adversarial Training (Fast-AT):**  
  Wong, E., Rice, L., & Kolter, J. Z. (2020). Fast is better than free: Revisiting adversarial training. In *International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=BJx0404FPH
- **Projected Gradient Descent (PGD) / Adversarial Training:**  
  Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards Deep Learning Models Resistant to Adversarial Attacks. In *International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=rJzIBfZAb
- **Fast Gradient Sign Method (FGSM):**  
  Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. In *International Conference on Learning Representations (ICLR)*. http://arxiv.org/abs/1412.6572
- **TRADES Objective:**  
  Zhang, H., Yu, Y., Jiao, J., Xing, E., El Ghaoui, L., & Jordan, M. (2019). Theoretically Principled Trade-off between Robustness and Accuracy. In *Proceedings of the 36th International Conference on Machine Learning (ICML)*, PMLR 97, 7472–7482. http://proceedings.mlr.press/v97/zhang19p.html

### 21.2 Internal Project Artifacts and Traceability Records
All primary experimental results reported in this document are verifiable against specific archived project files under a structured verification hierarchy distinguishing documented SHA-256 digests, independent metric recalculation audits, programmatic runtime assertions, and non-persisted ephemeral tensors:

#### Documented SHA-256 Cryptographic Fingerprints
The following persistent model checkpoints, backbone weights, and cohort partition manifests have explicit SHA-256 hashes recorded in project manifests and verification logs:
- **Baseline DenseNet-121 Backbone Model** (`models/baseline/FARMUR_CXR_B0.keras`):  
  `57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b`
- **Core Evaluation Cohort Table** (`data/splits/b3_core_cohort_2002.csv`):  
  `2c1608b9e3b3999b255443a84120fd50f75ec41c2cabdf03c1513f14f05032a6`
- **Stage B4 Training Cohort Table** (`data/splits/b4_train_cohort_3200.csv`):  
  `81af58af3b86208caa24bc9ae9489b5a7d42d4e216fdb779c5c8dc1384b84eda`
- **Stage B2-B Model Checkpoints (`checkpoints/b2/`):**
  - Seed 42 (`b2_b_seed42_step23880.weights.h5`): `d4ff77a06bc20604c198687508171faac4e4d65d14559ae8da8eab8da1c84628`
  - Seed 43 (`b2_b_seed43_step23880.weights.h5`): `261e0002bbd218ee78309a74106390c6e00807cf8ae5e7ce8913d8c8e08e03b9`
  - Seed 44 (`b2_b_seed44_step23880.weights.h5`): `32697fbd6228aac96738a850c5162bd5f957a46e3e2fa42df07cc01af2fc07d3`
  - Seed 45 (`b2_b_seed45_step23880.weights.h5`): `f7bdafdb99ac6ffe6d1bb07845038450b184c0ac6db1bf7e94c27cea621fec44`
  - Seed 46 (`b2_b_seed46_step23880.weights.h5`): `35d2c73aec05791bde55371971a4ae934e3ec5458b500bd03d3a912d731579fa`
- **Stage B4 Model Checkpoint (`checkpoints/b4/`):**
  - Seed 42 Final (`b4_seed42_final.weights.h5`): `83525dea9b25a9ac5e28c18a98d944f6fb410fe9ae0bb3f93e0f6a10966c36a3`

#### Verification Protocols for Evaluation Data and Predictions
- **Independent Metric Recalculation Audits:** Individual prediction CSV files (e.g., `results/b3/b3_b_seed42_predictions.csv`, `results/b4/b4_seed42_predictions.csv`) and metric summary JSON files were not individually assigned static SHA-256 entries in a central register. Instead, they were independently audited and verified in Stage B3 and Stage B4 via dedicated audit scripts (`src/audit_b3_independent.py`, `src/audit_b4_independent.py`). These audits directly parsed the raw continuous predictions, verified array dimensions, recomputed all confusion matrices, ROC-AUCs, Average Precisions, probability summary statistics (min, max, mean, std), and demographic subgroup gaps against ground truth, verifying exact numerical concordance with reported values.
- **Programmatic Code-Level Assertions:** Crucial runtime invariants were enforced via programmatic assertions:
  - Input normalization range $x \in [0, 1]$ and shape $(B, 224, 224, 3)$.
  - Frozen DenseNet-121 backbone (`trainable=False`, called with `training=False`).
  - Exactly 5,125 trainable parameters in the linear classification head.
  - Finite gradients ($\text{all}(\text{isfinite}(g))$) and strict projection within the $L_\infty$ $\epsilon$-ball ($\|x_{\text{adv}} - x\|_\infty \le 4/255$).
- **Non-Persisted Ephemeral Artifacts:** Raw perturbed evaluation image tensors (~12 GB across all attacks and seeds) were not serialized to disk due to Apple Silicon M1 local disk storage limitations. Perturbation generation was designed to be reproducible using fixed seeds (`np.random.RandomState(seed=42)`) and deterministic perturbation algorithms, while raw perturbation tensors were not retained for independent hash verification.

#### Primary Execution Scripts (`src/`)
- Stage B1 Evaluation: [`src/evaluate_b1.py`](file:///Users/aady/Documents/Minor%20antigrav/src/evaluate_b1.py)
- Stage B1-R Preprocessing & Logit Audit: [`src/evaluate_b1_r.py`](file:///Users/aady/Documents/Minor%20antigrav/src/evaluate_b1_r.py)
- Stage B2 Training & Feature Caching: [`src/train_b2.py`](file:///Users/aady/Documents/Minor%20antigrav/src/train_b2.py), [`src/extract_features_b2.py`](file:///Users/aady/Documents/Minor%20antigrav/src/extract_features_b2.py)
- Stage B3 Evaluation Pipeline: [`src/evaluate_b3.py`](file:///Users/aady/Documents/Minor%20antigrav/src/evaluate_b3.py)
- Stage B4 Fast-AT Pilot Training & Eval: [`src/train_b4.py`](file:///Users/aady/Documents/Minor%20antigrav/src/train_b4.py), [`src/evaluate_b4.py`](file:///Users/aady/Documents/Minor%20antigrav/src/evaluate_b4.py)
- Stage B4 Independent Audit: [`src/audit_b4_independent.py`](file:///Users/aady/Documents/Minor%20antigrav/src/audit_b4_independent.py)
- Patient-Clustered Bootstrap Engine: [`src/bootstrap_patient_clustered.py`](file:///Users/aady/Documents/Minor%20antigrav/src/bootstrap_patient_clustered.py)

#### Detailed Phase Reports & Data Artifacts (`results/`)
- Stage B1/B1.1 Reports: [`results/b1_summary_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_summary_metrics.json), [`results/b1_1_saturation_audit.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_1_saturation_audit.json)
- Stage B1.2 Mechanism Audit: [`results/b1_2_training_mechanism_audit.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_2_training_mechanism_audit.md)
- Stage B1-R Interpolation Report: [`results/b1_r_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_r_report.md)
- Stage B2 Five-Seed Report: [`results/b2/b2_loss_comparison_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b2/b2_loss_comparison_report.md)
- Stage B3 Robustness Report: [`results/b3/b3_robustness_baseline_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b3/b3_robustness_baseline_report.md)
- Stage B3 Independent Audit: [`results/b3/audit/b3_independent_audit_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b3/audit/b3_independent_audit_report.md)
- Stage B4 Pilot Report: [`results/b4/b4_seed42_pilot_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_pilot_report.md)
- Stage B4 Independent Audit: [`results/b4/b4_independent_audit_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_independent_audit_report.md)
- Patient-Clustered Bootstrap Report: [`results/statistical_analysis/bootstrap_patient_clustered_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/statistical_analysis/bootstrap_patient_clustered_report.md)
- Bootstrap Summary CSV: [`results/statistical_analysis/bootstrap_summary.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/statistical_analysis/bootstrap_summary.csv)
- Bootstrap Paired CSV: [`results/statistical_analysis/bootstrap_paired_comparisons.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/statistical_analysis/bootstrap_paired_comparisons.csv)
- Bootstrap Subgroups CSV: [`results/statistical_analysis/bootstrap_subgroup_results.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/statistical_analysis/bootstrap_subgroup_results.csv)
- Experiment Log: [`results/experiment_log.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/experiment_log.csv)
