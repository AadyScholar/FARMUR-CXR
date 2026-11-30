# FARMUR-CXR — Stage 2E: Expert-Label Validation Protocol

**Protocol Identifier:** `EXPERT_LABEL_VALIDATION_PROTOCOL.md`
**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Role:** Computational Research Engineer & Auditor (Antigravity)
**Academic Target Author:** Lead Scientific Author (ChatGPT)
**Status:** Executed & Computationally Verified

---

## 1. Objective & Clinical Motivation

In machine learning for medical imaging, models trained on labels derived from natural language processing (NLP) applied to radiology reports inherit label noise from report ambiguity, linguistic variability, and unmentioned incidental findings. The official Stanford CheXpert challenge established an independent validation cohort annotated directly from the radiographic images by a consensus panel of board-certified radiologists.

The objective of this protocol is to:
1. Independently audit and verify the official CheXpert expert-annotated validation set.
2. Evaluate all ten corrected models (5 Baseline + 5 Fast-AT) on this external expert cohort using identical preprocessing and true model logits.
3. Determine whether the models' true diagnostic discrimination differs when evaluated against radiologist consensus annotations compared to report-derived NLP labels.
4. Assess whether the research conclusions established on the internal test cohort hold under expert clinical evaluation.

---

## 2. Cohort Definition, Provenance, and Eligibility

### 2.1 Primary Source and Patient Clustering
- **Data Source:** Stanford CheXpert v1.0-small official validation set (`/Users/aady/Downloads/archive/valid.csv`).
- **Total Radiographs in Dataset:** 234 radiographic studies across 200 distinct patients (`patient64541` through `patient64740`).
- **View Eligibility Filter:**
  - Frontal views (Anteroposterior [AP] and Posteroanterior [PA]): **202 radiographs** (eligible).
  - Lateral views: **32 radiographs** (excluded; the models are specifically trained on frontal chest radiographs).
- **Patient Count in Frontal Cohort:** Exactly **200 unique patients** (two patients contribute two frontal views from separate studies).
- **Patient Overlap Verification:**
  - Training dataset (`train.csv`, 64,540 patients): **0 overlapping patients** (`CHECK-01: PASS`).
  - Fast-AT training cohort (`b4_train_cohort_3200.csv`, 1,007 patients): **0 overlapping patients**.
  - Internal core test cohort (`b3_core_cohort_2002.csv`, 660 patients): **0 overlapping patients**.
  - Internal adversarial subset (`b3_core_subset_500.csv`, 166 patients): **0 overlapping patients**.
  - *Conclusion:* The expert validation cohort represents a strictly independent, patient-disjoint clinical test set.

### 2.2 Reference Ground-Truth Label Provenance
- **Annotation Method:** Consensus annotation by a panel of three board-certified radiologists at Stanford University (Irvin et al., 2019). The radiologists reviewed the full-resolution DICOM images directly, without access to reports or clinical history.
- **Absence of Uncertainty Values:** Unlike report-extracted training labels where uncertain mentions are coded as $-1.0$, the expert validation labels are **strictly binary $\{0.0, 1.0\}$ across all 14 CheXpert observations**. There are zero negative/uncertain values ($-1$) and zero missing/NaN values.
- **Target Condition Distributions ($N = 202$ Frontal Radiographs):**
  1. **Atelectasis:** 75 positives ($37.1\%$), 127 negatives ($62.9\%$)
  2. **Cardiomegaly:** 66 positives ($32.7\%$), 136 negatives ($67.3\%$)
  3. **Consolidation:** 32 positives ($15.8\%$), 170 negatives ($84.2\%$)
  4. **Edema:** 42 positives ($20.8\%$), 160 negatives ($79.2\%$)
  5. **Pleural Effusion:** 64 positives ($31.7\%$), 138 negatives ($68.3\%$)
- *Note on Positive Balance:* Positive prevalence is substantially higher in the expert cohort ($15.8\% - 37.1\%$) than in the internal test cohort ($5.8\% - 28.5\%$), reflecting the curated clinical enrichment of the CheXpert validation set.

---

## 3. Evaluation Pipeline & Model Specifications

### 3.1 Preprocessing and Input Pipeline
- Radiographs are loaded from disk (`/Users/aady/Downloads/archive/valid/patientXXXXX/...`).
- Converted to 3-channel RGB: `img.convert("RGB")`.
- Resized to standard resolution: $224 \times 224$ pixels via `Image.Resampling.NEAREST`.
- Scaled to floating-point range $[0.0, 1.0]$ via division by $255.0$.

### 3.2 Feature Extraction and Forward Pass
- **Convolutional Trunk:** Frozen DenseNet-121 backbone (`GAP(DenseNet-121)`) extracts representation $\phi(x) \in \mathbb{R}^{1024}$.
- **Linear Head:** Unconstrained linear transformation:
  $$z = \phi(x) W + b, \quad W \in \mathbb{R}^{1024 \times 5}, \quad b \in \mathbb{R}^5$$
- **Probability Transformation:** Element-wise sigmoid activation:
  $$p_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}}, \quad k \in \{1, \dots, 5\}$$
- Evaluated across all 10 checkpoints:
  - Model A (Baseline): Seeds 42, 43, 44, 45, 46 (`checkpoints/b2/b2_b_seed{s}_step23880.weights.h5`).
  - Model B (Corrected Fast-AT): Seeds 42, 43, 44, 45, 46 (`checkpoints/b4_corrected/b4_corrected_seed{s}_final.weights.h5`).

### 3.3 Decision Thresholds
- To prevent data snooping and circular fitting, **thresholds are NOT optimized on the expert validation cohort**.
- Evaluated under the pre-specified development-optimized thresholds (`THRESHOLDS_DEV_OPT`) selected on the independent $N=26,870$ development cohort:
  - Model A (Seed 42): $\tau_A = [0.24, 0.12, 0.075, 0.21, 0.345]$
  - Model B (Seed 42): $\tau_B = [0.23, 0.22, 0.09, 0.295, 0.27]$
  - Seeds 43–46: Evaluated using their respective development-selected thresholds.
- Universal threshold $\tau = 0.50$ evaluated as a baseline comparator.

---

## 4. Statistical Testing Protocol

1. **Paired Cross-Seed Testing:** Two-sided paired $t$-test and exact Wilcoxon signed-rank test across the 5 paired physical seeds ($\text{df} = 4$).
2. **Patient-Clustered Bootstrap Confidence Intervals:**
   - Radiographs from the same patient share underlying anatomical and pathology correlations.
   - 1,000 bootstrap resamples clustered by `patient_id` ($N = 200$ clusters) are executed on Seed 42.
   - Percentile method ($2.5\text{th}$ and $97.5\text{th}$ percentiles) derives non-parametric 95% confidence intervals for Model A, Model B, and their paired difference ($\text{B} - \text{A}$).
