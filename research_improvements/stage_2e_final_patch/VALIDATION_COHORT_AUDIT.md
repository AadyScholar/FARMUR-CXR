# FARMUR-CXR: Official CheXpert Expert Validation Cohort Audit

## Executive Summary

This document provides the definitive computational audit of the official CheXpert validation cohort (`valid.csv`, frontal radiograph subset) evaluated in Stage 2E of the FARMUR-CXR research project.

The audit establishes:
1. **Institutional Provenance**: The cohort originates from Stanford University Medical Center (the same healthcare system where CheXpert training data were gathered). It represents an independent, same-institution expert-annotated validation benchmark, **not an external cross-hospital evaluation**.
2. **Exact Study & Radiograph Accounting**: The cohort comprises **exactly 202 frontal radiographs** across **200 unique patients** and **exactly 200 unique clinical imaging studies**.
3. **Repeat-View Provenance**: The two patients with two frontal radiographs (`patient64547` and `patient64581`) each have two distinct frontal projections within the **same clinical study** (`study1`), not separate clinical encounters.
4. **Zero Cohort Contamination**: There is strictly **zero patient overlap** between the 200 expert-validation patients and the 54,854 training patients or 9,680 internal validation/development patients.
5. **Annotation Standard**: Reference labels were established by a consensus panel of three board-certified radiologists who independently reviewed full-resolution DICOM examinations. All five target pathologies have strictly binary labels ($\{0.0, 1.0\}$) with zero missingness and zero uncertainty.

---

## 1. Study and Patient Accounting

### 1.1 Complete Dataset Composition

The official CheXpert validation file located at `/Users/aady/Downloads/archive/valid.csv` contains a total of 234 radiographic examinations:
- **Frontal Radiographs**: 202 images (86.32%)
- **Lateral Radiographs**: 32 images (13.68%)

Because the FARMUR-CXR models (DenseNet-121 backbone) were pre-trained and fine-tuned exclusively on frontal chest radiographs, evaluation is strictly restricted to the 202 frontal projections (`Frontal/Lateral == 'Frontal'`).

```
Total rows in valid.csv:       234
Frontal examinations:          202 (Evaluated)
Lateral examinations:           32 (Excluded)
Unique Frontal Patients:       200
Unique Frontal Studies:        200
```

### 1.2 Multi-View Patient Audit

Of the 200 unique patients in the frontal validation cohort, exactly 198 patients have a single frontal radiograph, and exactly 2 patients have two frontal radiographs.

A detailed inspection of the underlying file paths confirms the precise anatomy of these repeat views:

| Patient ID | Study Identifier | Radiograph View Path | Projection | Demographic Profile |
| :--- | :--- | :--- | :--- | :--- |
| `patient64547` | `study1` | `CheXpert-v1.0-small/valid/patient64547/study1/view1_frontal.jpg` | PA | Male, 59 years |
| `patient64547` | `study1` | `CheXpert-v1.0-small/valid/patient64547/study1/view2_frontal.jpg` | PA | Male, 59 years |
| `patient64581` | `study1` | `CheXpert-v1.0-small/valid/patient64581/study1/view1_frontal.jpg` | PA | Male, 80 years |
| `patient64581` | `study1` | `CheXpert-v1.0-small/valid/patient64581/study1/view2_frontal.jpg` | PA | Male, 80 years |

#### Critical Finding
Prior preliminary working notes colloquially stated that repeat images came from "separate studies." This audit confirms that **both repeat images belong to the exact same imaging study (`study1`)**. In both cases, two consecutive PA frontal projections were acquired during a single clinical session. Consequently, the cohort contains:
$$\text{Frontal Images} = 202, \quad \text{Patients} = 200, \quad \text{Studies} = 200$$

### 1.3 Cohort Isolation & Zero Patient Leakage

The patient partition integrity was audited against the full training set manifest (`/Users/aady/Downloads/archive/train.csv`, comprising 191,027 frontal images across 54,854 unique patients):
- Unique patients in expert validation cohort: **200**
- Unique patients in training cohort: **54,854**
- Overlapping patient identifiers: **0 (Empty Set)**

This confirms complete patient-level isolation between the training cohort and the radiologist ground-truth benchmark.

---

## 2. Demographic and Clinical Profiles

The 202 frontal radiographs exhibit the following demographic characteristics:

### 2.1 Sex Distribution
- **Male Patients**: 118 radiographs (58.42%) across 116 unique patients
- **Female Patients**: 84 radiographs (41.58%) across 84 unique patients

### 2.2 Age Distribution
- Mean Age: $60.28 \pm 18.39$ years (Range: 18 to 94 years)
- `< 40 years`: 35 radiographs (17.33%)
- `41–60 years`: 61 radiographs (30.20%)
- `61–75 years`: 63 radiographs (31.19%)
- `> 75 years`: 43 radiographs (21.29%)

### 2.3 Radiographic Projections
- **Posteroanterior (PA)**: 104 radiographs (51.49%)
- **Anteroposterior (AP)**: 98 radiographs (48.51%)

---

## 3. Reference Label Annotation and Pathology Prevalence

### 3.1 Consensus Annotation Methodology
Unlike the training cohort, whose labels were derived automatically by the CheXpert rule-based NLP extractor from free-text radiology reports, the validation reference standard was created by clinical consensus:
1. Three board-certified practicing radiologists independently reviewed the examinations.
2. The consensus majority opinion served as the ground truth.
3. All five target pathologies have clean, strictly binary ground-truth labels ($\{0.0, 1.0\}$) with zero uncertain ($-1$) or missing (`NaN`) assignments.

### 3.2 Target Pathology Prevalence Comparison

A critical finding of this audit is that the official validation cohort is not a random cross-section of routine outpatient clinic radiography, but a curated clinical sample with substantially higher positive prevalence across all target conditions than the internal test set:

| Pathology | Expert Validation (N=202) Count (%) | Internal Test Cohort (N=2,002) (%) | Internal Train Cohort (N=162,155) (%) | Prevalence Ratio (Expert / Test) |
| :--- | :--- | :--- | :--- | :--- |
| **Atelectasis** | 75 (37.13%) | 602 (30.07%) | 50,550 (31.17%) | $1.23 \times$ |
| **Cardiomegaly** | 66 (32.67%) | 268 (13.39%) | 25,625 (15.80%) | $2.44 \times$ |
| **Consolidation** | 32 (15.84%) | 121 (6.04%) | 10,927 (6.74%) | $2.62 \times$ |
| **Edema** | 42 (20.79%) | 538 (26.87%) | 42,403 (26.15%) | $0.77 \times$ |
| **Pleural Effusion** | 64 (31.68%) | 752 (37.56%) | 65,046 (40.11%) | $0.84 \times$ |
| **Mean Prevalence** | **27.62%** | **22.79%** | **24.00%** | **$1.21 \times$** |

### 3.3 Methodological Implications of Prevalence Differences
The positive prevalence on the expert cohort is substantially elevated for Consolidation ($15.84\%$ vs $6.04\%$) and Cardiomegaly ($32.67\%$ vs $13.39\%$). Consequently, cross-cohort performance increases (such as higher PR-AUC) are partly driven by disease prevalence shifts rather than pure algorithmic improvement or label noise removal alone.

---

## 4. Multi-Split Overview Across Project Stages

To ensure complete clarity across all project stages, the table below documents the authoritative image and patient counts across every cohort utilized in FARMUR-CXR:

| Cohort Name | Source / File | Images | Unique Patients | Unique Studies | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B2 Training Cohort** | `data/splits/b2_train_val_split.csv` | 162,155 | 54,854 | ~150,000 | Primary baseline multi-seed training |
| **B2 Internal Val Split** | `data/splits/b2_train_val_split.csv` | 28,872 | 9,680 | ~27,000 | Total held-out validation pool |
| **Internal Development Cohort** | `splits/dev_split` (Val minus Test) | 26,870 | 9,020 | ~25,000 | Threshold tuning & hyperparameter selection |
| **Internal Test Cohort (B3 Core)** | `data/splits/b3_core_cohort_2002.csv`| 2,002 | 660 | 660 | Primary benchmark (clean & adversarial) |
| **Adversarial Fast Subset** | `data/splits/b3_core_subset_500.csv` | 500 | 166 | 166 | Fast FGSM/PGD multi-seed evaluation |
| **B4 Fast-AT Training Cohort** | `data/splits/b4_train_cohort_3200.csv`| 3,200 | 1,007 | 1,007 | Corrected Fast-AT training cohort |
| **Official CheXpert Expert Val** | `/Users/aady/Downloads/archive/valid.csv` | 202 | 200 | 200 | Same-institution radiologist ground truth |

---

## 5. Audit Conclusions and Directives

1. **Cohort Independence**: The 202 frontal images provide a genuine patient-disjoint test bed with 0 training contamination.
2. **Same-Institution Scope**: Writers must explicitly describe this cohort as an *independent, same-institution radiologist consensus validation set (Stanford Hospital)*. It does not evaluate geographical or cross-vendor domain generalization.
3. **Study Accounting Accuracy**: Future academic manuscripts must report $N = 202$ frontal radiographs across $200$ unique patients and $200$ unique studies.
