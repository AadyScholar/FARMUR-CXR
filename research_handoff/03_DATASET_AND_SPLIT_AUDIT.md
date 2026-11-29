# FARMUR-CXR: Dataset Integrity, Patient Partitioning & Label Policy Audit
**Document Identifier:** `research_handoff/03_DATASET_AND_SPLIT_AUDIT.md`  
**Target Audience:** Lead Author (ChatGPT) & Computational Auditors  
**Prepared By:** Antigravity (Lead Research Engineer & Computational Auditor)  

---

## 1. Primary Dataset: Stanford CheXpert

All experimental stages (B0 through B8) are built upon the **CheXpert** dataset (Irvin et al., Stanford Machine Learning Group, 2019):
- **Clinical Modality:** Frontal (AP, PA) and Lateral Chest Radiographs collected from inpatient and outpatient centers at Stanford Hospital between October 2002 and July 2017.
- **Total Workspace Partition:** 191,027 radiographic studies across 64,534 unique patient identifiers (`patient_id`).
- **Ground-Truth Extraction:** Automated natural language processing (NLP) rule-based labeling pipeline applied to unstructured free-text radiology reports, mapping 14 observations to binary positive (1), binary negative (0), uncertain (-1), or unmentioned (blank/NaN).

---

## 2. Patient-Disjoint Partition Audit

In medical imaging AI, **patient-level data leakage** (where different radiographs from the same patient appear in both training and test sets) produces severely inflated, non-generalizable performance estimates. We conducted a strict cryptographic and patient-identifier audit across all partitions:

```
Total Partition: 191,027 Radiographs (64,534 Unique Patients)
│
├── Training Partition (B2–B8 Training)
│   ├── Total Radiographs: 162,155 (84.89%)
│   └── Unique Patients: 54,854
│
└── Total Validation Partition
    ├── Total Radiographs: 28,872 (15.11%)
    ├── Unique Patients: 9,680
    │
    ├── Development Partition (B5 Threshold & Calibration Fitting)
    │   ├── Total Radiographs: 26,870 (93.07% of Val)
    │   └── Unique Patients: 9,020
    │
    └── Core Evaluation Cohort (B3, B4, B6, B7, B8 Test Benchmark)
        ├── Total Radiographs: 2,002 (6.93% of Val)
        └── Unique Patients: 660
```

### 2.1 Verification of Zero Patient Overlap
1. **Train vs. Validation:**
   $$\text{Patients}(\text{Train}) \cap \text{Patients}(\text{Val}) = 54,854 \cap 9,680 = \emptyset \quad (\text{Overlap} = 0)$$
2. **Train vs. Core Evaluation Cohort:**
   $$\text{Patients}(\text{Train}) \cap \text{Patients}(\text{Core Eval}) = 54,854 \cap 660 = \emptyset \quad (\text{Overlap} = 0)$$
3. **Development Partition vs. Core Evaluation Cohort:**
   $$\text{Patients}(\text{Dev}) \cap \text{Patients}(\text{Core Eval}) = 9,020 \cap 660 = \emptyset \quad (\text{Overlap} = 0)$$

> [!IMPORTANT]
> **Audit Conclusion on Patient Leakage:**
> There is **zero patient leakage** anywhere in the evaluation pipeline. The Core Evaluation Cohort ($N = 2,002$) and the Calibration Development Partition ($N = 26,870$) share zero patients with each other and zero patients with the 162,155-image training set.

---

## 3. Core Evaluation Cohort Demographics ($N = 2,002$)

The standardized test cohort consists of $N = 2,002$ frontal radiographs across 660 patients. Below is the audited demographic composition:

### 3.1 Biological Sex Distribution
| Sex | Radiograph Count ($N$) | Percentage (%) | Patient Count | Macro Prevalence |
|:---|:---:|:---:|:---:|:---:|
| **Male** | 1,126 | 56.24% | 354 | 24.58% |
| **Female** | 876 | 43.76% | 306 | 20.78% |
| **Total** | **2,002** | **100.00%** | **660** | **22.79%** |

### 3.2 Age Stratification
Audited age bin definitions and exact sample counts:
- `<40` ($\text{Age} \le 40$ years)
- `41-60` ($40 < \text{Age} \le 60$ years)
- `61-75` ($60 < \text{Age} \le 75$ years)
- `>75` ($\text{Age} > 75$ years)

| Age Stratum | Radiograph Count ($N$) | Percentage (%) | Patient Count | Macro Prevalence |
|:---|:---:|:---:|:---:|:---:|
| **<= 40 Years** | 335 | 16.73% | 108 | 16.84% |
| **41 - 60 Years** | 571 | 28.52% | 200 | 20.84% |
| **61 - 75 Years** | 748 | 37.36% | 201 | 24.65% |
| **> 75 Years** | 348 | 17.38% | 151 | 27.87% |
| **Total** | **2,002** | **100.00%** | **660** | **22.79%** |

> [!NOTE]
> **Correction of Documentation Error:**
> Earlier draft tables reported counts of 328, 741, 626, and 307. These numbers were transcription errors resulting from an inconsistent pandas binning script. The verified counts are **335, 571, 748, and 348** (sum = 2,002).

### 3.3 Intersectional Subgroups (Sex $\times$ Age, 8 Strata)
| Intersectional Group | Radiograph Count ($N$) | Percentage (%) | Macro Prevalence |
|:---|:---:|:---:|:---:|
| **Male <= 40** | 179 | 8.94% | 18.21% |
| **Male 41-60** | 326 | 16.28% | 22.82% |
| **Male 61-75** | 432 | 21.58% | 26.62% |
| **Male > 75** | 189 | 9.44% | 29.31% |
| **Female <= 40** | 156 | 7.79% | 15.26% |
| **Female 41-60** | 245 | 12.24% | 18.20% |
| **Female 61-75** | 316 | 15.78% | 21.96% |
| **Female > 75** | 159 | 7.94% | 26.16% |
| **Total** | **2,002** | **100.00%** | **22.79%** |

---

## 4. Label Policy Audit: Uniformity of the B0 Mixed Policy

In CheXpert, uncertain labels are represented as $-1$. How these uncertain mentions are converted into binary training targets significantly impacts model behavior.

### 4.1 The B0 Mixed Policy (CheXpert Competition Policy)
The original Stanford CheXpert competition benchmark proposed policy-specific mappings:
- **Atelectasis (AT):** Uncertain $-1 \to 1$ (treated as positive).
- **Cardiomegaly (CM):** Uncertain $-1 \to 1$ (treated as positive).
- **Consolidation (CN):** Uncertain $-1 \to 0$ (treated as negative).
- **Edema (ED):** Uncertain $-1 \to 0$ (treated as negative).
- **Pleural Effusion (PE):** Uncertain $-1 \to 0$ (treated as negative).
- **Missing / Unmentioned (NaN):** Blank $\to 0$ (treated as negative).

### 4.2 Codebase Verification
We inspected the data loader and preprocessing code across all stages:
- `train_b0.py` / `notebooke443e74d1d (1).ipynb` (Cell 19): Applied B0 Mixed Policy.
- `evaluate_b1.py`: Evaluated against B0 Mixed Policy ground truth.
- `train_b2.py`: Extracted features using B0 Mixed Policy labels.
- `train_and_evaluate_b6.py`: Reused B2 feature cache with B0 Mixed Policy labels.
- `run_b7_adversarial_and_corruptions.py`: Reused B3 feature cache with B0 Mixed Policy labels.
- `run_b8_fairness_mitigation.py`: Applied intersectional sample weights to B0 Mixed Policy targets.

> [!IMPORTANT]
> **Definitive Clarification:**
> **Every single stage in this project (B0 through B8) consistently utilized the B0 Mixed Policy.**  
> The assertion in earlier draft reports that "U-Zero was used universally" was an unfortunate narrative misdescription, not a programmatic discrepancy. No experiment ever used pure U-Zero.
