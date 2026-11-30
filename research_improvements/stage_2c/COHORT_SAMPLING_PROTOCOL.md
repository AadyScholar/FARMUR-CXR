# FARMUR-CXR — Stage 2C: Deterministic Cohort Sampling Protocol

**Author:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 30, 2026  
**Status:** SPECIFICATION & AUDIT TRAIL

---

## 1. Rationale and Objective

To evaluate 10 models (5 Baseline BCE seeds + 5 Corrected Fast-AT seeds) across multi-step white-box adversarial attacks (FGSM and 10-step PGD) within local computational constraints (Apple M1 8 GB RAM), Stage 2C defines a deterministic, patient-clustered evaluation subset of exactly **500 radiographs**.

### Strict Scientific Safeguards
1. **Prediction Agnostic:** The subset was selected strictly from metadata *prior* to evaluating model predictions.
2. **Patient-Clustered:** Sampling was performed at the patient level (`patient_id`). Every radiograph associated with a selected patient is included; no patient is split across the subset boundary.
3. **Multi-Label Representation:** All five target pathologies have both positive and negative cases.
4. **Identical Cohort Membership:** The exact same 500 images are evaluated across all 5 seeds for both Model A and Model B under Clean, FGSM, and PGD-10.
5. **Sensitivity Verification:** Seed 42's complete 2,002-image evaluation from Stage 2B remains available as an authoritative baseline to verify that findings on the 500-image subset represent the full cohort.

---

## 2. Deterministic Sampling Algorithm

1. Load `data/splits/b3_core_cohort_2002.csv` ($N = 2,002$ radiographs, 660 unique patients).
2. Extract the set of unique patient IDs and sort lexicographically:
   $$\mathcal{P}_{\text{sorted}} = \text{sort}(\text{unique}(\text{cohort\_df}[\text{'patient\_id'}]))$$
3. Apply a fixed pseudo-random permutation with seed $S = 42$:
   $$\mathcal{P}_{\text{perm}} = \text{Permutation}(\mathcal{P}_{\text{sorted}}, \text{seed}=42)$$
4. Iteratively accumulate patients until the total image count reaches or exceeds 500:
   $$\mathcal{S}_{\text{patients}} = \bigcup_{i=1}^K \{\mathcal{P}_{\text{perm}}[i]\} \quad \text{such that } \sum_{i=1}^K N_{\text{images}}(\mathcal{P}_{\text{perm}}[i]) \ge 500$$
5. In this cohort, $K = 166$ patients exactly yielded $N = \mathbf{500}$ radiographs.
6. Target file saved to: `data/splits/b3_core_subset_500.csv`.

---

## 3. Cohort Composition and Prevalence Comparison

| Demographic / Clinical Dimension | Full Core Cohort (`b3_core_cohort_2002.csv`) | 500-Image Subset (`b3_core_subset_500.csv`) | Concordance / Prevalence Shift |
| :--- | :--- | :--- | :--- |
| **Total Radiographs ($N$)** | 2,002 | **500** | Exactly 24.98% sample fraction |
| **Unique Patients ($P$)** | 660 | **166** | Exactly 25.15% patient fraction |
| **Mean Images per Patient** | $3.03 \pm 2.84$ | $3.01 \pm 2.68$ | Negligible shift ($\Delta = -0.02$) |
| **Sex: Male / Female** | 1,180 (58.9%) / 822 (41.1%) | 296 (59.2%) / 204 (40.8%) | $\Delta \le 0.3\%$ |
| **Mean Patient Age** | $62.3 \pm 16.8$ years | $62.7 \pm 16.4$ years | $\Delta = +0.4$ years |
| **Atelectasis Positives** | 602 (30.07%) | 115 (23.00%) | Adequate power (115 positive cases) |
| **Cardiomegaly Positives** | 268 (13.39%) | 76 (15.20%) | Adequate power (76 positive cases) |
| **Consolidation Positives** | 121 (6.04%) | 36 (7.20%) | Adequate power (36 positive cases) |
| **Edema Positives** | 538 (26.87%) | 144 (28.80%) | Adequate power (144 positive cases) |
| **Pleural Effusion Positives** | 752 (37.56%) | 184 (36.80%) | Adequate power (184 positive cases) |

All 5 pathology classes have sufficient positive samples (from 36 to 184 cases) to compute stable class-specific ROC-AUC and average precision metrics without degenerate single-class batches.
