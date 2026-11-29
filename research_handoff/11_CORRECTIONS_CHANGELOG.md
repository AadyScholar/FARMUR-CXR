# FARMUR-CXR: Corrections & Audit Changelog
**Document Identifier:** `research_handoff/11_CORRECTIONS_CHANGELOG.md`  
**Target Audience:** Project Supervisors, Examiners & Lead Author (ChatGPT)  
**Prepared By:** Antigravity (Lead Research Engineer & Computational Auditor)  

---

## 1. Scope of the Computational Audit

This document catalogues every corrected claim, reconciled metric, resolved discrepancy, and rectified documentation error across the FARMUR-CXR research project. 

ChatGPT must adhere strictly to these corrections when authoring the final Master Research Report.

---

## 2. Itemized Changelog of Corrected Claims

### Item 1: Patient-Level Data Leakage Claim
- **Previous Erroneous Claim:** Earlier drafts stated that the original CheXpert data partition lacked patient-level separation and that images from the same patient appeared in both training and validation sets.
- **Audited Truth:** The CheXpert training and validation partitions have **zero patient overlap** ($54,854 \cap 9,680 = \emptyset$). The original B0 Kaggle notebook simply did not establish an internal train/val split within its training partition; instead, it evaluated on 16 sampled images.
- **Required Action in Report:** Remove all claims of patient leakage. Explain that B0 lacked an internal patient partition, whereas B2–B8 established strict patient-disjoint splits.

### Item 2: B0 Validation Performance & The "0.56 ROC-AUC" Myth
- **Previous Erroneous Claim:** The Master Report draft listed B0 as achieving a Validation ROC-AUC of 0.56 and a validation loss of 0.45.
- **Audited Truth:** ROC-AUC was **never computed** in B0. The executed notebook output (`notebooke443e74d1d (1).ipynb`, Cell 29) shows Validation Macro F1 = 0.3991 and loss = 0.5886 on exactly 16 images. The historical screenshot reported F1 = 0.56 and loss = 0.45.
- **Required Action in Report:** Explicitly state that no ROC-AUC was computed in B0. Document the discrepancy between the screenshot and the executed notebook output.

### Item 3: Five-Seed B2 Numerical Reconciliation
- **Previous Discrepancy:** Multiple conflicting metrics were cited for the Soft-F1 vs. BCE-with-logits head-to-head comparison.
- **Audited Truth:** Authoritative 5-seed figures from `results/b2/b2_seeds_summary.csv`:
  - **Macro logit ROC-AUC:** Arm B2-A (Soft-F1) = $0.5619 \pm 0.0461$; Arm B2-B (BCE) = $0.6983 \pm 0.0006$. Paired difference: **+0.1365** (paired $t$-test $p = 0.0027$, exact Wilcoxon $p = 0.0625$).
  - **Macro Average Precision (AP):** B2-A = $0.2804 \pm 0.0205$; B2-B = $0.3961 \pm 0.0002$. Paired difference: **+0.1157** ($p = 0.0012$).
  - **Thresholded F1 ($\tau = 0.50$):** B2-A = $0.4044 \pm 0.0142$; B2-B = $0.2321 \pm 0.0147$. Paired difference: **-0.1723** ($p < 0.0001$).
- **Required Action in Report:** Cite these exact 5-seed statistics and explain that Soft-F1 achieves higher F1 at $\tau=0.50$ solely by predicting continuous probabilities clustered near 0.50.

### Item 4: B2 Demographic Subgroup Metrics
- **Previous Discrepancy:** The sex-gap and age-gap rows in earlier Section 11 drafts did not match verified artifacts.
- **Audited Truth:** Verified 5-seed demographic metrics:
  - **Sex AUC Gap:** B2-A = $0.0072 \pm 0.0024$; B2-B = $0.0083 \pm 0.0015$. Paired difference: $+0.0011$ (95% CI: $[-0.0027, +0.0050]$, $p = 0.4618$).
  - **Age AUC Gap:** B2-A = $0.0439 \pm 0.0103$; B2-B = $0.0622 \pm 0.0027$. Paired difference: $+0.0183$ (95% CI: $[+0.0041, +0.0325]$, $p = 0.0234$).
- **Required Action in Report:** Update all tables and narrative interpretations with these verified numbers.

### Item 5: Core Cohort Age Stratum Counts
- **Previous Erroneous Counts:** Earlier draft tables reported sample counts of 328, 741, 626, and 307.
- **Audited Truth:** Verified counts in the 2,002-image cohort:
  - $\le 40$ Years: **335** images (108 patients)
  - $41 - 60$ Years: **571** images (200 patients)
  - $61 - 75$ Years: **748** images (201 patients)
  - $> 75$ Years: **348** images (151 patients)
  - Total: $335 + 571 + 748 + 348 = \mathbf{2,002}$.
- **Required Action in Report:** Use the verified counts ($335, 571, 748, 348$) in all demographic tables.

### Item 6: Uncertain-Label Policy Description
- **Previous Erroneous Claim:** The report stated that "U-Zero was universally applied across every stage".
- **Audited Truth:** All stages (B0 through B8) consistently utilized the **B0 Mixed Policy** (Atelectasis/Cardiomegaly uncertain $\to 1$; Consolidation/Edema/Effusion uncertain $\to 0$; missing $\to 0$).
- **Required Action in Report:** Document the B0 Mixed Policy as the uniform standard across all stages. Acknowledge that earlier mentions of U-Zero were documentation typos.

### Item 7: B0 Data Augmentation Specification
- **Previous Erroneous Claim:** Reported generic $\pm 10\%$ transformations.
- **Audited Truth:** The executed B0 notebook configured Keras `ImageDataGenerator` with:
  $$\text{rotation\_range}=20^\circ, \quad \text{shear\_range}=0.2, \quad \text{zoom\_range}=0.2$$
  $$\text{width\_shift\_range}=0.2, \quad \text{height\_shift\_range}=0.2, \quad \text{horizontal\_flip}=\text{True}$$
- **Required Action in Report:** Report the exact $20^\circ$ and $0.2$ augmentation parameters.

### Item 8: Compute Environment Attribution
- **Previous Erroneous Claim:** Stated that all stages ran on Apple Silicon M1 CPU.
- **Audited Truth:** Stage B0 was historically trained in the Kaggle notebook cloud GPU environment. Stages B1 through B8 were executed locally on Apple Silicon M1 (8 GB RAM).
- **Required Action in Report:** Accurately differentiate between the Kaggle B0 training environment and the local Apple Silicon M1 execution environment.

### Item 9: Robustness Framing for Below-Chance AUC
- **Previous Misleading Claim:** Claimed Fast-AT was "4.48x more robust" under PGD-10 without mentioning that the model inverted ranking.
- **Audited Truth:** Under PGD-10 ($\epsilon=4/255$), Standard BCE achieves Macro AUC = 0.0510 and Fast-AT achieves 0.2283 (+0.1773 gain). Both values are below chance ($0.5000$).
- **Required Action in Report:** Clarify that while Fast-AT provides significant mitigation, both models remain inverse rankers under multi-step PGD attack.

### Item 10: Phase B9 External Generalization
- **Previous Ambiguity:** Unclear whether external images from MIMIC-CXR and OpenI were evaluated.
- **Audited Truth:** B9 was an in-silico metadata harmonization and theoretical threshold transfer study. **No external image pixels were evaluated.**
- **Required Action in Report:** Mark external image generalization as **UNTESTED** on radiographs.
