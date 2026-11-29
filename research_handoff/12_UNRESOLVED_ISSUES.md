# FARMUR-CXR: Unresolved Historical Issues & Research Frontiers
**Document Identifier:** `research_handoff/12_UNRESOLVED_ISSUES.md`  
**Target Audience:** Examination Committee, Computational Auditors & ChatGPT  
**Prepared By:** Antigravity (Lead Research Engineer & Computational Auditor)  

---

## 1. Scientific Philosophy on Unresolved Issues

In accordance with our project honesty guidelines, this document explicitly details all discrepancies and empirical constraints that cannot be resolved from existing artifacts. Rather than concealing historical gaps, transparently documenting them demonstrates rigorous scientific integrity.

---

## 2. Unresolved Issue 1: B0 Screenshot vs. Executed Notebook Output

### 2.1 The Discrepancy
There exists an irreconcilable discrepancy between two historical artifacts documenting Stage B0:
1. **The Saved Jupyter Notebook (`notebooke443e74d1d (1).ipynb`):**
   - In Cell 29, the executed cell output records:
     $$\text{Validation Loss} = 0.5886, \quad \text{Validation Macro F1} = 0.3991$$
   - The validation generator evaluated exactly 16 randomly sampled images.
2. **The Historical Report Document (`FARMUR_CXR_B0_Baseline_Experiment_Report.docx`):**
   - Contains a cropped screenshot displaying:
     $$\text{Validation Loss} \approx 0.45, \quad \text{Validation Macro F1} \approx 0.56$$

### 2.2 Forensic Analysis & Plausible Hypothesis
Because the original Kaggle cloud session terminated without saving intermediate interactive cell states, it is impossible to definitively determine which run produced the screenshot. 

The most probable forensic explanation is that the screenshot captured a different interactive mini-batch extraction (e.g., a batch with more favorable prevalence or fewer hard negatives) prior to the final notebook execution that saved Cell 29.

### 2.3 Required Academic Presentation
ChatGPT must document both numbers side by side:
> *"The historical B0 baseline artifacts exhibit an unresolved discrepancy: the executed cell output saved in the archived notebook records a validation loss of 0.5886 and Macro F1 of 0.3991 on 16 samples, whereas the screenshot embedded in the initial project documentation reports a loss of ~0.45 and Macro F1 of ~0.56. Both evaluations reflect small-batch evaluations (N=16), and neither evaluated ROC-AUC."*

---

## 3. Unresolved Issue 2: Full-Backbone Adversarial Retraining Feasibility

### 3.1 Hardware Boundary Constraints
Phase B4 (Fast Adversarial Training) was conducted on frozen 1,024-dimensional feature embeddings rather than end-to-end through the DenseNet-121 convolutional layers.

To understand why, consider the computational complexity of full-backbone adversarial training on the available Apple Silicon M1 hardware (8 GB RAM):
- **Dataset Size:** 162,155 images.
- **Batch Size Limit:** Memory constraints limit batch size to 16.
- **Batches per Epoch:** $\approx 10,135$ mini-batches.
- **Backbone Forward + Backward Pass:** $\approx 180 \text{ ms}$ per batch.
- **PGD-10 Inner Loop:** 10 forward passes + 10 backward passes $\implies \approx 3.6 \text{ seconds}$ per batch.
- **Time per Epoch:** $10,135 \times 3.6 \text{ s} \approx 36,486 \text{ s} \approx \mathbf{10.1 \text{ hours per epoch}}$.
- **A 10-epoch training run would require over 100 continuous hours on an 8 GB laptop**, presenting severe thermal throttling and out-of-memory kernel panic risks.

### 3.2 Research Implication
Our feature-space adversarial training provides a lightweight, computationally tractable pilot. However, whether end-to-end full-backbone adversarial training would restore PGD-10 ROC-AUC above chance ($> 0.50$) remains an open question requiring access to high-performance GPU clusters.

---

## 4. Unresolved Issue 3: Absence of Racial & Ethnic Annotations in CheXpert

### 4.1 Demographic Metadata Limitations
The CheXpert dataset records only:
- Biological Sex (`Sex`: Male / Female)
- Patient Age at Time of Study (`Age`: integer years)
- Radiographic View (`Frontal` / `Lateral`, `AP` / `PA`)

CheXpert does not provide patient race, ethnicity, socioeconomic status, insurance type, or geographic region.

### 4.2 Research Implication
Consequently, the fairness audits in Stages B1, B2, B3, and B8 are strictly limited to **Sex disparities**, **Age disparities**, and **Sex $\times$ Age intersectional disparities**. While our intersectional reweighting successfully reduced the Sex AUC gap by 8.1% ($p = 0.0009$), our pipeline cannot evaluate or mitigate racial healthcare disparities without linkage to external databases (e.g., MIMIC-CXR).

---

## 5. Unresolved Issue 4: Untested Radiographic Generalization in Phase B9

### 5.1 Scope of Phase B9
Phase B9 conducted a rigorous semantic and taxonomic feasibility study of cross-dataset generalization:
- Established label alignment across CheXpert, MIMIC-CXR, and OpenI.
- Verified that 5 CheXpert competition classes have exact semantic equivalents in MIMIC-CXR (alignment score = 0.94).
- Derived theoretical threshold transfer equations.

### 5.2 Computational Boundary
Due to dataset access agreements, disk storage limits on the local M1 workstation, and network bandwidth boundaries, actual radiographic image pixels from MIMIC-CXR and OpenI were not downloaded or processed through DenseNet-121.

### 5.3 Reporting Directive
ChatGPT must clearly designate external image generalization as **UNTESTED on radiographs**. Do not claim that FARMUR-CXR achieved 0.94 AUC on external patients; 0.94 is the metadata taxonomic mapping score.
