# FARMUR-CXR: Project Overview, Clinical Context & Architectural Framework
**Document Identifier:** `research_handoff/01_PROJECT_OVERVIEW.md`  
**Target Audience:** Academic Examiners, Project Supervisors & ChatGPT  
**Prepared By:** Antigravity (Lead Research Engineer & Computational Auditor)  

---

## 1. Project Identity & Clinical Scope

**Project Title:** FARMUR-CXR — Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification  
**Academic Degree:** Bachelor of Technology (B.Tech) Minor Project  
**Institution:** Academic Project Repository  
**Clinical Domain:** Multi-label automated thoracic pathology detection from frontal and lateral chest radiographs.  

### 1.1 The Clinical Challenge
Chest radiographs (CXRs) are the most frequently performed diagnostic imaging examination globally. However, automated deep learning diagnostic models encounter three severe vulnerabilities that impede safe clinical deployment:
1. **Adversarial Fragility:** Imperceptible perturbations to image pixel values ($\epsilon \le 4/255$) can completely invert the model's diagnostic ranking, converting high-confidence pneumonia diagnoses into clear lungs or vice versa.
2. **Demographic Disparity:** Deep networks systematically underperform on vulnerable demographic subgroups (e.g., female patients, geriatric individuals $>75$ years), leading to unequal diagnostic error rates and exacerbating existing health disparities.
3. **Severe Probability Miscalibration:** Multi-label classification models trained under class imbalance output raw probabilities that do not reflect true posterior risk, yielding massive under-diagnosis when default decision thresholds ($\tau = 0.50$) are naively applied.

### 1.2 Target Pathologies
In alignment with the official **CheXpert Competition Benchmark** (Irvin et al., Stanford ML Group, 2019), our investigation focuses on five primary thoracic observations:
- **Atelectasis (AT):** Partial or complete collapse of the lung tissue.
- **Cardiomegaly (CM):** Abnormal enlargement of the heart silhouette.
- **Consolidation (CN):** Filling of alveolar spaces with liquid, pus, or fluid (typical of severe pneumonia).
- **Edema (ED):** Extravascular fluid accumulation in the lung parenchyma (congestive heart failure).
- **Pleural Effusion (PE):** Fluid collection in the pleural cavity surrounding the lungs.

---

## 2. Model Architecture & Pipeline Design

### 2.1 The DenseNet-121 Backbone
Across all experimental stages (B0 through B8), the primary vision backbone is **DenseNet-121** (Huang et al., 2017):
- **Feature Extraction Topology:** Consists of 4 Dense Blocks with Dense Connectivity (each layer receives inputs from all previous layers within the block) separated by Transition Layers (convolution + $2 \times 2$ average pooling).
- **Input Resolution:** $224 \times 224$ pixels, 3-channel RGB (grayscale CXR images replicated across channels).
- **Pre-training:** Pre-trained on ImageNet-1k, utilizing learned low-level edge and texture filters.
- **Feature Representation:** Global Average Pooling (GAP) collapses the final $7 \times 7 \times 1024$ convolutional feature maps to a compact $d = 1024$-dimensional feature vector $h(x) \in \mathbb{R}^{1024}$.

### 2.2 Classification Heads: Historical vs. Modern
- **Historical Head (B0):** Dense layer with 5 units, batch normalization, and a hard-coded final `sigmoid` activation ($p = \sigma(W h(x) + b)$). As discovered in Phase P0, embedding `sigmoid` directly into the graph created downstream evaluation distortions when loss functions expecting logits were applied.
- **Modern Head (B2–B8):** Linear classification layer ($z = W h(x) + b \in \mathbb{R}^5$) outputting unconstrained logits $z_k$, enabling exact gradient backpropagation with `tf.nn.sigmoid_cross_entropy_with_logits` and proper post-hoc temperature and Platt scaling.

---

## 3. Hardware Boundaries & The Feature Caching Innovation

### 3.1 Compute Environment
All experiments following the initial B0 Kaggle run were executed locally on resource-constrained commodity consumer hardware:
- **Processor:** Apple Silicon M1 (8 cores: 4 Firestorm performance cores, 4 Icestorm efficiency cores).
- **System Memory:** 8 GB unified LPDDR4X memory (shared dynamically between CPU and GPU).
- **Storage:** Internal NVMe SSD.
- **Operating System:** macOS Darwin (Unix).
- **Execution Backend:** PyTorch / TensorFlow with Metal Performance Shaders (MPS) and multi-threaded CPU fallback (`torch.set_num_threads(4)`).

### 3.2 The Feature-Caching Mechanism
Full-backbone gradient backpropagation for a 162,155-image dataset with multi-step adversarial attacks (PGD-10) requires approximately 12–15 hours per epoch on an M1 CPU and easily exceeds the 8 GB unified memory threshold. 

To overcome this constraint without sacrificing methodological rigor, our pipeline implements a **High-Performance Feature-Caching Architecture**:
1. **Backbone Feature Freezing:** The pre-trained DenseNet-121 backbone is evaluated once over the training, validation, and evaluation cohorts.
2. **Dense Array Serialization:** 1,024-dimensional feature embeddings are extracted from the Global Average Pooling layer and stored in contiguous memory-mapped NumPy arrays (`.npy`):
   - Training Partition: `b2_features_train.npy` (162,155 samples $\times$ 1,024 floats $\approx$ 664 MB).
   - Validation Partition: `b2_features_val.npy` (28,872 samples $\times$ 1,024 floats $\approx$ 118 MB).
   - Core Evaluation Cohort: `b3_features_eval.npy` (2,002 samples $\times$ 1,024 floats $\approx$ 8.2 MB).
   - Calibration/Dev Cohort: `b5_features_dev.npy` (26,870 samples $\times$ 1,024 floats $\approx$ 110 MB).
3. **Rapid Head Retraining:** Classification heads can be trained and evaluated across multiple loss functions, optimization objectives, and random seeds in seconds, enabling extensive statistical replication ($N = 5$ seeds, 10,000 bootstrap iterations) within strict hardware budgets.

---

## 4. Experimental Trajectory Summary (B0 through B9)

The research progression encompasses ten distinct phases:

| Phase | Designation | Primary Objective | Key Scientific Output |
|:---:|:---|:---|:---|
| **B0** | Kaggle Baseline | Initial model training on CheXpert mini | Baseline weights saved; 16-sample validation bug identified |
| **B1** | Replication & Audit | Local reproduction of B0 on 202 samples | Diagnosed severe output probability saturation ($p \in \{0.0, 1.0\}$) |
| **B2** | Objective Comparison | Soft-F1 vs. BCE-with-logits across 5 seeds | BCE achieves +0.1365 AUC ($p=0.0027$); proved zero-gradient defect |
| **B3** | Robustness Baseline | Standard evaluation under FGSM and PGD-10 | Discovered double-sigmoid gradient distortion; established baseline |
| **B4** | Fast-AT Pilot | Adversarial training on feature space | Mitigates PGD-10 collapse (+0.2430 AUC paired gain); clean trade-off |
| **Bootstrap** | Statistical Audit | 10,000 patient-clustered resamples | Confirmed B4 robustness gain is statistically significant ($p < 0.0001$) |
| **B5** | Calibration & Thresholds | Post-hoc Platt scaling and Dev-Opt thresholds | +102.8% F1 gain ($0.2177 \to 0.4414$); 58% ECE reduction ($0.0543 \to 0.0228$) |
| **B6** | Loss Formulation Benchmark | Systematic study of 4 losses across 5 seeds | Macro AUC is invariant ($p > 0.05$); complex losses ruin calibration |
| **B7** | Multi-Budget Robustness | FGSM/PGD at 4 budgets vs 9 natural corruptions | Proved selective vulnerability to adversarial perturbations |
| **B8** | Fairness Mitigation | Group-balanced & intersectional reweighting | Intersectional reweighting cuts Sex Gap by 8.1% ($p=0.0009$) |
| **B9** | External Feasibility | Cross-dataset harmonization (MIMIC/OpenI) | Metadata compatibility verified (0.94); external images UNTESTED |

---

## 5. Methodological Guidelines for the Final Report

1. **Explicit Separation of Measurement and Interpretation:** Report empirical measurements objectively. Separate measured outcomes (e.g., lower AUC in patients $>75$) from clinical interpretations (e.g., hypothesis of anatomical multimorbidity).
2. **Transparent Acknowledgment of Constraints:** Emphasize that all experiments operated under an 8 GB RAM envelope without commercial GPU clusters, demonstrating that rigorous computational and statistical validation can be conducted on consumer hardware.
3. **No Clinical Overclaiming:** Clearly state that this work represents an exploratory academic feasibility study and does not claim clinical deployment readiness.
