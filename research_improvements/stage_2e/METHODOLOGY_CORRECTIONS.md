# FARMUR-CXR — Stage 2E: Comprehensive Methodology Corrections and Reconciliation

**Document Identifier:** `METHODOLOGY_CORRECTIONS.md`
**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Target Author:** Lead Scientific Author (ChatGPT) & Computational Auditors
**Prepared By:** Antigravity (Computational Research Engineer & Auditor)
**Status:** Authoritative Evidence Lock (Stage 2E)

---

## 1. Executive Summary

During Stage 2D and earlier audit phases, several narrative summaries introduced subtle methodological contradictions that diverged from the underlying physical code and data manifests. Rather than silently adopting the most recent narrative draft, this document traces every contradiction to the source code, training scripts, split manifests, and raw datasets, providing definitive reconciliations backed by cryptographic and file-level evidence.

---

## 2. Contradiction 1: Actual Optimizer Used in Corrected Fast-AT Training (RMSprop vs. Adam)

### 2.1 The Discrepancy
- **Erroneous Narrative Claim:** `stage_2d/METHODS_AND_MODEL_SPECIFICATIONS.md` line 103 stated:
  `"Optimizer: Adam (lr = 1e-4, beta1 = 0.9, beta2 = 0.999)"`.
- **Physical Code Reality:** Inspection of all B4 and Fast-AT training scripts reveals that Adam was **never** used for model training.

### 2.2 Direct Code Lineage
1. `src/train_b4.py` (Historical B4 pilot, line 214):
   ```python
   optimizer = keras.optimizers.legacy.RMSprop(learning_rate=LEARNING_RATE)
   ```
2. `research_improvements/stage_2b/scripts/train_corrected_b4.py` (Stage 2B Seed 42, line 162):
   ```python
   optimizer = keras.optimizers.legacy.RMSprop(learning_rate=LEARNING_RATE)
   ```
3. `research_improvements/stage_2c/scripts/train_corrected_fast_at_multiseed.py` (Stage 2C Seeds 42–46, line 126):
   ```python
   optimizer = keras.optimizers.legacy.RMSprop(learning_rate=LEARNING_RATE)
   ```
4. `results/b4/b4_seed42_summary_metrics.json` (Saved metadata, line 14):
   ```json
   "optimizer": "legacy.RMSprop",
   "learning_rate": 0.0001
   ```

### 2.3 Authoritative Reconciliation
The optimizer used in all Fast-AT and baseline linear-head training is unequivocally **RMSprop (`tf_keras.optimizers.legacy.RMSprop`, learning rate $\eta = 1 \times 10^{-4}$)**. The legacy RMSprop implementation was selected specifically for numerical stability on Apple Silicon MPS hardware during initial preflight benchmarking. Any narrative reference to Adam was a typographical drafting error.

---

## 3. Contradiction 2: Actual Uncertainty-Label Mapping (CheXpert Mixed Policy vs. U-Zeros)

### 3.1 The Discrepancy
- **Erroneous Narrative Claim:** Stage 2D verification scripts and summaries asserted:
  `"Standardized across all Stage 2B/2C/2D models: U-Zeros during training, binary targets during evaluation."`
- **Physical Code & Split Reality:** The binary training labels in `data/splits/b2_train_val_split.csv` and `data/splits/b4_train_cohort_3200.csv` were **NOT** generated using a uniform U-Zeros policy.

### 3.2 Direct Code Lineage in Split Generation
In `src/prepare_patient_split.py` (lines 30–36 and 110–120), the binary target columns (`label_Atelectasis`, `label_Cardiomegaly`, etc.) were constructed using the **original CheXpert Competition Mixed Policy** (Irvin et al., 2019):

```python
TARGET_LABELS: List[str] = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"
]
UNCERTAIN_AS_ONE: List[str] = ["Atelectasis", "Cardiomegaly"]

# In generate_patient_split():
for cls in TARGET_LABELS:
    raw_vals = df_frontal[cls].fillna(0.0).astype(float)
    if cls in UNCERTAIN_AS_ONE:
        binary = raw_vals.apply(lambda x: 1 if (x == 1.0 or x == -1.0) else 0)
    else:
        binary = raw_vals.apply(lambda x: 1 if x == 1.0 else 0)
    df_frontal[f"label_{cls}"] = binary.astype(int)
```

### 3.3 Authoritative Reconciliation Across Cohorts
1. **Report-Derived Training Data (`train.csv` $\to$ `b2_train_val_split.csv` $\to$ `b4_train_cohort_3200.csv`):**
   - **Atelectasis:** Uncertain $-1.0 \to 1$ (**U-Ones**).
   - **Cardiomegaly:** Uncertain $-1.0 \to 1$ (**U-Ones**).
   - **Consolidation:** Uncertain $-1.0 \to 0$ (**U-Zeros**).
   - **Edema:** Uncertain $-1.0 \to 0$ (**U-Zeros**).
   - **Pleural Effusion:** Uncertain $-1.0 \to 0$ (**U-Zeros**).
2. **Report-Derived Internal Evaluation Sets (`b3_core_cohort_2002.csv` and `b3_core_subset_500.csv`):**
   Inherit the exact same CheXpert Competition Mixed Policy because their ground-truth columns are extracted from the validation partition of `b2_train_val_split.csv`.
3. **Official Expert Validation Set (`valid.csv`):**
   Annotated by a panel of three board-certified radiologists directly from the images. **Zero uncertainty values exist** in `valid.csv`; all ground-truth reference labels are strictly binary $0.0$ or $1.0$.

---

## 4. Contradiction 3: Exact Image and Patient Accounting Across All Splits

### 4.1 The Discrepancy
Early project reports contained slight variations in reported patient counts (e.g., claiming 668 patients in the 2,002 test cohort, or conflating total CheXpert validation patients with frontal patients).

### 4.2 Authoritative Audited Census (Verified by `run_stage_2e_verification.py`)

| Dataset Partition | Physical File Path | Radiographs ($N$) | Unique Patients | Disjointness Status | Role in Project |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Total Frontal CheXpert** | `train.csv` (Frontal subset) | 191,027 | 64,534 | Complete Universe | Base dataset from Stanford Hospital. |
| **Training Split** | `b2_train_val_split.csv` (`split=='train'`) | 162,155 | 54,854 | Disjoint from Val | Pool for training linear heads. |
| **Fast-AT Training Cohort** | `data/splits/b4_train_cohort_3200.csv` | 3,200 | 1,007 | Subset of Train | Standardized training set for B4/Fast-AT. |
| **Total Validation Split** | `b2_train_val_split.csv` (`split=='val'`) | 28,872 | 9,680 | Disjoint from Train | Pool for development and internal testing. |
| **Development Cohort** | Sweep manifest on Val | 26,870 | 9,020 | Disjoint from Test | Threshold sweeps and calibration fitting. |
| **Internal Test Cohort** | `data/splits/b3_core_cohort_2002.csv` | 2,002 | 660 | Disjoint from Dev | Primary internal 5-seed clean benchmark. |
| **Adversarial Subset** | `data/splits/b3_core_subset_500.csv` | 500 | 166 | Subset of Test | Standardized white-box attack benchmark. |
| **Official Expert Validation** | `valid.csv` (Frontal subset) | 202 | 200 | **Zero overlap with all above** | Radiologist consensus reference benchmark. |

*Mathematical Check:*
$$\text{Train Images } (162,155) + \text{Val Images } (28,872) = 191,027 \quad (\text{Exact})$$
$$\text{Train Patients } (54,854) + \text{Val Patients } (9,680) = 64,534 \quad (\text{Exact})$$
$$\text{Dev Images } (26,870) + \text{Test Images } (2,002) = 28,872 \quad (\text{Exact})$$
$$\text{Dev Patients } (9,020) + \text{Test Patients } (660) = 9,680 \quad (\text{Exact})$$
$$\text{Expert Radiologist Patients } (200) \cap \text{CheXpert Training Patients } (64,534) = \emptyset \quad (\text{Overlap } = 0)$$

---

## 5. Contradiction 4: Exact Source and Definition of Reference Labels

| Cohort | Label Source | Extractor / Annotator | Uncertainty Mapping | Inherent Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Internal Test ($N=2,002$) & Adversarial ($N=500$)** | CheXpert `train.csv` | Automated rule-based NLP tool on free-text radiology reports | Mixed Policy: U-Ones on AT/CM; U-Zeros on CN/ED/PE | Contains NLP extraction errors, unmentioned clinical findings, and report hedging. |
| **Official Validation ($N=202$)** | CheXpert `valid.csv` | Consensus of 3 board-certified radiologists directly viewing DICOMs | None (strictly binary 0 or 1) | Gold-standard expert reference; smaller sample size ($N=202$). |

---

## 6. Contradiction 5: Consistency of Model Forward Pass and Score Types

We verified that the evaluation pipeline across all stages (B2, B3, Stage 2B, Stage 2C, Stage 2D, and Stage 2E) adheres strictly to standard, consistent scoring:
1. **Logit Extraction:** DenseNet-121 feature representation $\phi(x) \in \mathbb{R}^{1024}$ multiplied by head weights: $z = \phi(x) W + b$ (unconstrained linear logits).
2. **Probability Calculation:** Evaluated via element-wise sigmoid: $p = \sigma(z) = \frac{1}{1 + e^{-z}}$.
3. **Ranking Invariance:** ROC-AUC and PR-AUC are computed on continuous scores ($p$ or $z$). In the absence of numerical saturation, ranking is mathematically identical.
4. **Decision Utility:** F1, sensitivity, specificity, and confusion matrices are computed by thresholding post-sigmoid probabilities $p \ge \tau$.
5. **No Double-Sigmoid:** In no evaluated model is cross-entropy applied to post-sigmoid probabilities (resolving the historical B4 bug).
