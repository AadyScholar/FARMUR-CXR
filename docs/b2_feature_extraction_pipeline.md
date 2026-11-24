# FARMUR-CXR: Stage B2 Feature Extraction Pipeline Specification
**Academic B.Tech Project: Fairness-Aware and Adversarially Robust Multi-label Classification for Chest X-ray Images**
*Document Version: 1.1 (Audited & Refined) — November 17, 2026*

---

## 1. System Architecture & Objectives

The Stage B2 feature extraction pipeline pre-computes and caches frozen DenseNet-121 representations for all **191,027 frontal training images** from CheXpert Small.

### Core Objectives:
1. **Preserve Baseline Invariants:** Use the exact, verified B0 checkpoint (`FARMUR_CXR_B0.keras`, SHA256: `57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b`) and exact preprocessing (RGB, 224×224, nearest-neighbor resizing, 1/255 rescaling, no augmentation).
2. **Eliminate Redundant Forward Passes:** By caching the 1024-dimensional global-average-pooled features once (~2 to 2.5 hours one-time cost), subsequent linear-head training runs (B2-A Soft-F1 vs. B2-B Binary Cross-Entropy) run with vastly reduced overhead.
   - *Note on Training Speed:* Prior mentions of "< 5 seconds per epoch" represent an **unmeasured theoretical projection** based on linear FLOPs over pre-computed vectors, not an empirical measurement.
3. **Strict Memory and Disk Safety:** Bounded resident set size ($< 1.0\text{ GB}$ peak RSS under batch size 16 and chunk size 2,500) and minimal disk footprint (~750 MB, leaving >98 GB free).
4. **Resumable Transactional Processing:** Chunked disk writes committed with an external atomic manifest so any interruption safely resumes without losing completed chunks.

---

## 2. Cryptographic Checkpoints & Provenance

The baseline B0 model file and source datasets have been cryptographically verified:

| File / Component | Physical Path | File Size | SHA256 Checksum | Verification Status |
| :--- | :--- | :---: | :---: | :---: |
| **B0 Keras Model** | `FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras` | 29,340,912 B | `57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b` | **VERIFIED (Bit-Identical)** |
| **B0 Weights HDF5** | `FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.weights.h5` | 29,111,664 B | `231b0847bfab7357abecbbe69cff9c3f7bf6efdb949f9499d15864df2f82844f` | **VERIFIED (Bit-Identical)** |
| **Source Dataset CSV** | `/Users/aady/Downloads/archive/train.csv` | ~44 MB | `b4bcd3d7942de23349bbe922a2389185d639cb06a24e700efb4980caae80b8e8` | **RECORDED** |
| **Split Table CSV** | `data/splits/b2_train_val_split.csv` | ~19 MB | `ba45dffe53813f0c9e572b67b09e167405be0cae619629cc97eea20bb516c112` | **RECORDED** |
| **Split Manifest JSON** | `data/splits/b2_patient_split_manifest.json` | 1,623 B | `048f08c63228f000092c58d0f0e74e3774291bd1ec43c3ed79920d2da0c64a83` | **RECORDED** |

---

## 3. Patient-Level Train / Internal-Validation Split

To prevent anatomical data leakage across multiple studies of the same patient, splitting is strictly enforced **by unique patient ID**, never by individual image.

### Split Methodology & Parameters:
- **Random Seed:** `42` (`np.random.default_rng(seed=42)`)
- **Partition Ratio:** 85% Train Patients / 15% Internal Validation Patients
- **Manifest File:** `data/splits/b2_patient_split_manifest.json`
- **Alignment Table:** `data/splits/b2_train_val_split.csv`

### Partitioning Statistics:
- **Total Frontal Images:** 191,027 (100.0%) across 64,534 unique patients.
- **Train Cohort:** 54,854 patients (85.00%), **162,155 images** (84.89%).
- **Internal Validation Cohort:** 9,680 patients (15.00%), **28,872 images** (15.11%).
- **Patient Overlap:** **0 patients** (disjointness confirmed).

### Label Prevalence Balance (Train vs. Internal Val):
| Pathology | Train Positives | Train Prevalence | Val Positives | Val Prevalence | Absolute Delta ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | 50,544 | 31.17% | 9,033 | 31.29% | **+0.11%** |
| **Cardiomegaly** | 25,626 | 15.80% | 4,467 | 15.47% | **-0.33%** |
| **Consolidation** | 10,928 | 6.74% | 2,055 | 7.12% | **+0.38%** |
| **Edema** | 42,398 | 26.15% | 7,273 | 25.19% | **-0.96%** |
| **Pleural Effusion** | 65,038 | 40.11% | 11,853 | 41.05% | **+0.94%** |

*(Prevalence denominators are strictly subset counts: 162,155 for train, 28,872 for validation).*

---

## 4. Chunked, Resumable Feature Extraction Pipeline

### Implementation Script: `src/extract_features_b2.py`

1. **Storage Container:** HDF5 (`data/features/b2_densenet121_features.h5`)
   - `/features`: `float32`, shape `(191027, 1024)`, chunked `(1024, 1024)`
   - `/labels`: `int8`, shape `(191027, 5)`, chunked `(1024, 5)`
   - `/patient_ids`: UTF-8 variable-length string array `(191027,)`
   - `/image_paths`: UTF-8 variable-length string array `(191027,)`
   - `/split`: UTF-8 variable-length string array `(191027,)` (`'train'` vs `'val'`)
2. **Chunking & Transaction Protocol:**
   - Chunk size: **2,500 images** per chunk ($\lceil 191,027 / 2,500 \rceil = 77$ chunks total).
   - Batch size within chunk: **16 images**.
   - **Post-Write Read-Back Verification:**
     1. Pre-write validation (no NaNs, no Infs, positive L2 norm).
     2. Write slice to HDF5 and call `f.flush()`.
     3. **Read back slice from disk** into a separate buffer and assert bitwise equality against memory tensor.
     4. Calculate SHA256 of the read-back byte array (`hashlib.sha256(slice.tobytes()).hexdigest()`).
     5. Only after read-back verification passes, append chunk record to manifest.
     6. **Atomic Manifest Commit:** Writes to temporary file (`manifest.json.tmp`), flushes with `os.fsync()`, and performs atomic swap via `os.replace()`.
3. **Strong Resume Validation:**
   - The engine does **not** blindly trust the manifest on resumption.
   - On restart, it verifies the structural integrity of the HDF5 file.
   - For every chunk listed as completed, it reads the slice from disk, verifies no NaNs/Infs, asserts positive L2 norm, recalculates the SHA256 checksum, and compares it against the recorded manifest hash.
   - It verifies that HDF5 labels match the split CSV.
   - If any chunk fails validation, it **halts execution immediately** and reports the exact chunk and discrepancy, preserving all files intact for inspection.
4. **HDF5 Non-Transactional Disclaimer:**
   - HDF5 is not an ACID transactional database. Process interruption during raw file modification could cause structural inconsistencies. The pipeline mitigates this via disk flushing, read-back checksums, atomic manifest tracking, and strict resume validation.

---

## 5. Resource Consumption & Operating Envelopes

### Memory Footprint (RAM):
- **Unified Memory on M1 Air:** 8.0 GB
- **Batch Tensor (16 images × 224 × 224 × 3 × 4 bytes):** ~9.6 MB
- **Chunk Tensor (2,500 features × 1024 × 4 bytes):** ~10.2 MB
- **Peak Measured RSS (20-Batch Benchmark):** **876.8 MB**
- **Advisory Warning Threshold:** **2,048 MB** (Software warning threshold to alert the operator before system swap thrashing; *not a hard operating-system limit*).

### Disk Footprint:
- **Raw Feature Dataset ($191,027 \times 1024 \times 4\text{ B}$):** **746.2 MB**
- **Labels Dataset ($191,027 \times 5 \times 1\text{ B}$):** **0.91 MB**
- **Metadata (Paths, IDs, Manifests):** **~15.0 MB**
- **Total Expected Cache Size:** **~762 MB** ($0.744\text{ GB}$)
- **Available Disk Space:** **98.76 GB** (132.7× headroom).

### Execution Time (Extrapolated from 20-Batch Benchmark):
- **Throughput:** $26.8\text{ images/second}$
- **Baseline Wall Time:** **~1 hour 58 minutes**
- **Conservative (+25% thermal throttling allowance):** **~2 hours 28 minutes**

---

## 6. Pre-Training Cache Validation Protocol

Before any training run (B2-A or B2-B) touches the cached features, `src/verify_feature_cache.py` executes:
1. **Completeness & Shape Check:** `(191027, 1024)` float32 features, `(191027, 5)` int8 labels.
2. **Numerical Validity:** Zero NaNs, zero Infs, finite positive L2 norms.
3. **Cryptographic Integrity:** Re-computes SHA256 for all completed chunks and compares with manifest.
4. **Row Alignment:** Bitwise match between HDF5 labels and `b2_train_val_split.csv`.
5. **Split Disjointness:** Zero patient overlap between train and internal-validation sets.
