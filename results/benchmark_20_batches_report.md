# FARMUR-CXR: 20-Batch Computational Timing Benchmark Report

**Date:** November 17, 2026  
**Platform:** Apple M1 (8 GB Unified Memory, macOS)  
**Framework:** TensorFlow / tf_keras (CPU backend)  
**Model:** DenseNet-121 Frozen Backbone (Input: 224x224x3, Output: 1024-d GAP)  
**Batch Size:** 16  
**Batches Benchmarked:** 20 (320 representative frontal training images)  

---

## 1. Measured Benchmark Timings

| Metric | Mean | Std Dev | Median | Min | Max | Unit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Total Batch Time** | **0.5968** | 0.0725 | **0.5586** | 0.5315 | 0.7777 | s / batch |
| **Image I/O & Preprocessing** | **0.0191** | 0.0063 | **0.0174** | 0.0157 | 0.0451 | s / batch |
| **DenseNet Forward Pass** | **0.5777** | 0.0723 | **0.5378** | 0.5146 | 0.7587 | s / batch |
| **Per-Image Total Latency** | **37.30** | — | — | — | — | ms / image |
| **Per-Image Preprocessing** | **1.20** | — | — | — | — | ms / image |
| **Per-Image Forward Pass** | **36.11** | — | — | — | — | ms / image |

- **Model Loading Time:** `1.267 s`
- **Warmup Batch Time:** `0.708 s` (Prep: `0.024 s`, Forward: `0.683 s`)
- **Total Benchmark Wall Time (20 batches):** `11.938 s`
- **Throughput:** **26.8 images / second** (~1609 images / min)
- **Time Breakdown:** **3.2%** I/O & Preprocessing, **96.8%** Forward Pass
- **Peak Resident Set Size (RSS):** **876.8 MB**

---

## 2. Full Dataset Extrapolation (191,027 Frontal Images)

Extracting features across all **191,027** frontal training images requires **11,940** batches of size 16.

| Estimation Scenario | Total Seconds | Total Hours | Formatted Duration | Assumption / Context |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline Mean** | 7,126 | **1.98 h** | **1h 58m 45s** | Unweighted average of all 20 benchmark batches |
| **Median Batch** | 6,670 | **1.85 h** | **1h 51m** | Robust against occasional disk I/O spikes |
| **Optimistic (Min)** | 6,346 | **1.76 h** | ~1.8 hours | Fastest recorded batch (warm cache, ideal execution) |
| **Conservative (P95)** | 8,805 | **2.45 h** | ~2.5 hours | 95th percentile batch latency |
| **Conservative + Thermal** | 8,907 | **2.47 h** | **2h 28m** | +25% margin for fanless M1 CPU thermal throttling |

### Key Assumptions and Sources of Uncertainty:
1. **Fanless M1 Thermal Throttling:** The Apple M1 MacBook Air relies entirely on passive chassis cooling. Under sustained multi-hour all-core workloads, CPU core clock speeds typically drop from ~3.2 GHz peak to ~2.1-2.4 GHz to maintain junction temperatures under 95°C, adding an estimated 20-30% overhead.
2. **Disk I/O Random Access:** The benchmark read 320 consecutive images. Full extraction traverses 191,027 individual JPEG files distributed across >65,000 subdirectories. While APFS and Apple SSDs provide high random IOPS, cold filesystem metadata lookups may introduce minor latency variance.
3. **Memory Stability on 8 GB RAM:** Peak process memory remained stable at ~600-800 MB RSS. As long as features are streamed directly to disk in chunks rather than accumulated in RAM, memory exhaustion is completely avoided.

---

## 3. Storage & Cache Sizing Feasibility

- **Feature Array Shape:** `[191,027, 1024]`
- **Data Type:** `float32` (4 bytes per feature element)
- **Raw Feature Cache Size:** **746.20 MB** (0.729 GB)
- **Ground Truth Labels Size:** **0.91 MB** (5 labels × uint8)
- **Estimated Metadata & Headers:** **15.0 MB**
- **Total Cache File Size on Disk:** **0.744 GB** (~795 MB)
- **Available Disk Space:** **98.76 GB**
- **Safety Margin:** **132.7x** more disk space available than required
- **Status:** **FEASIBLE**

---

## 4. Strategic Feasibility Recommendation

**Recommendation: HIGHLY RECOMMENDED TO CACHE FEATURES IN CHUNKS**

Extracting DenseNet-121 features once across 191,027 images will take an estimated 1h 58m 45s (or ~2h 28m with thermal throttling). The resulting float32 cache requires only 0.744 GB of disk space (available: 98.76 GB, a 132.7x safety margin). Once cached, training a linear classification head (BCE or Soft-F1) will take mere seconds per epoch, enabling hyperparameter tuning and controlled experimentation without repeatedly re-running the 7M-parameter DenseNet backbone.

### Safe Execution Protocol for Future Extraction:
1. **Never load the full dataset into RAM.** Hold at most 1,000 to 5,000 image features in memory before flushing to disk in an HDF5 or Memory-Mapped array (`h5py` or `numpy.memmap`).
2. **Implement checkpointing every 5,000 samples.** If interrupted, the extraction can resume without recomputing from zero.
3. **Do not run full extraction without user sign-off.** As required by AGENTS.md, any run exceeding 30 minutes must be explicitly approved.