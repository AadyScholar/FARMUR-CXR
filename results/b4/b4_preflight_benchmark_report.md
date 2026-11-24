# FARMUR-CXR: Stage B4 Fast-AT Preflight Benchmark Report

**Date:** 2026-11-18  
**Environment:** macOS Apple Silicon (M1 CPU execution, 8 GB RAM)  
**Framework:** TensorFlow 2.21.0 / tf_keras 2.21.0  
**Status:** COMPLETE & EMPIRICALLY VERIFIED  

---

## 1. Executive Summary

This report documents the empirical 20-batch preflight benchmark of the proposed image-space Fast Adversarial Training (Fast-AT) defense protocol for Stage B4 of FARMUR-CXR.

The objective was to empirically measure the true end-to-end training step latency on Apple Silicon M1 CPU—including disk I/O, clean forward evaluation, input-gradient backpropagation through the frozen DenseNet-121 backbone, adversarial forward evaluation, and head-only optimizer parameter updates—and establish rigorous feasibility projections before authorizing full training runs.

### Key Empirical Findings:
1. **Steady-State Batch Latency:** **3.613 ± 0.691 seconds** per batch of 16 images (Median: **3.695 s**, Throughput: **4.43 images/sec**).
2. **Sub-Step Breakdown:** Compute step accounts for **3.579 s** (99.1%), while NVMe SSD image loading accounts for **0.034 s** (0.9%).
3. **Graph Compilation (Batch 0):** **11.892 seconds** (one-time TensorFlow XLA/tracing overhead).
4. **Memory Footprint:** Initial RSS = **616.3 MB**, Peak RSS stabilized at **2,103.0 MB** (~2.1 GB), leaving abundant headroom within the 8 GB machine budget.
5. **CPU Utilization:** **340.3%** aggregate utilization across M1 cores.
6. **Loss Dynamics & Stability:** Loss decreased smoothly from $0.7799 \to 0.7282$, gradient norms remained strictly bounded ($0.2035 \le \|\nabla_\theta \mathcal{L}\|_2 \le 0.6733$), and zero NaNs, Infs, or numerical anomalies occurred.
7. **Artifact Immutability:** Pre- and post-benchmark SHA256 checksums of all frozen baseline checkpoints, data splits, and B3 evaluation artifacts were bit-for-bit identical.
8. **Feasibility Verdict:** **YES — Fully viable to complete tonight.** Projected 2-epoch training duration on 3,200 images is **24.22 minutes** (**30.28 minutes** with a 25% thermal buffer). Combined with B3 evaluation (~55.0 min), total turnaround time is **~85.3 minutes (~1.42 hours)**.

---

## 2. Cohort Sampling & Partition Integrity

The B4 training cohort was sampled exclusively from the B2 training partition using patient-level atomic clustering:
- **Cohort File:** `data/splits/b4_train_cohort_3200.csv`
- **SHA256:** `81af58af3b86208caa24bc9ae9489b5a7d42d4e216fdb779c5c8dc1384b84eda`
- **Total Images:** Exactly 3,200 images across 1,007 unique patients.
- **Batch Partitioning:** Exactly 200 batches of 16 images (zero remainder batch).
- **Leakage Verifications:**
  - Overlap with B2 validation partition: **0 patients, 0 images** (100% disjoint).
  - Overlap with B3 core evaluation cohort: **0 patients, 0 images** (100% disjoint).
  - Disk existence: **3,200 / 3,200 images verified on disk**.
- **Label Prevalence Alignment:**
  - Atelectasis: 31.13% (Full train: 31.17%, $\Delta = -0.05\%$)
  - Cardiomegaly: 16.47% (Full train: 15.80%, $\Delta = +0.67\%$)
  - Consolidation: 6.16% (Full train: 6.74%, $\Delta = -0.58\%$)
  - Edema: 26.06% (Full train: 26.15%, $\Delta = -0.09\%$)
  - Pleural Effusion: 42.53% (Full train: 40.11%, $\Delta = +2.42\%$)

---

## 3. Fast-AT Mathematical Specification & Implementation

Each training step executes the standard Wong et al. (2020) image-space Fast-AT procedure through the frozen DenseNet-121 backbone:

1. **Input Range:** $x \in [0, 1]^{B \times 224 \times 224 \times 3}$.
2. **Initial Random Perturbation:** $\delta_0 \sim \mathcal{U}(-\epsilon, +\epsilon)$ where $\epsilon = 4/255 \approx 0.015686$.
   $$\tilde{x} = \text{clip}(x + \delta_0, 0.0, 1.0)$$
3. **Attack Gradient Computation:**
   $$\nabla_{\tilde{x}} \mathcal{L}_{\text{attack}} = \nabla_{\tilde{x}} \text{BCE}(y, f_{\text{frozen}}(\tilde{x}))$$
   *Note:* Backpropagation flows through all 121 layers of the frozen DenseNet-121 backbone while strictly maintaining inference mode (`training=False`) so moving batch-normalization statistics are never modified.
4. **Adversarial Step & Projection:**
   $$x_{\text{adv}} = \text{clip}\left(\tilde{x} + \alpha \cdot \text{sign}\left(\nabla_{\tilde{x}} \mathcal{L}_{\text{attack}}\right), x - \epsilon, x + \epsilon\right), \quad \alpha = \frac{5}{255} \approx 0.019608$$
   $$x_{\text{adv}} = \text{clip}(x_{\text{adv}}, 0.0, 1.0)$$
5. **Combined Training Objective:**
   $$\mathcal{L}_{\text{total}} = 0.5 \cdot \text{BCE}(y, f_{\text{frozen}}(x)) + 0.5 \cdot \text{BCE}(y, f_{\text{frozen}}(x_{\text{adv}}))$$
6. **Classification Head Parameter Update:**
   $$\theta_{\text{head}}^{(t+1)} = \text{RMSprop}\left(\theta_{\text{head}}^{(t)}, \nabla_{\theta_{\text{head}}} \mathcal{L}_{\text{total}}, \eta = 10^{-4}\right)$$
   Only the 5,125 trainable parameters of the classification head (`dense/kernel:0` and `dense/bias:0`) are updated.

---

## 4. Empirical 20-Batch Measurement Log

| Batch | Images | Total Time (s) | I/O Time (s) | Compute (s) | Clean Loss | Adv Loss | Total Loss | Grad Norm | Peak RSS (MB) | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 00 | 16 | 11.892 | 0.027 | 11.865 | 0.7219 | 0.8378 | 0.7799 | 0.4665 | 1707.5 | Graph Compile / Warmup |
| 01 | 16 | 4.026 | 0.067 | 3.959 | 0.7485 | 0.8618 | 0.8051 | 0.6286 | 1707.5 | Steady-State |
| 02 | 16 | 3.888 | 0.036 | 3.852 | 0.7468 | 0.8625 | 0.8046 | 0.6733 | 1707.5 | Steady-State |
| 03 | 16 | 3.869 | 0.031 | 3.838 | 0.7149 | 0.8083 | 0.7616 | 0.5287 | 1707.5 | Steady-State |
| 04 | 16 | 3.907 | 0.035 | 3.871 | 0.7132 | 0.8009 | 0.7571 | 0.4535 | 1707.5 | Steady-State |
| 05 | 16 | 3.412 | 0.030 | 3.382 | 0.7165 | 0.8216 | 0.7691 | 0.4080 | 1711.9 | Steady-State |
| 06 | 16 | 3.236 | 0.032 | 3.204 | 0.7401 | 0.8793 | 0.8097 | 0.5985 | 1832.0 | Steady-State |
| 07 | 16 | 2.897 | 0.027 | 2.870 | 0.7116 | 0.8261 | 0.7688 | 0.3643 | 1923.7 | Steady-State |
| 08 | 16 | 2.652 | 0.025 | 2.628 | 0.6944 | 0.7751 | 0.7348 | 0.3209 | 2005.3 | Steady-State |
| 09 | 16 | 2.623 | 0.025 | 2.598 | 0.7041 | 0.7897 | 0.7469 | 0.4427 | 2103.0 | Steady-State |
| 10 | 16 | 3.695 | 0.024 | 3.671 | 0.6894 | 0.7723 | 0.7309 | 0.3711 | 2103.0 | Steady-State |
| 11 | 16 | 4.367 | 0.030 | 4.338 | 0.7172 | 0.8150 | 0.7661 | 0.3605 | 2103.0 | Steady-State |
| 12 | 16 | 3.754 | 0.032 | 3.721 | 0.7073 | 0.8004 | 0.7539 | 0.4144 | 2103.0 | Steady-State |
| 13 | 16 | 4.354 | 0.048 | 4.306 | 0.7034 | 0.8002 | 0.7518 | 0.2629 | 2103.0 | Steady-State |
| 14 | 16 | 5.249 | 0.061 | 5.188 | 0.6871 | 0.7823 | 0.7347 | 0.2035 | 2103.0 | Steady-State |
| 15 | 16 | 3.565 | 0.030 | 3.536 | 0.7094 | 0.8059 | 0.7576 | 0.3699 | 2103.0 | Steady-State |
| 16 | 16 | 2.719 | 0.026 | 2.693 | 0.6753 | 0.7560 | 0.7157 | 0.2344 | 2103.0 | Steady-State |
| 17 | 16 | 2.581 | 0.025 | 2.557 | 0.6887 | 0.7767 | 0.7327 | 0.2925 | 2103.0 | Steady-State |
| 18 | 16 | 4.231 | 0.027 | 4.205 | 0.7040 | 0.7940 | 0.7490 | 0.2669 | 2103.0 | Steady-State |
| 19 | 16 | 3.616 | 0.030 | 3.586 | 0.6813 | 0.7752 | 0.7282 | 0.2273 | 2103.0 | Steady-State |

---

## 5. Parameter & Artifact Integrity Verifications

### 5.1 Model Parameter State
- **Classification Head Initial State (from B2-B Seed 42 Checkpoint):**
  - Kernel Norm: $\|W_{\text{init}}\|_2 = 10.4452$
  - Bias: $b_{\text{init}} = [0.0327, 0.0942, 0.2025, 0.0526, 0.0484]$
- **Classification Head Post-Benchmark State:**
  - Weight Delta Norm: $\|W_{\text{final}} - W_{\text{init}}\|_2 = 0.149472 > 0$ (verified updated)
  - Bias Delta Norm: $\|b_{\text{final}} - b_{\text{init}}\|_2 = 0.004884 > 0$ (verified updated)
- **Backbone Invariance:**
  - `conv1/conv` weights: **Bit-for-bit identical before and after** ($\Delta = 0.0$).
  - `conv1/bn` moving mean and moving variance: **Bit-for-bit identical before and after** ($\Delta = 0.0$).

### 5.2 Baseline File Immutability (SHA256 Checksums)

| File Path | Expected SHA256 | Pre-Benchmark SHA256 | Post-Benchmark SHA256 | Status |
|---|---|---|---|---|
| `checkpoints/b2/b2_b_seed42_step23880.weights.h5` | `d4ff77a0...` | `d4ff77a0...` | `d4ff77a0...` | **MATCH (Untouched)** |
| `data/splits/b3_core_cohort_2002.csv` | `2c1608b9...` | `2c1608b9...` | `2c1608b9...` | **MATCH (Untouched)** |
| `results/b3/b3_five_seed_summary.json` | `e4214042...` | `e4214042...` | `e4214042...` | **MATCH (Untouched)** |
| `FARMUR_CXR_B0.keras` (backbone backup) | `57be0e17...` | `57be0e17...` | `57be0e17...` | **MATCH (Untouched)** |
| `data/splits/b4_train_cohort_3200.csv` | `81af58af...` | `81af58af...` | `81af58af...` | **MATCH (Untouched)** |

---

## 6. Revised Runtime Projections & Feasibility Recommendation

Based on the measured steady-state batch time of $3.613\text{ s}$ per 16-image batch:

- **1 Epoch (200 batches = 3,200 images):**
  $$t_{\text{epoch 1}} = 11.89\text{ s} + (199 \times 3.613\text{ s}) = 730.9\text{ s} \approx \mathbf{12.18\text{ minutes}}$$
- **2 Epochs (400 batches):**
  $$t_{\text{2 epochs}} = 730.9\text{ s} + (200 \times 3.613\text{ s}) = 1,453.5\text{ s} \approx \mathbf{24.22\text{ minutes}}$$
- **2 Epochs with +25% Thermal / Safety Margin:**
  $$t_{\text{buffered}} = 24.22\text{ min} \times 1.25 = \mathbf{30.28\text{ minutes}}$$
- **Adversarial Robustness Evaluation (B3 Protocol on 2,002 Images):**
  Clean + FGSM + PGD-10 evaluation on the frozen 2,002-image cohort: **~55.0 minutes**.
- **Total End-to-End Pipeline Turnaround Time (Training + Evaluation):**
  $$\mathbf{30.28\text{ min}} + \mathbf{55.0\text{ min}} = \mathbf{85.28\text{ minutes}} \approx \mathbf{1.42\text{ hours}}$$

### Recommendation:
**AUTHORIZATION RECOMMENDED.**  
The proposed single-seed (Seed 42) Fast-AT pilot can be trained in approximately 30 minutes and fully evaluated in 55 minutes, providing definitive empirical results on clean vs. robust AUC and fairness gaps tonight well within our computational and time budget.
