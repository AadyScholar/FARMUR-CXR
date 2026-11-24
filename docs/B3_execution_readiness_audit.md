# FARMUR-CXR — Stage B3: Adversarial Robustness Execution Readiness Audit

**Document Status:** Complete, Audited & Methodologically Refined  
**Date:** 2026-11-18  
**Hardware Platform:** Apple Silicon M1 (MacBook Air, 8 GB Unified Memory, macOS Darwin)  
**Execution Environment:** Isolated Virtual Environment (`.venv`), Python 3.11.18, TensorFlow 2.21.0 / tf_keras 2.21.0  
**Target Architecture:** DenseNet-121 Backbone + Linear Classification Head (5 Findings)  
**Audited Baseline Checkpoints:** Stage B2-B (BCE with Logits, Seeds 42–46, Step 23,880)  
**Deliverable File:** `docs/B3_execution_readiness_audit.md`  

---

## Executive Summary

This technical readiness audit establishes the empirical computational costs and methodological framework for the Stage B3 adversarial robustness evaluation on the local Apple M1 environment. Following strict project honesty rules, every computational figure presented is either directly measured from an empirical 20-batch benchmark on local validation images or derived through explicitly stated mathematical extrapolation from those measurements.

### Key Audit Findings & Decisions
1. **Hardware Acceleration Status:** The local TensorFlow environment operates **exclusively on CPU** (`/physical_device:CPU:0`). The Apple Metal plugin (`tensorflow-metal`) is **not installed**. The prior design assumption of $\approx 45\text{ images/sec}$ had **no empirical basis** and is formally invalidated.
2. **Backpropagation Verification:** Full input-gradient backpropagation through all 429 layers of the DenseNet-121 backbone via `tf.GradientTape` is confirmed functional and numerically stable on CPU.
3. **Empirical Throughput (20-Batch Benchmark, Batch Size 16, $N=320$ Images):**
   - **Clean Forward Inference:** $29.21\text{ images/sec}$ ($34.23\text{ ms/image}$, $0.548\text{ s/batch}$).
   - **Single-Step FGSM ($\epsilon = 4/255$):** $5.66\text{ images/sec}$ ($176.75\text{ ms/image}$, $2.828\text{ s/batch}$).
   - **Iterative PGD-10 ($\epsilon = 4/255, \alpha = 1/255, 10\text{ steps}$):** $0.653\text{ images/sec}$ ($1,531.29\text{ ms/image}$, $24.501\text{ s/batch}$).
   - **Peak Resident Memory (RSS):** $2,161.34\text{ MB}$ ($\approx 2.16\text{ GB}$), safely below the 8 GB system ceiling.
4. **Computational Feasibility & Reconciled Workload ($N = 2,002$ Images):**
   - **One Seed (Seed 42):** Pure compute: $58.13\text{ min}$ (Clean: $1.14\text{ min}$, FGSM: $5.90\text{ min}$, PGD-10: $51.09\text{ min}$). With an estimated $+10\%$ operational overhead allowance: **$63.95\text{ min}$** ($\approx 1.07\text{ hr}$).
   - **Five Seeds (Seeds 42–46):** Pure compute: $290.67\text{ min}$ ($4.84\text{ hr}$). With $+10\%$ overhead: **$319.74\text{ min}$** ($\approx 5.33\text{ hr}$).
   - **Additional Workload for Seeds 43–46:** Pure compute: $232.53\text{ min}$ ($3.88\text{ hr}$). With $+10\%$ overhead: **$255.79\text{ min}$** ($\approx 4.26\text{ hr}$).
   - **Full Validation Split ($N = 28,872$):** Projected at **$61.40\text{ hours}$** ($\approx 2.56\text{ days}$) across 5 seeds with PGD-10. This is **computationally non-viable** and rejected.
5. **Threat Model & Scientific Framing:** $L_\infty$ digital perturbations are classified strictly as **mathematical adversarial stress tests** evaluating model sensitivity under worst-case bounded gradients, NOT automatically realistic clinical attacks. Theoretical concepts such as representation smoothness and Lipschitz regularity are qualitative hypotheses and have not been measured. Clinical imaging physics, workflow complexities, and lack of anatomical grounding firmly distinguish mathematical gradient noise from real clinical variations.
6. **Methodological Refinements:**
   - **PGD Initialisation:** Distinguishes deterministic zero-start iterative attacks (BIM/I-FGSM) from randomly initialised PGD (Madry et al.). Establishes a reproducible random-start protocol with perturbations pre-generated and frozen across all five seeds.
   - **Attack Strength Pilot Protocol:** Proposes an exploratory non-production pilot protocol comparing PGD-10 against PGD-20 and random restarts across loss, per-class sensitivity/specificity, transition matrices, and rank metrics. Acknowledges that a loss plateau alone does not establish attack strength.
   - **Threshold Leakage Prevention:** Designates $\tau = 0.5$ as the sole primary fixed threshold. Strictly forbids optimizing thresholds on the 2,002 evaluation images; any calibrated thresholds must be fit on a disjoint dataset and frozen prior to attack evaluation.
   - **Multi-Label Loss Dynamics:** Formulates directional diagnostic error generation (suppressing true positives to false negatives vs. elevating true negatives to false positives) and demonstrates why macro ROC-AUC and PR-AUC alone are insufficient to characterize attack impact.

---

## 1. Hardware and Framework Support Verification

### 1.1 Environment Inspection

A comprehensive runtime inspection of the active virtual environment (`.venv`) was conducted using `src/benchmark_adversarial_cpu.py`:

| Parameter | Observed Environment Value | Status / Impact |
| :--- | :--- | :--- |
| **Python Runtime** | 3.11.18 (main, Oct 25 2026) | Supported |
| **TensorFlow Version** | 2.21.0 | Supported |
| **tf_keras Version** | 2.21.0 | Supported |
| **Physical Devices** | `['/physical_device:CPU:0']` | **CPU Only** |
| **Apple Metal Backend** | `tensorflow-metal` **not found** (`ModuleNotFoundError`) | **GPU Acceleration Unavailable** |
| **Unified Memory** | 8.00 GB LPDDR4X | Hardware Ceiling |
| **Active Compute Engine** | Host M1 CPU (4 performance cores + 4 efficiency cores) | CPU bound |

### 1.2 Input-Gradient Backpropagation Verification

Adversarial generation requires differentiating the multi-label Binary Cross-Entropy loss $\mathcal{L}(f(x), y)$ with respect to the input image tensor $x \in \mathbb{R}^{B \times 224 \times 224 \times 3}$:

$$\nabla_x \mathcal{L}(f(x), y) = \frac{\partial \mathcal{L}}{\partial z} \cdot \frac{\partial z}{\partial h} \cdot \frac{\partial h}{\partial x}$$

where $h \in \mathbb{R}^{B \times 1024}$ is the global average pooled feature vector, and $z \in \mathbb{R}^{B \times 5}$ is the linear logit output.

**Verification Results:**
- Gradient tape execution with `tape.watch(x)` was verified using the complete frozen DenseNet-121 backbone (`FARMUR_CXR_B0.keras`) coupled with the trained linear classification head (`b2_b_seed42_step23880.weights.h5`).
- Input gradients were successfully computed back to $x$, yielding non-null tensors with shape $(B, 224, 224, 3)$.
- Gradients exhibited stable $L_2$ norms (mean $\|\nabla_x \mathcal{L}\|_2 \approx 0.0531$ on sample batches), confirming no gradient NaN propagation, underflow, or disconnection across graph layers.

### 1.3 Origin and Invalidation of the Prior 45 Images/Sec Assumption

The prior design document (`docs/B3_adversarial_robustness_design.md`) estimated throughput at $\approx 45\text{ images/sec}$. 
- **Origin:** That figure was an unverified theoretical extrapolation based on Apple Silicon Metal Performance Shaders (MPS) running lightweight PyTorch forward passes.
- **Empirical Reality:** The project's established stack uses TensorFlow 2.21.0. Because `tensorflow-metal` is not installed, TensorFlow operates purely on CPU. Furthermore, an adversarial PGD-10 evaluation requires **11 forward passes and 10 full backpropagation passes through DenseNet-121** per batch, rather than a single forward pass.
- **Verdict:** The 45 images/sec estimate had **no empirical basis** for adversarial evaluation and is formally invalidated.

### 1.4 Empirical 20-Batch Micro-Benchmark Results

To adhere strictly to the project rule (*"Time 20 training batches before choosing dataset size or epochs"* and *"Never invent, estimate, project, or expect a result"*), a dedicated micro-benchmark (`src/benchmark_adversarial_cpu.py`) was executed.

The benchmark loaded real CheXpert validation images directly from disk (`/Users/aady/Downloads/archive`), applied exact B0/B2 preprocessing ($224 \times 224$, RGB, nearest-neighbor, rescaled to $[0, 1]$), injected B2-B Seed 42 weights, executed 1 graph-compilation warmup batch, and timed **exactly 20 consecutive batches** (batch size 16, $N = 320$ images) across all three operational modes. Full telemetry was serialized to [`results/b3_benchmark_cpu.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b3_benchmark_cpu.json).

| Operational Metric | Clean Forward Inference | Single FGSM Step ($\epsilon = 4/255$) | PGD-10 Step ($\epsilon = 4/255, \alpha = 1/255$) |
| :--- | :---: | :---: | :---: |
| **Number of Batches Timed** | 20 | 20 | 20 |
| **Total Images Evaluated** | 320 | 320 | 320 |
| **Total Measured Time** | 10.95 s | 56.56 s | 490.01 s (8.17 min) |
| **Mean Batch Time ($\pm$ Std)** | $0.548 \pm 0.074\text{ s}$ | $2.828 \pm 0.272\text{ s}$ | $24.501 \pm 1.900\text{ s}$ |
| **Median Batch Time** | 0.511 s | 2.739 s | 24.656 s |
| **Min / Max Batch Time** | 0.493 s / 0.763 s | 2.586 s / 3.595 s | 21.502 s / 29.332 s |
| **Effective Throughput** | **29.21 images/sec** | **5.66 images/sec** | **0.653 images/sec** |
| **Mean Latency per Image** | **34.23 ms/image** | **176.75 ms/image** | **1,531.29 ms/image** (1.53 s) |
| **Peak Resident Set Size (RSS)** | 2,161.34 MB | 2,161.34 MB | 2,161.34 MB ($\approx 2.16\text{ GB}$) |

---

## 2. Reassessment of Computational Estimates & Workload Reconciliation

### 2.1 Measured vs. Extrapolated Distinction & Overhead Allowance

To maintain complete scientific honesty, we distinguish:
- **Directly Measured Throughput:** Empirical rates recorded during the 20-batch micro-benchmark on local M1 CPU ($29.21\text{ img/s}$ clean, $5.66\text{ img/s}$ FGSM, $0.653\text{ img/s}$ PGD-10).
- **Pure Algorithmic Compute Projections:** Extrapolations based strictly on pure model execution time:
  $$T_{\text{pure}} = \frac{N_{\text{images}} \times N_{\text{seeds}}}{\text{Throughput}_{\text{measured}}}$$
- **Operational Overhead Allowance (+10%):** In real evaluation pipelines, end-to-end execution incurs operational overhead not captured in isolated batch timing: disk I/O, PIL JPEG decoding, batching pipeline synchronization, checkpoint weight restoration between seeds, metric calculation (per-class ROC-AUC, PR-AUC, F1, demographic disparity gaps), Python garbage collection, and JSON/CSV serialization. To reflect practical execution time realistically, an estimated **$+10\%$ operational overhead allowance** is reported alongside pure compute projections. This allowance is explicitly identified as a projected operational buffer, not a measured constant.

### 2.2 Reconciled Workload for Proposed Cohort ($N = 2,002$ Images)

The table below details recalculated runtimes for the proposed 2,002-image core cohort across all three evaluation modes:

| Workload Scope | Evaluation Mode | Measured Throughput | Pure Compute Time (Seconds) | Pure Compute Time (Minutes) | Projected Runtime with +10% Overhead | Feasibility Classification |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **One Seed (Seed 42)** | Clean Forward | $29.21\text{ img/s}$ | 68.53 s | 1.14 min | **1.26 min** (75.39 s) | Fast / Immediate |
| **One Seed (Seed 42)** | FGSM ($\epsilon = 4/255$) | $5.66\text{ img/s}$ | 353.85 s | 5.90 min | **6.49 min** (389.23 s) | Fully Feasible |
| **One Seed (Seed 42)** | PGD-10 ($\epsilon = 4/255$) | $0.653\text{ img/s}$ | 3,065.64 s | 51.09 min | **56.20 min** (0.94 hr) | **Feasible (Phase 1 Gate Check)** |
| **One Seed (Seed 42)** | **All 3 Modes Combined** | — | **3,488.02 s** | **58.13 min** | **63.95 min** (**1.07 hr**) | **Phase 1 Total Budget** |
| | | | | | | |
| **Five Seeds (42–46)** | Clean Forward | $29.21\text{ img/s}$ | 342.67 s | 5.71 min | **6.28 min** (376.94 s) | Fully Feasible |
| **Five Seeds (42–46)** | FGSM ($\epsilon = 4/255$) | $5.66\text{ img/s}$ | 1,769.23 s | 29.49 min | **32.44 min** (1,946.15 s) | Fully Feasible |
| **Five Seeds (42–46)** | PGD-10 ($\epsilon = 4/255$) | $0.653\text{ img/s}$ | 15,328.22 s | 255.47 min | **281.02 min** (4.68 hr) | **Staged Execution Feasible** |
| **Five Seeds (42–46)** | **All 3 Modes Combined** | — | **17,440.12 s** | **290.67 min** | **319.74 min** (**5.33 hr**) | **Complete B3 Baseline Budget** |
| | | | | | | |
| **Additional Workload**<br>*(Seeds 43–46 after 42)* | Clean Forward | $29.21\text{ img/s}$ | 274.14 s | 4.57 min | **5.03 min** (301.55 s) | Fully Feasible |
| **Additional Workload**<br>*(Seeds 43–46 after 42)* | FGSM ($\epsilon = 4/255$) | $5.66\text{ img/s}$ | 1,415.38 s | 23.59 min | **25.95 min** (1,556.92 s) | Fully Feasible |
| **Additional Workload**<br>*(Seeds 43–46 after 42)* | PGD-10 ($\epsilon = 4/255$) | $0.653\text{ img/s}$ | 12,262.57 s | 204.38 min | **224.81 min** (3.75 hr) | Staged Sequential Batches |
| **Additional Workload**<br>*(Seeds 43–46 after 42)* | **All 3 Modes Combined** | — | **13,952.10 s** | **232.53 min** | **255.79 min** (**4.26 hr**) | **Phase 2 Execution Budget** |

### 2.3 Comparison with Full Validation Split ($N = 28,872$)

For completeness, extrapolating these throughputs to the entire internal validation set ($N = 28,872$ images) illustrates why a full-cohort evaluation is intractable on local hardware:

- **1 Seed, Full Validation, PGD-10:** $44,211.4\text{ s} = 736.86\text{ min} = \mathbf{12.28\text{ hours}}$ pure compute ($\approx 13.5\text{ hours}$ with overhead).
- **5 Seeds, Full Validation, PGD-10:** $221,057.1\text{ s} = 3,684.28\text{ min} = \mathbf{61.40\text{ hours}}$ ($\approx 2.56\text{ continuous days}$ of 100% CPU load).

**Conclusion:** Full-validation PGD-10 evaluation across 5 seeds is **computationally non-viable**, creates unacceptable thermal throttling risks on the fanless M1 Air, and violates project operational constraints. In contrast, the 2,002-image core cohort provides a rigorous, tractable evaluation completing Phase 1 in $\approx 1.07\text{ hours}$ and the remaining Phase 2 in $\approx 4.26\text{ hours}$.

---

## 3. Threat Model Refinement & Methodological Caveats

### 3.1 Digital $L_\infty$ Perturbations as Mathematical Adversarial Stress Tests

In medical imaging, $L_\infty$-bounded digital perturbations:

$$x_{\text{adv}} = x + \delta, \quad \|\delta\|_\infty \le \epsilon$$

are **not automatically realistic clinical attacks**. They represent **mathematical adversarial stress tests** designed to probe the empirical worst-case gradient sensitivity and score stability of the classifier within an $L_\infty$ ball. 

> [!NOTE]
> Theoretical concepts such as representation manifold smoothness, decision boundary margins, and local Lipschitz regularity are qualitative hypotheses and mathematical constructs used in the literature. They have **not been directly measured or calculated** in this audit. The adversarial evaluation directly quantifies empirical loss increase, score degradation, and prediction transition rates under bounded gradient ascent, rather than measuring intrinsic geometric invariants.

### 3.2 Limitations of Arbitrary Gradient-Generated Pixel Noise in Clinical Radiology

1. **Physical Acquisition Physics Disconnect:**
   - X-ray images are formed by physical photon interactions: X-ray tube emission, differential tissue attenuation (photoelectric absorption and Compton scattering), antiscatter grid transmission, and digital detector scintillator absorption.
   - Real radiographic image noise arises from physical phenomena: Poisson quantum mottle, electronic detector noise, patient motion blur, and scattered radiation.
   - Physical imaging hardware cannot physically synthesize backpropagated adversarial gradient vectors $\text{sign}(\nabla_x \mathcal{L})$. No physical alteration of an X-ray scanner, patient positioning, or collimation can produce high-frequency, pixel-level gradient-aligned perturbations.
2. **Violation of Anatomical and Semantic Boundaries:**
   - Gradient ascent treats pixel arrays as unconstrained Euclidean spaces. It perturbs background air, collimator borders, rib cortical margins, and soft-tissue interfaces indiscriminately.
   - An imperceptible digital perturbation that flips a diagnosis of "Consolidation" to negative does not represent a physical pathology vanishing; it demonstrates that the classifier relies on non-robust, high-frequency spatial features rather than genuine anatomical opacities.
3. **End-to-End Clinical Workflow Vulnerabilities & Security Controls:**
   - Enterprise security controls, user access controls, and encrypted network protocols reduce certain unauthorized access risks in modern hospital environments.
   - However, such controls **cannot guarantee end-to-end image integrity** across complex clinical pipelines. Imaging workflows routinely span multiple modality consoles, edge acquisition workstations, intermediate viewing workstations, outside-institution media imports (CDs, DVDs, USB drives), third-party AI orchestration platforms, and cloud gateways. Furthermore, internal hospital local area networks frequently rely on unencrypted legacy DICOM protocols (DIMSE over raw TCP) that lack built-in payload signing or encryption, creating opportunities for software vulnerabilities or network interception.
   - Nevertheless, the fundamental reason that arbitrary gradient-generated perturbations are not automatically realistic clinical attacks is that generating them requires an adversary to compute or approximate exact model gradients through the clinical pipeline and inject high-frequency noise that evades radiologist visual scrutiny.
   - Therefore, $L_\infty$ perturbations are evaluated not as an everyday clinical cyber-threat, but as a rigorous mathematical benchmark probing whether small worst-case perturbations degrade diagnostic accuracy or amplify demographic disparities.

### 3.3 Worst-Case Sensitivity vs. General Stability

- **Worst-Case Sensitivity (Adversarial):** Probes the minimum perturbation $\delta$ required to cross a decision boundary within an $L_\infty$ ball. It identifies representation brittleness and catastrophic decision flipping under adversarial alignment.
- **General Stability (Clinical Corruptions):** Probes classifier invariance under isotropic, non-adversarial, realistic distribution shifts.
- **Strict Separation:** Common corruptions (Gaussian blur, contrast adjustment, simulated quantum mottle, affine patient rotation) must be kept **conceptually and methodologically distinct** from adversarial attacks. Conflating them confuses worst-case boundary geometry with realistic sensor degradation.

---

## 4. Cohort Selection & Methodological Audit of the Attack Plan

### 4.1 Core Cohort Selection Protocol Verification ($N = 2,002$ Images, 660 Patients)

The core cohort selection protocol was audited against the active CheXpert internal validation set (`data/splits/b2_train_val_split.csv`). The five core design questions are addressed below:

1. **Why the Final Count is 2,002 Rather Than Exactly 2,000:**
   - In CheXpert, patients have variable numbers of frontal images (ranging from 1 to 68 images per patient, mean $2.98$).
   - To maintain strict atomic patient clustering (never splitting a patient's study across splits), entire patient clusters are sampled. When the 659th patient was selected, the running total was 1,999 images. The 660th patient had exactly 3 frontal radiographs, bringing the accumulated total to 2,002 images.
   - Forcing the count to exactly 2,000 would require arbitrarily discarding 2 valid radiographs from the 660th patient, which would fragment that patient's clinical study and violate the core clustering invariant.
2. **Inclusion of All Frontal Images:**
   - **Yes.** 100% of all frontal radiographs belonging to every selected patient in the validation split are included. No frontal images of any selected patient are dropped or omitted.
3. **Selection Independence:**
   - **Yes.** Patient selection is performed strictly on ground truth labels and demographic metadata from the validation split. It is completely blind to, unconditioned on, and independent of model predictions, weights, classification loss values, or attack outcomes.
4. **Cohort Identity Across Checkpoints:**
   - **Yes.** The exact same set of 2,002 images (in identical mini-batch ordering) will be used to evaluate all five B2-B checkpoints (Seeds 42, 43, 44, 45, and 46).
5. **Patient Grouping & Zero Leakage:**
   - **Yes.** All patient identifiers remain strictly grouped. Zero patient overlap exists between the core cohort and the remaining validation pool, and zero overlap exists with the training split.

#### Empirical Stratification Verification ($N = 2,002$ Images, 660 Patients)

The protocol was simulated using a deterministic random seed (`seed = 42`):

| Target Finding / Attribute | Full Validation ($N = 28,872$) | Core Cohort ($N = 2,002$) | Absolute Difference | Relative Alignment |
| :--- | :---: | :---: | :---: | :---: |
| **Atelectasis** | 31.29% | 30.07% | $-1.22\%$ | High |
| **Cardiomegaly** | 15.47% | 13.39% | $-2.08\%$ | High |
| **Consolidation** | 7.12% | 6.04% | $-1.08\%$ | High |
| **Edema** | 25.19% | 26.87% | $+1.68\%$ | High |
| **Pleural Effusion** | 41.05% | 37.56% | $-3.49\%$ | High |
| **Sex: Male** | 59.14% | 56.24% | $-2.90\%$ | High |
| **Sex: Female** | 40.86% | 43.76% | $+2.90\%$ | High |
| **Age: $< 40$** | 14.82% | 16.73% | $+1.91\%$ | High |
| **Age: $41 - 60$** | 31.55% | 28.52% | $-3.03\%$ | High |
| **Age: $61 - 75$** | 31.05% | 37.36% | $+6.31\%$ | Moderate |
| **Age: $> 75$** | 22.57% | 17.38% | $-5.19\%$ | Moderate |

---

### 4.2 PGD Initialisation: Zero-Start vs. Random-Start PGD

#### Conceptual Distinction
- **Zero-Start Iterative Attack ($x^{(0)} = x$):** Historically known as the Basic Iterative Method (BIM) or Iterative FGSM (I-FGSM) (Kurakin et al., 2016). It begins deterministically at the unperturbed clean image $x$. While simple and reproducible, it explores only a single trajectory from the origin. If the local loss landscape around $x$ contains zero-gradient plateaus (e.g. saturation) or shallow local maxima, a zero-start attack can prematurely stall.
- **Randomly Initialised PGD (Madry et al., 2018):** Standard PGD explicitly samples an initial point uniformly at random within the $L_\infty$ ball: $x^{(0)} \sim x + \mathcal{U}(-\epsilon, +\epsilon)$ (clipped to $[0, 1]$). This non-zero random displacement acts as a stochastic restart that breaks symmetry, escapes shallow local traps or non-smoothness around $x$, and generally discovers higher-loss adversarial perturbations.
- **Audited Stance:** Describing a zero-start iterative attack as equivalent to standard PGD is mathematically imprecise. True PGD uses random initialisation.

#### Reproducible Random-Start PGD-10 Specification for Stage B3
To preserve the exploratory strength of Madry PGD while guaranteeing bit-level scientific reproducibility across model checkpoints, the following protocol is specified:

1. **Initialisation Distribution:**
   $$x^{(0)} = \text{clip}(x + \delta_0, 0.0, 1.0), \quad \delta_0 \sim \mathcal{U}(-\epsilon, +\epsilon)^{H \times W \times C}$$
   where $\epsilon = 4/255 \approx 0.01568627$.
2. **Random Seed & Noise Persistence Policy:**
   - The initial random perturbation $\delta_0^{(i)}$ for each image $i \in \{0, \dots, 2001\}$ in the core cohort will be deterministically generated using a fixed PRNG seed (`seed = 42`).
   - These initial perturbations will be **pre-generated and frozen** (or computed via a deterministic PRNG keyed by sample index `42000 + i`).
   - **Cross-Checkpoint Invariance:** All five B2-B model checkpoints (Seeds 42–46) will receive the **exact same initial starting perturbation $x^{(0)}$** for every image. Consequently, any observed divergence in attack trajectories or robust AUCs between checkpoints reflects genuine differences in model representations, rather than initialisation noise variance.
3. **Step Size ($\alpha$):**
   $$\alpha = 1/255 \approx 0.00392157$$
   Over $K = 10$ steps, the total potential travel distance is $10 \alpha = 10/255$, which exceeds the ball diameter $2\epsilon = 8/255$, ensuring the optimizer can traverse the entire perturbation ball from any random start.
4. **Number of Iterations:**
   $$K = 10 \text{ steps}$$
5. **Projection After Each Step:**
   For each step $t \in \{0, \dots, K-1\}$:
   $$x^{(t+1)} = \Pi_{x, \epsilon}\left( \text{clip}(x^{(t)} + \alpha \cdot \text{sign}(\nabla_{x^{(t)}} \mathcal{L}(f(x^{(t)}), y)), 0.0, 1.0) \right)$$
   where $\Pi_{x, \epsilon}(z) = \text{clip}(z, x - \epsilon, x + \epsilon)$.
6. **Valid Pixel Domain:**
   Clipped to $[0.0, 1.0]$ after the random start and after each gradient projection step.

---

### 4.3 Proposed Pilot Protocol for Attack Strength Validation

To assess whether PGD-10 is sufficiently strong or prematurely truncated on this architecture, the following non-production validation pilot protocol is designed.

> [!IMPORTANT]
> This is a proposed exploratory protocol only. It is **NOT** to be executed prior to explicit user review and approval. Small sample differences on this pilot ($N=160$) must not be interpreted as statistically conclusive.

#### Pilot Configuration
- **Cohort Subset:** An exploratory pilot cohort of 160 validation images (10 batches of 16 images) drawn from the core cohort.
- **Evaluated Checkpoint:** B2-B Seed 42 checkpoint (`b2_b_seed42_step23880.weights.h5`).
- **Configurations Compared:**
  1. **PGD-10 (Standard Baseline):** 10 steps, $\alpha = 1/255$, 1 random start. (Estimated runtime: $\approx 3.9\text{ min}$).
  2. **PGD-20 (Increased Iteration Budget):** 20 steps, $\alpha = 0.5/255$, 1 random start. (Estimated runtime: $\approx 7.8\text{ min}$).
  3. **PGD-10 with 2 Restarts (PGD-10-2R):** Two independent random restarts ($x^{(0)}_1, x^{(0)}_2$), running 10 steps each, taking the perturbation that achieves the maximum loss: $\max_{r \in \{1, 2\}} \mathcal{L}(f(x_{\text{adv}}^{(r)}), y)$. (Estimated runtime: $\approx 7.8\text{ min}$).

#### Multi-Faceted Evaluation Criteria
> [!WARNING]
> A plateau in adversarial loss does **NOT** by itself establish attack sufficiency. Loss can plateau due to vanishing gradients, sigmoid tail saturation, or trapping in suboptimal local basins. Sufficiency must be cross-evaluated across multiple operational dimensions.

The pilot will compare PGD-10 against PGD-20 and PGD-10-2R across:
1. **Adversarial Multi-Label BCE Loss:** Distribution, mean, and 95th percentile across images.
2. **Per-Class Sensitivity and Specificity:** Measured at the primary frozen threshold ($\tau = 0.5$).
3. **Directional Transition Counts:** False-negative generation (Clean TP $\to$ Adv FN) and false-positive generation (Clean TN $\to$ Adv FP).
4. **Per-Class and Macro Rank Metrics:** ROC-AUC and Average Precision (PR-AUC).
5. **Prediction Flip Frequencies:** Total number of binary prediction changes at the frozen $\tau = 0.5$ threshold.

#### Diagnostic Interpretation
- **Evidence of PGD-10 Underestimation (Iterative Insufficiency):**
  - If PGD-20 or PGD-10-2R produces substantially higher adversarial loss ($>15\%$ increase) accompanied by substantial drops in operating sensitivity or specificity ($>5\%$ additional degradation at $\tau = 0.5$) and noticeably lower rank metrics.
  - If step-wise loss trajectories $\mathcal{L}(x^{(t)})$ continue climbing steeply across steps 8–10 without diminishing slope.
- **Evidence of PGD-10 Practical Sufficiency:**
  - If PGD-20 and PGD-10-2R yield closely matching adversarial loss distributions, nearly identical sensitivity/specificity degradation at $\tau = 0.5$, and negligible rank metric divergence ($|\Delta \text{AUC}| < 0.01$).
  - In that case, PGD-10 is confirmed as an adequate and computationally viable surrogate for 5-seed baseline evaluation.

---

### 4.4 Multi-Label Objective Dynamics, Thresholding & Telemetry

#### Mathematical Dynamics of Multi-Label BCE Maximisation
The adversarial attack maximizes the mean multi-label Binary Cross-Entropy with logits loss:

$$\mathcal{L}(f(x_{\text{adv}}), y) = \frac{1}{C} \sum_{c=1}^C \left[ -y_c \log \sigma(z_c) - (1 - y_c) \log (1 - \sigma(z_c)) \right]$$

The gradient of the loss with respect to logit $z_c$ is:

$$\frac{\partial \mathcal{L}}{\partial z_c} = \frac{1}{C} (\sigma(z_c) - y_c)$$

and backpropagates to the input image as:

$$\nabla_x \mathcal{L} = \frac{1}{C} \sum_{c=1}^C (\sigma(z_c) - y_c) \nabla_x z_c$$

This formulation creates distinct, simultaneous attack vectors depending on the true label $y_c$:

1. **Attacking True-Positive Labels ($y_c = 1$):**
   - Since $\sigma(z_c) \le 1$, the error term $(\sigma(z_c) - 1)$ is strictly negative (or zero if $\sigma(z_c) = 1$).
   - Maximizing loss drives logit $z_c \to -\infty$, pushing probability $\sigma(z_c) \to 0$.
   - **Diagnostic Consequence:** The attack suppresses positive radiographic features (e.g. vascular congestion, cardiomegaly opacities), inducing **False Negatives** (missed diagnoses).
2. **Attacking True-Negative Labels ($y_c = 0$):**
   - Since $\sigma(z_c) \ge 0$, the error term $(\sigma(z_c) - 0)$ is strictly positive (or zero if $\sigma(z_c) = 0$).
   - Maximizing loss drives logit $z_c \to +\infty$, pushing probability $\sigma(z_c) \to 1$.
   - **Diagnostic Consequence:** The attack synthesizes pseudo-opacities from background noise, inducing **False Positives** (hallucinated diagnoses).
3. **Combined Multi-Label Gradient Field:**
   Because each image contains a combination of positive findings (average $\approx 1.2$ per image) and negative findings (average $\approx 3.8$ per image), the gradient vector $\nabla_x \mathcal{L}$ is a linear combination of opposing forces. Classes with larger prediction errors $|\sigma(z_c) - y_c|$ contribute larger gradient weights, naturally prioritizing classes where the model is most uncertain or vulnerable.

#### Threshold Selection & Strict Data Leakage Prevention
> [!IMPORTANT]
> **Threshold Leakage Rule:** Operating decision thresholds must **NEVER** be fit, tuned, or optimized on the same 2,002 images used to evaluate and report adversarial robustness. Optimizing thresholds on evaluation data introduces circular reasoning, optimistic bias, and invalidates statistical independence.

- **Primary Fixed Threshold ($\tau = 0.5$):** Standard uncalibrated threshold $\tau = 0.5$ is the **sole primary operating threshold** for all formal thresholded metrics (confusion matrices, sensitivity, specificity, false negative rates, false positive rates, and prediction flip matrices).
- **Separation of Calibration Data:** If any class-specific optimal thresholds (e.g. F1-optimal $\tau_c^*$) are to be evaluated, they must be fit on a **completely disjoint calibration partition** (drawn from the remaining internal validation pool outside the 2,002 core cohort) and **frozen prior to running any adversarial evaluation**.
- **Labeling of Exploratory Thresholds:** If no separate calibration dataset is evaluated, $\tau = 0.5$ remains the sole benchmark threshold, and any post-hoc score threshold sweeps or alternative cutoffs must be explicitly designated and labeled as **exploratory secondary analysis**.

#### Directional Error Reporting Beyond Aggregate AUC
Reporting macro ROC-AUC and Average Precision (PR-AUC) alone is **insufficient** to describe adversarial impact for two fundamental reasons:
- **Rank Preservation Under Uniform Logit Shift:** ROC-AUC and PR-AUC evaluate pairwise ranking order across the entire prediction range. If an attack induces a uniform downward shift on all logits ($z_c \to z_c - 3.0$), positive cases may still remain ranked above negative cases, leaving ROC-AUC largely intact even though clinical sensitivity at a fixed threshold (e.g. $\tau = 0.5$) collapses from $85\%$ to $5\%$.
- **Class Imbalance Asymmetry:** Pathologies in CheXpert have low positive prevalences (e.g. Consolidation is 7.1% positive, 92.9% negative). A surge in false positives severely degrades clinical specificity and positive predictive value without causing an equivalent drop in macro ROC-AUC.

**Mandated Operational Telemetry:**
Alongside clean and robust ROC-AUC and PR-AUC, the evaluation must report:
1. **Directional Transition Matrix (Clean $\to$ Adversarial at Primary $\tau = 0.5$):**
   - Clean True Positive $\to$ Adversarial False Negative (Sensitivity Loss).
   - Clean True Negative $\to$ Adversarial False Positive (Specificity Loss).
2. **Thresholded Diagnostic Operating Metrics (at Primary $\tau = 0.5$):**
   - Sensitivity (Recall / TPR) degradation: $\Delta \text{TPR} = \text{TPR}_{\text{clean}} - \text{TPR}_{\text{adv}}$.
   - Specificity (TNR) degradation: $\Delta \text{TNR} = \text{TNR}_{\text{clean}} - \text{TNR}_{\text{adv}}$.
   - False Negative Rate (FNR) and False Positive Rate (FPR) increases.
3. **Decoupled Telemetry:** Clean and adversarial metrics must be logged in separate fields, reporting both absolute degradation ($\Delta \text{AUC} = \text{Clean AUC} - \text{Robust AUC}$) and relative degradation per class and per demographic subgroup.

---

### 4.5 Staged Execution Strategy: Seed 42 vs. All 5 Seeds

| Evaluation Strategy | Computational Cost (PGD-10 + Overhead) | Statistical Strength | Operational Risk | Recommendation |
| :--- | :---: | :--- | :--- | :---: |
| **Seed 42 Alone** | 56.20 min (63.95 min all modes) | Establishes single-checkpoint point estimate; lacks confidence interval over weight initializations. | Minimal; completes in $\approx 1\text{ hour}$. | **Phase 1 Gate Check** |
| **All 5 Seeds (42–46)** | 281.02 min (319.74 min all modes) | Measures seed-level variance across robust AUC and fairness gaps; matches B2 comparative standard. | Moderate; requires $\approx 5.3\text{ hours}$ sequential execution. | **Phase 2 Complete Baseline** |

**Audited Recommendation:**
1. **Stage B3-1 (Initial Gate Check):** Evaluate **Seed 42 only** on the 2,002-image core cohort across Clean, FGSM, and reproducible random-start PGD-10 ($\approx 64\text{ minutes}$ with overhead). Verify absence of gradient vanishing, verify loss ascent, and confirm demographic gap telemetry.
2. **Stage B3-2 (Multi-Seed Baseline):** Once Seed 42 execution is verified and approved, execute Seeds 43–46 sequentially on the same fixed core cohort ($\approx 4.26\text{ hours}$ remaining workload with overhead). This yields the full 5-seed mean $\pm$ standard error for robust AUC and fairness gaps.

---

## 5. Explicit Technical Recommendations & Decision Matrix

```mermaid
flowchart TD
    A["Methodological Readiness Audit Approved"] --> B{"Approve Core Cohort Protocol (N=2,002)?"}
    B -- No --> C["Full Val (61.4 hr) Rejected as Non-Viable"]
    B -- Yes --> D["Freeze data/splits/b3_core_cohort_2000.csv"]
    D --> E["Phase 1: Seed 42 Evaluation (~1.07 hr with overhead)"]
    E --> F{"Audit Seed 42 Telemetry & PGD-10 Convergence"}
    F -- Approved --> G["Phase 2: Seeds 43-46 Evaluation (~4.26 hr with overhead)"]
    G --> H["Publish Audited B3 Robustness Baseline Report"]
```

### Final Protocol Summary

1. **FGSM Implementation:**
   - Single-step attack: $x_{\text{adv}} = \text{clip}(x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}(f(x), y)), 0.0, 1.0)$.
   - Perturbation budget: $\epsilon = 4/255$.
   - Evaluated on all 2,002 images across all 5 seeds.
2. **PGD-10 Implementation:**
   - $K = 10$ steps, step size $\alpha = 1/255$, budget $\epsilon = 4/255$.
   - Reproducible random initialisation: $x^{(0)} = \text{clip}(x + \delta_0, 0.0, 1.0)$ with $\delta_0 \sim \mathcal{U}(-\epsilon, +\epsilon)$ pre-generated with fixed `seed = 42` and frozen identically across all 5 seeds.
   - Projection $\Pi_{x, \epsilon}$ and $[0, 1]$ clipping after every step.
3. **Stronger-Attack Pilot Protocol:**
   - Exploratory 160-image non-production pilot comparing PGD-10 against PGD-20 and PGD-10-2R across loss, sensitivity/specificity, transition counts, and rank metrics on Seed 42 to verify convergence before multi-seed execution.
4. **Threshold Selection & Data Leakage Prevention:**
   - $\tau = 0.5$ is the primary fixed threshold for all formal thresholded metrics.
   - Thresholds are strictly never tuned on the 2,002 evaluation images. Any calibrated thresholds must be selected on disjoint data and frozen prior to attack evaluation.
5. **Five-Seed Comparability:**
   - Evaluates identical 2,002 images in identical mini-batch sequence across Seeds 42–46.
   - Matched initial perturbations $\delta_0$ ensure cross-seed differences reflect model representation properties rather than initialisation noise.
6. **Per-Class and Subgroup Reporting:**
   - Separately logs clean and robust ROC-AUC, PR-AUC, Sensitivity (TPR), Specificity (TNR), and directional transition matrices (TP $\to$ FN, TN $\to$ FP) at primary threshold $\tau = 0.5$.
   - Evaluates demographic disparity gaps across Sex (Male, Female) and Age ($<40, 41-60, 61-75, >75$).

### Pre-Flight Decision Checklist

1. **Hardware Confirmation:** Acknowledge that Stage B3 will execute on M1 CPU without GPU acceleration, operating at $\approx 0.65\text{ images/sec}$ for PGD-10.
2. **Cohort Selection Approval:** Approve generating and freezing `data/splits/b3_core_cohort_2000.csv` containing the exact 2,002 patient-clustered validation images (660 atomic patient clusters).
3. **Execution Approval:** Approve launching Phase 1 (Seed 42 on the 2,002-image core cohort across Clean, FGSM, and reproducible random-start PGD-10, estimated runtime $\approx 64\text{ minutes}$ with overhead) under `caffeinate`.

---

*End of Methodological Audit. Awaiting user review and explicit approval before implementing any evaluation code or generating the cohort file.*
