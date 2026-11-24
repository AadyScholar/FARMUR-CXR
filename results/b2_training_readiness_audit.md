# FARMUR-CXR: Stage B2 Training Readiness Audit Report
**Academic B.Tech Minor Project: Fairness-Aware & Adversarially Robust Chest X-ray Classification**  
*Document Version:* 1.0 (Comprehensive Pre-Training Audit)  
*Date:* November 17, 2026  
*Status:* READ-ONLY AUDIT COMPLETE — AWAITING EXPLICIT APPROVAL BEFORE TRAINING  
*Audit Target:* Stage B2 Controlled Loss-Function Experiment (B2-A Macro Soft-F1 vs. B2-B Binary Cross-Entropy)  
*Execution Environment:* Apple MacBook Air M1 (8 GB Unified Memory, macOS, CPU Backend)  

---

## Executive Summary & Readiness Verdict

This document presents the formal **Training Readiness Audit** for Stage B2 of the FARMUR-CXR project. The primary scientific objective of Stage B2 is to conduct a strictly controlled empirical comparison between:
1. **Arm B2-A:** The baseline loss function from B0 — **Macro Soft-F1 Loss** (continuous probability formulation with $\epsilon = 10^{-16}$).
2. **Arm B2-B:** The standard benchmark loss function — **Numerically Stable Binary Cross-Entropy (BCE) with Logits**.

The central research question is:
> *Can replacing the macro Soft-F1 loss with standard binary cross-entropy resolve the output probability saturation ($\hat{y} = 1.000000$) and pathological logit inversion ($AUC \approx 0.32 - 0.36$) observed in the B0/B1/B1-R baseline, while maintaining identical features, architecture, initialization, optimizer settings, and training step budget?*

### Audit Verdict: **READY FOR TRAINING (PENDING OPERATOR APPROVAL)**

- **Feature Cache Integrity:** The frozen DenseNet-121 feature cache (`data/features/b2_densenet121_features.h5`, 782.45 MB) is 100% complete across all 191,027 frontal images and has passed all 15 independent mathematical, structural, and cryptographic verification checks.
- **Data Partitioning:** The patient-level split (162,155 train / 28,872 internal validation) is strictly disjoint ($0$ overlapping patients out of 64,534).
- **Experimental Parity:** Arms B2-A and B2-B are mathematically controlled across every dimension (data rows, labels, weights dimension, optimizer hyperparameters, batch size, epoch budget, and random seeds), isolating the objective formulation as the single independent variable.
- **Strict Read-Only Enforcement:** No training, fine-tuning, threshold optimization, or model checkpoint creation has been executed during this audit.

---

## 1. Provenance, Checksum Verification & Cryptographic Lineage

All source model weights, split definitions, raw datasets, and pre-computed representations were verified against approved cryptographic SHA256 checksums:

| Component | Physical Path | File Size | Verified SHA256 Checksum | Verification Status |
| :--- | :--- | :---: | :--- | :---: |
| **B0 Keras Checkpoint** | `FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras` | 29,340,912 B | `57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b` | **VERIFIED (Bit-Identical)** |
| **B0 Weights Backup** | `FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.weights.h5` | 29,111,664 B | `231b0847bfab7357abecbbe69cff9c3f7bf6efdb949f9499d15864df2f82844f` | **VERIFIED (Bit-Identical)** |
| **Source Dataset CSV** | `/Users/aady/Downloads/archive/train.csv` | ~44 MB | `b4bcd3d7942de23349bbe922a2389185d639cb06a24e700efb4980caae80b8e8` | **VERIFIED (Bit-Identical)** |
| **Split Table CSV** | `data/splits/b2_train_val_split.csv` | ~19 MB | `ba45dffe53813f0c9e572b67b09e167405be0cae619629cc97eea20bb516c112` | **VERIFIED (Bit-Identical)** |
| **Split Manifest JSON** | `data/splits/b2_patient_split_manifest.json` | 1,623 B | `048f08c63228f000092c58d0f0e74e3774291bd1ec43c3ed79920d2da0c64a83` | **VERIFIED (Bit-Identical)** |
| **Feature Cache HDF5** | `data/features/b2_densenet121_features.h5` | 820,447,232 B | *77/77 chunk checksums verified in manifest* | **VERIFIED (Bit-Identical)** |
| **Cache Manifest JSON** | `data/features/b2_feature_cache_manifest.json` | 28,735 B | `status: "complete"`, 191,027 samples committed | **VERIFIED (Bit-Identical)** |

---

## 2. Investigation of Non-Zero Exit Codes (Steps 570 and 588)

During the Stage B2 execution trajectory, two command invocations exited with code 1. A thorough forensic audit confirms that neither incident represented a system failure or data corruption:

### A. Step 570: Process Check (`ps aux | grep -i "extract_features" | grep -v "grep"`)
- **Invocation Context:** Phase 1 pre-execution safety check to confirm that no rogue, orphan, or concurrent feature extraction jobs were active.
- **Reported Code:** `exit code 1` with no stdout.
- **Root Cause Analysis:** In standard POSIX shell utilities, `grep` returns exit status `0` when one or more matching patterns are found, and exit status `1` when **zero matching lines** are found. Because no feature extraction processes were running, the pipeline `grep -v "grep"` received no input lines, causing `grep` to exit with code 1.
- **Impact & Assessment:** **Completely harmless and expected.** The return code affirmatively verified the safety precondition: the system was clear of competing extraction processes.

### B. Step 588: Post-Extraction Diagnostic One-Liner
- **Invocation Context:** An ad-hoc diagnostic scratch command executed in the shell to extract chunk processing times from the log file.
- **Command:** `python3 -c "... print(f'Mean chunk time (N=2500): {np.mean(times[:76]):.2f} s') ..."`
- **Reported Error:** `NameError: name 'np' is not defined` (`exit code 1`).
- **Root Cause Analysis:** The scratch command omitted `import numpy as np` before calling `np.mean()`.
- **Impact & Assessment:** **Zero impact.** This was an interactive shell diagnostic script executed after feature extraction had already committed and verified all 77 chunks. It did not touch the HDF5 file, manifest, split data, or model checkpoints. In the immediately following step (Step 589), the command was rerun using Python's standard `sum(times[:76]) / len(times[:76])`, which exited cleanly (`exit code 0`).

---

## 3. Mathematical Objective Functions & Numerical Stability Verification

### A. Arm B2-A: Original Macro Soft-F1 Loss

The exact loss function extracted from Cell 25 of the baseline B0 notebook (`notebooke443e74d1d (1).ipynb`):

```python
@tf.function
def macro_soft_f1(y, y_hat):
    y = tf.cast(y, tf.float32)
    y_hat = tf.cast(y_hat, tf.float32)
    tp = tf.reduce_sum(y_hat * y, axis=0)
    fp = tf.reduce_sum(y_hat * (1 - y), axis=0)
    fn = tf.reduce_sum((1 - y_hat) * y, axis=0)
    soft_f1 = 2 * tp / (2 * tp + fn + fp + 1e-16)
    cost = 1 - soft_f1
    macro_cost = tf.reduce_mean(cost)
    return macro_cost
```

#### Mathematical Properties & Theoretical Gradient Mechanics:
1. **Continuous Surrogates:** Operates on continuous probabilities $\hat{y}_{ic} \in (0, 1)$ output by a final sigmoid activation: $\hat{y}_{ic} = \sigma(z_{ic}) = \frac{1}{1 + e^{-z_{ic}}}$.
2. **Batch-Coupled Statistic:** For batch size $B=16$ and class $c$:
   $$\text{soft\_f1}_c = \frac{2 \sum_{i=1}^B \hat{y}_{ic} y_{ic}}{\sum_{i=1}^B y_{ic} + \sum_{i=1}^B \hat{y}_{ic} + 10^{-16}}$$
   $$\mathcal{L}_{\text{B2-A}} = 1 - \frac{1}{5} \sum_{c=1}^5 \text{soft\_f1}_c$$
3. **Chain Rule & Gradient Vanishing Property:** The gradient with respect to logit $z_{ic}$ is:
   $$\frac{\partial \mathcal{L}}{\partial z_{ic}} = \frac{\partial \mathcal{L}}{\partial \hat{y}_{ic}} \cdot \frac{\partial \hat{y}_{ic}}{\partial z_{ic}} = \frac{\partial \mathcal{L}}{\partial \hat{y}_{ic}} \cdot \hat{y}_{ic}(1 - \hat{y}_{ic})$$
   Unlike Binary Cross-Entropy, **the sigmoid derivative $\hat{y}(1 - \hat{y})$ does not cancel**.
   - As $z_{ic}$ increases beyond $+15$, $\hat{y}_{ic} \to 1.0000000$ in IEEE 754 float32, and $\hat{y}_{ic}(1 - \hat{y}_{ic}) \to 0$.
   - Consequently, $\frac{\partial \mathcal{L}}{\partial z_{ic}} \to 0$, which mathematically causes gradients to vanish for saturated samples.
   - *Epistemic Note on B0:* While this mathematical property is consistent with the near-zero RMSprop accumulators ($v_t \approx 10^{-17} - 10^{-18}$) observed in B1.2, it remains a **hypothesis**, not a conclusively established historical cause, since step-by-step training logs from the original Kaggle run do not exist.
4. **Zero-Positive Batch Property:** If a batch of 16 images contains zero positive cases for class $c$ ($\sum_i y_{ic} = 0$), the numerator $\text{tp}_c = 0$, making $\text{soft\_f1}_c \equiv 0$ and $\text{cost}_c \equiv 1.0$. The partial derivative $\frac{\partial \text{cost}_c}{\partial \hat{y}_{ic}}$ is **identically zero**. Negative instances on zero-positive batches receive zero penalization. (Again, whether this specific property drove B0 into saturation is a plausible hypothesis to be tested in B2, not a proven fact).

---

### B. Arm B2-B: Numerically Stable Binary Cross-Entropy with Logits

Arm B2-B removes the final sigmoid activation from the model architecture, outputting raw real-valued logits $z \in \mathbb{R}^5$, and evaluates standard multi-label Binary Cross-Entropy:

$$\mathcal{L}_{\text{B2-B}} = \frac{1}{B \cdot C} \sum_{i=1}^B \sum_{c=1}^C \ell(y_{ic}, z_{ic})$$
$$\ell(y, z) = \max(z, 0) - z \cdot y + \log\left(1 + e^{-|z|}\right)$$

Implemented via `tf.keras.losses.BinaryCrossentropy(from_logits=True, reduction='sum_over_batch_size')`.

#### Mathematical Stability & Analytical Derivative Cancellation:
1. **Analytic Gradient:**
   $$\frac{\partial \ell(y, z)}{\partial z} = \sigma(z) - y = \hat{y} - y$$
   The denominator of the cross-entropy derivative $\frac{1}{\hat{y}(1 - \hat{y})}$ cancels the sigmoid derivative $\hat{y}(1 - \hat{y})$ exactly.
2. **Corrective Feedback for Incorrect Predictions:**
   - For **confidently incorrect predictions** (e.g. model predicts a large positive logit $z = +25 \implies \hat{y} \approx 1.0$ when ground truth is negative $y = 0$), the gradient is $\frac{\partial \ell}{\partial z} \approx 1.0 - 0.0 = +1.0$. This ensures a substantial corrective gradient is retained even when sigmoid probabilities are saturated.
   - Conversely, for **correctly classified predictions** (e.g. $y = 1$ and $\hat{y} \approx 1.0$, or $y = 0$ and $\hat{y} \approx 0.0$), the gradient $\hat{y} - y$ approaches zero.
   - *Epistemic Precision:* BCE with logits does **not** "mathematically prevent" saturation or logit runaway under all possible conditions (e.g., persistent class imbalance or unregularized weights can still cause logit drift for true positives). Rather, it guarantees that misclassified samples retain strong corrective gradient signal instead of having their gradients extinguished by sigmoid compression.
3. **Log-Sum-Exp Stabilization:** The formulation $\max(z, 0) - z \cdot y + \log(1 + e^{-|z|})$ guarantees numerical stability in 32-bit floating point, preventing both overflow ($\exp(z)$ for $z > 88$) and underflow ($\log(0)$).

---

## 4. Experimental Parity Matrix & Strict Controls

To ensure strict scientific validity, every aspect of the experimental environment is held invariant between B2-A and B2-B, isolating the loss function as the sole independent variable:

| Experimental Parameter | Arm B2-A (Soft-F1 Baseline) | Arm B2-B (BCE Benchmark) | Parity Status | Scientific Rationale |
| :--- | :--- | :--- | :---: | :--- |
| **Input Feature Cache** | `b2_densenet121_features.h5` | `b2_densenet121_features.h5` | **IDENTICAL** | Exact same 1024-d pre-computed DenseNet-121 representations |
| **Training Sample Count** | 162,155 images | 162,155 images | **IDENTICAL** | Exactly 85% of frontal training images |
| **Internal Val Count** | 28,872 images | 28,872 images | **IDENTICAL** | Exactly 15% held-out patient-level cohort |
| **Classification Head** | Single `Dense(5)` layer | Single `Dense(5)` layer | **IDENTICAL** | 5,120 weights + 5 biases = 5,125 trainable parameters |
| **Head Activation** | `activation="sigmoid"` | `activation=None` (Linear) | **ISOLATED DIFF** | Required: B2-A needs probabilities; B2-B uses stable logits |
| **Head Initialization** | GlorotUniform ($W$), Zeros ($b$) | GlorotUniform ($W$), Zeros ($b$) | **IDENTICAL** | Exact same initial tensor values for each matched seed |
| **Optimizer** | RMSprop | RMSprop | **IDENTICAL** | Matches B0: lr=0.001, $\rho=0.9$, momentum=0.0, $\epsilon=10^{-7}$ |
| **Centered RMSprop** | `False` | `False` | **IDENTICAL** | Matches B0 configuration |
| **Batch Size** | 16 | 16 | **IDENTICAL** | Matches B0 batch size |
| **Training Budget** | Exactly 23,880 optimizer steps (~2.36 epochs) | Exactly 23,880 optimizer steps (~2.36 epochs) | **IDENTICAL** | Exactly preserves B0's 23,880 optimizer step count |
| **Shuffle Seed & Order** | Seed $s \in \{42, 43, 44, 45, 46\}$ | Seed $s \in \{42, 43, 44, 45, 46\}$ | **IDENTICAL** | Exact same mini-batch sequences per paired seed |
| **Target Label Order** | 5 classes (Atelectasis..Effusion) | 5 classes (Atelectasis..Effusion) | **IDENTICAL** | Exact same multi-label indexing |
| **Uncertain Policy** | B0 mixed (1, 1, 0, 0, 0) | B0 mixed (1, 1, 0, 0, 0) | **IDENTICAL** | Preserves B0 ground-truth mapping |

*(Note on Training Budget: In B0, training ran for 2 epochs on all 191,027 images with batch size 16, resulting in $\lceil 191,027 / 16 \rceil \times 2 = 11,940 \times 2 = 23,880$ optimizer steps. On our patient-level training partition of 162,155 images, 2 full epochs would only produce $10,135 \times 2 = 20,270$ steps. These are not equivalent budgets. To strictly isolate the loss function and eliminate step-count confounding, the primary B2 experiment preserves the exact original budget of 23,880 optimizer steps per arm, which corresponds to approximately 2.356 epochs).*

---

## 5. Paired Multi-Seed Strategy & Statistical Testing

To assess variability and observe replication across stochastic initializations:

1. **Five Paired Seeds:** Training will be executed across seeds:
   $$\mathcal{S} = \{42, 43, 44, 45, 46\}$$
2. **Strict Bitwise Initialization Parity:** For each seed $s \in \mathcal{S}$:
   - Dense kernel weights $W_0$ are initialized with `tf.keras.initializers.GlorotUniform(seed=s)`.
   - Data batch order is shuffled with `np.random.default_rng(seed=s)`.
   - The initial weights $W_0$ and the sequence of training batches are **bit-identical** between B2-A and B2-B for seed $s$.
3. **Statistical Reporting & Exploratory Evidence:**
   - Five paired seeds are useful for estimating variability and consistency across random initializations and data shuffles, but do **not** provide high statistical power.
   - For every metric $M$ (Macro ROC-AUC, Logit AUC, Per-class F1, Saturation Rate), we report:
     - Individual results for each of the 5 seeds.
     - Per-seed paired differences: $\Delta_s = M_{\text{B2-B}, s} - M_{\text{B2-A}, s}$.
     - Summary statistics: Sample mean $\bar{\Delta}$, sample standard deviation $\sigma_\Delta$, and appropriately qualified confidence intervals.
   - Any formal hypothesis tests (e.g. paired t-test or Wilcoxon signed-rank test) will be explicitly treated as **exploratory evidence**, not definitive statistical proofs.

---

## 6. Training Leakage Prevention Protocol

Data leakage is prevented through architectural and procedural boundaries:

1. **Patient-Level Separation:** All 191,027 images were partitioned strictly by unique patient ID (`patient00001` to `patient64540`):
   - Training cohort: 54,854 patients (162,155 images).
   - Internal validation cohort: 9,680 patients (28,872 images).
   - Patient overlap: **0 patients** (`set(train_patients).isdisjoint(set(val_patients)) == True`).
2. **Boolean Split Masking:** Training batches are selected strictly from indices where `split == 'train'`. Validation rows are loaded into a distinct evaluation array.
3. **Zero Validation Backpropagation:** The `train_step` receives only training tensors. Validation evaluation executes inside `@tf.function` under `training=False`, strictly outside of `tf.GradientTape`.
4. **Runtime Assertion Guards:** At the start of training, the script asserts:
   - `assert len(train_idx) == 162155`
   - `assert len(val_idx) == 28872`
   - `assert len(set(train_pids).intersection(set(val_pids))) == 0`

---

## 7. Dual Validation Cohorts & Epistemic Boundaries

Stage B2 incorporates two distinct validation benchmarks with strictly defined roles:

```mermaid
flowchart TD
    subgraph DataPartitioning["CheXpert Small Cohort"]
        direction TB
        RawTrain["191,027 Frontal Images<br>(64,534 Patients)"]
        RawValid["202 Frontal Images<br>(200 Patients)"]
        
        SplitOp["Patient-Level Split (Seed 42)"]
        RawTrain --> SplitOp
        
        TrainSet["Training Cohort<br>162,155 Images<br>(54,854 Patients)"]
        ValSet["Internal Val Cohort<br>28,872 Images<br>(9,680 Patients)"]
        SplitOp --> TrainSet
        SplitOp --> ValSet
    end

    subgraph TrainingEngine["Stage B2 Training Execution"]
        TrainSet -->|"Gradient Updates"| ModelTraining["Train Linear Head (Dense 5)"]
    end

    subgraph EvaluationRoles["Dual Validation Evaluation"]
        ModelTraining -.->|"Primary Model Selection & Evals"| InternalValEval["Internal Validation Benchmark (N=28,872)<br>• Metric Comparison (AUC, F1)<br>• Saturation Frequency<br>• Demographic Fairness (Sex, Age)"]
        ModelTraining -.->|"External Anchor Comparison"| OfficialValEval["Official Validation Anchor (N=202)<br>• Direct Comparison to B0, B1, B1-R<br>• Evaluates Historical Saturation<br>• NOT an Untouched Test Set"]
    end

    classDef primary fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef secondary fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef caution fill:#ffebee,stroke:#d32f2f,stroke-width:2px;
    class InternalValEval primary;
    class OfficialValEval caution;
```

### Critical Epistemic Distinctions:
1. **Internal Validation Set ($N = 28,872$ images):**
   - **Role:** Primary held-out evaluation cohort.
   - **Function:** Model selection, tuning, statistical hypothesis testing, and demographic fairness evaluation across sex and age groups.
2. **Official 202-Image Validation Set (`valid.csv`):**
   - **Role:** Historical reference anchor.
   - **Status:** **Contaminated / Previously Inspected.** Because this cohort was directly analyzed in B1 and B1-R, it can **never** be reported as an untouched, pristine test set.
   - **Function:** In Stage B2, evaluating the 202 images serves solely to provide a like-for-like comparison against B0, B1, and B1-R, verifying whether B2-B eliminates saturation on the exact same 202 chest radiographs where B0 previously saturated.

---

## 8. Telemetry & Instrumentation Suite

To empirically resolve the training mechanism hypotheses established in B1.2, the B2 training script records comprehensive instrumentation at every evaluation interval:

```
                                  ┌───────────────────────────────┐
                                  │   Cached Features (1024-d)    │
                                  └───────────────┬───────────────┘
                                                  │
                                                  ▼
                                  ┌───────────────────────────────┐
                                  │   Linear Head: Dense(5)       │
                                  │   (5,120 weights + 5 biases)  │
                                  └───────────────┬───────────────┘
                                                  │
                                                  ▼
                                 Logits: z = h · W + b (5 continuous)
                                                  │
                 ┌────────────────────────────────┴────────────────────────────────┐
                 │                                                                 │
                 ▼                                                                 ▼
      [Arm B2-A: Macro Soft-F1]                                         [Arm B2-B: Stable BCE]
      • Sigmoid: p = σ(z)                                               • Linear: z passed directly
      • Loss: 1 - mean(Soft-F1(p, y))                                   • Loss: mean(BCE_with_logits(z, y))
      • Gradient: ∂L/∂z = (∂L/∂p) · p(1-p)                              • Gradient: ∂L/∂z = σ(z) - y
      • Accumulators: v_t = 0.9 v_{t-1} + 0.1 g_t^2                     • Accumulators: v_t = 0.9 v_{t-1} + 0.1 g_t^2
                 │                                                                 │
                 └────────────────────────────────┬────────────────────────────────┘
                                                  │
                                                  ▼
                        ┌──────────────────────────────────────────────────┐
                        │           Granular Instrumentation Suite         │
                        ├──────────────────────────────────────────────────┤
                        │ 1. Logit Distributions (min, mean, max, std)     │
                        │ 2. Saturation Rates (% p ≥ 0.99, % exact 1.0)    │
                        │ 3. RMSprop Accumulators (v_W, v_b per class)     │
                        │ 4. Gradient L2 Norms (||g_W||, ||g_b|| per class)│
                        │ 5. Dual ROC-AUC (from logits and from probs)     │
                        │ 6. Subgroup Disparities (Sex & Age groups)       │
                        └──────────────────────────────────────────────────┘
```

### Measured Diagnostics:
1. **Pre-Sigmoid Logits ($z$):** Min, 10th percentile, mean, median, 90th percentile, max, and std per class.
2. **Probabilities ($\hat{y} = \sigma(z)$):** Mean, std, and exact extreme-value counts:
   - High saturation: $\% \hat{y} \ge 0.99$
   - Low saturation: $\% \hat{y} \le 0.01$
   - Hard saturation: $\% \hat{y} == 1.000000$ (IEEE 754 exact ties)
3. **RMSprop Second-Moment Accumulators ($v_t$):**
   - Per-class kernel accumulator norm: $\frac{1}{1024} \sum_{j=1}^{1024} v_{W_{j, c}}$
   - Per-class bias accumulator: $v_{b_c}$
   - Directly tests whether accumulators decay to $\approx 10^{-18}$ under B2-A and remain active ($\approx 10^{-5}$) under B2-B.
4. **Gradient Magnitudes ($g_t$):** Per-class L2 norm of weight gradients $\|\nabla_{W_{:, c}} \mathcal{L}\|_2$ and bias gradients $|\nabla_{b_c} \mathcal{L}|$.
5. **Dual ROC-AUC Calculation:** Computed independently from raw logits and continuous probabilities via `sklearn.metrics.roc_auc_score` to detect logit inversion ($AUC < 0.50$) or sigmoid ties ($AUC = 0.50$).

---

## 9. Checkpointing, Recovery, Experiment Logging & Crash Safety

1. **Transactional Checkpoint Protocol:**
   - Checkpoints saved at the end of each epoch to `checkpoints/`:
     - `checkpoints/b2_{arm}_seed{seed}_epoch{epoch}.weights.h5`
     - `checkpoints/b2_{arm}_seed{seed}_epoch{epoch}_state.json` (stores optimizer state, iteration counter, step, RNG state)
   - Writes are directed to `.tmp` files, synced via `os.fsync()`, and replaced atomically via `os.replace()`.
2. **Crash Resumption:** If an execution run is interrupted, the script detects the last validated epoch checkpoint, reloads weights and optimizer accumulators, and resumes seamlessly without re-training from scratch.
3. **Master Experiment Log (`results/experiment_log.csv`):**
   - Strictly conforms to the 17-column specification defined in `SPEC.md`:
     ```csv
     run_id,date,change,group_cols,n_train,img_size,batch,train_steps,beta,eps,epochs,seed,clean_auc,robust_auc,fairness_gap,worst_group,notes
     ```
   - Every completed seed run automatically appends one validated row upon completion.

---

## 10. Analytical Resource & Latency Estimations

> [!IMPORTANT]
> **Zero Unapproved Benchmarks Executed:** In accordance with standing project rules, no training runs or empirical timing tests were executed. The estimates below are purely analytical, derived from verified architectural FLOP counts and memory footprints.

### A. Memory Footprint Analysis (8 GB RAM System)
- **Feature Tensor in Memory:** $162,155 \times 1024 \times 4\text{ bytes} = 664.19\text{ MB}$.
- **Labels Tensor in Memory:** $162,155 \times 5 \times 1\text{ byte} = 0.81\text{ MB}$.
- **Classification Head Weights:** $5,125 \times 4\text{ bytes} \approx 20.5\text{ KB}$.
- **RMSprop Accumulators:** $5,125 \times 4\text{ bytes} \approx 20.5\text{ KB}$.
- **Batch Activations ($B=16$):** $16 \times 5 \times 4\text{ bytes} = 320\text{ bytes}$.
- **Estimated Peak RSS:** **~1.1 GB to 1.3 GB** (including Python interpreter, TensorFlow runtime overhead, and OS page buffers).
- **Headroom:** Easily satisfies the 8 GB unified memory limit and remains far below the 2,048 MB advisory threshold.

### B. Computational Complexity & Wall-Time Estimation
1. **FLOP Count per Batch ($B=16$):**
   - Forward pass: $16 \times 1024 \times 5 \times 2 = 163,840\text{ FLOPs} \approx 0.16\text{ MFLOPs}$.
   - Backward pass: $\approx 2 \times 163,840 \approx 0.33\text{ MFLOPs}$.
   - Total per batch: $\approx 0.50\text{ MFLOPs}$.
2. **FLOP Count per Epoch ($10,135$ batches):**
   - $10,135 \times 0.50\text{ MFLOPs} \approx 5.07\text{ GFLOPs}$.
3. **Execution Latency:**
   - The Apple M1 CPU achieves $>100\text{ GFLOPS}$ in single-precision BLAS operations.
   - At a typical Python/TF dispatch overhead of $0.5 - 1.2\text{ ms}$ per mini-batch:
     $$10,135\text{ batches} \times 1.0\text{ ms} \approx 10.1\text{ seconds per training epoch}$$
   - Internal validation inference (28,872 samples): Single matrix multiply $(28872 \times 1024) \times (1024 \times 5) \approx 0.29\text{ GFLOPs} \to <0.2\text{ seconds}$.
   - Metric computation (scikit-learn ROC-AUC, F1, subgroup breakdowns across 28k samples): $\approx 1.5 - 2.5\text{ seconds}$.
4. **Estimated Total Wall Time (23,880 Optimizer Steps / ~2.36 Epochs):**
   - **Per 23,880-Step Run:** **~30 to 55 seconds** (including periodic evaluations and checkpointing).
   - **Full 10-Run Suite (5 seeds $\times$ 2 arms):** **~6 to 10 minutes total computation wall time**.

---

## 11. Identified Methodological Risks, Confounds & Mitigations

| # | Potential Confound / Risk | Mechanism of Impact | Mitigation & Control Strategy |
| :-: | :--- | :--- | :--- |
| **1** | **Batch-Size Sensitivity of Soft-F1** | Consolidation prevalence is 6.8%. In batch size 16, $P(\text{positives}=0) \approx 32.5\%$. On zero-positive batches, Soft-F1 gradient is identically zero, failing to penalize false positives. | Document as an inherent mathematical property of Soft-F1 and a candidate hypothesis; log the frequency of zero-positive batches per class during training. |
| **2** | **Effective Learning Rate Disparity** | Soft-F1 loss is bounded in $[0, 1]$, while BCE loss can take values in $[0, \infty)$. With identical learning rates ($\eta = 0.001$), effective weight updates could differ if gradient magnitudes diverge. | Retain identical learning rate ($0.001$) to maintain strict parity with B0; log per-class gradient norms $\|\nabla_W \mathcal{L}\|$ at every step to monitor gradient scale. |
| **3** | **Threshold Calibration Disparity** | Soft-F1 directly optimizes a surrogate F1 around threshold 0.5. BCE optimizes cross-entropy loss, where optimal F1 thresholds on imbalanced classes can deviate from 0.5. | Use **ROC-AUC (threshold-independent)** as the primary discriminative metric; evaluate F1 at both the default 0.5 threshold and optimal post-hoc thresholds. |
| **4** | **Absence of Image Augmentation** | Caching frozen backbone features eliminates random affine image augmentations (rotations, flips, zoom) present in original B0 training. | The linear head has only 5,125 parameters for 162,155 samples ($31.6$ samples/parameter). Linear models with $N \gg P$ are highly robust to overfitting; both arms operate on identical unaugmented features. |
| **5** | **Class Imbalance Asymmetry** | Class prevalence ranges from 6.8% (Consolidation) to 40.3% (Pleural Effusion). | In B2, both arms use unweighted losses to isolate the baseline objective formulation. Positive class weighting is reserved for subsequent Phase B experiments. |

---

## 12. Implementation Blueprint & Exact Execution Plan

### A. Core Architecture of `src/train_b2.py`
The proposed training script will be constructed with modular functions:
1. `load_cached_dataset(h5_path, split_csv_path, batch_size, seed)`: Loads HDF5 features and labels with pre-allocated memory-mapped NumPy arrays, partitions by split, and creates deterministic `tf.data.Dataset` pipelines.
2. `build_linear_head(arm, seed)`: Constructs `Dense(5)` with `activation="sigmoid"` for B2-A and `activation=None` for B2-B, initialized with `GlorotUniform(seed=seed)`.
3. `macro_soft_f1_loss(y_true, y_pred)`: B0-exact continuous loss with $\epsilon = 10^{-16}$.
4. `bce_from_logits_loss(y_true, logits)`: Stable `tf.keras.losses.BinaryCrossentropy(from_logits=True)`.
5. `train_step(...)`: Runs exactly 23,880 optimizer updates inside `@tf.function`, logging step-wise gradient norms and optimizer accumulators.
6. `evaluate_cohort(...)`: Evaluates predictions, logits, ROC-AUC, F1, saturation frequencies, and demographic disparities.
7. `save_checkpoint_atomic(...)`: Safely writes weights and state with temporary files and `os.replace`.

### B. Step-by-Step Execution Plan (Upon User Approval)

```bash
# Step 1: Implementation & Syntax Verification (Read-Only)
.venv/bin/python -m py_compile src/train_b2.py
.venv/bin/python -m py_compile src/analyze_b2_results.py

# Step 2: Non-Training Smoke Test / Dry-Run (Seed 42, 0 gradient steps; tests shapes, parity, logging)
.venv/bin/python src/train_b2.py --arm b2_a --seed 42 --dry-run
.venv/bin/python src/train_b2.py --arm b2_b --seed 42 --dry-run

# Step 3: Paired Pilot Execution (Seed 42, exact 23,880 optimizer steps per arm)
.venv/bin/python src/train_b2.py --arm b2_a --seed 42 --total-steps 23880
.venv/bin/python src/train_b2.py --arm b2_b --seed 42 --total-steps 23880

# Step 4: Full Paired 5-Seed Battery (Seeds 43, 44, 45, 46, 23,880 steps each)
for seed in 43 44 45 46; do
    .venv/bin/python src/train_b2.py --arm b2_a --seed $seed --total-steps 23880
    .venv/bin/python src/train_b2.py --arm b2_b --seed $seed --total-steps 23880
done

# Step 5: Post-Training Synthesis & Exploratory Statistical Analysis
.venv/bin/python src/analyze_b2_results.py
```
```

---

## 13. Audit Sign-Off & Required Operator Decisions

To maintain strict scientific integrity and adhere to the project standing rules, **no training code will be implemented or executed without explicit user authorization**.

### Key Decisions for Operator Approval:
1. **Approval of Audit Findings:** Do you approve the conclusions of this readiness audit and the investigation of exit codes 570 and 588?
2. **Approval of Experimental Parity:** Do you approve the strict parity matrix isolating the loss formulation as the sole independent variable?
3. **Execution Mode Preference:** Do you prefer to run a single paired pilot run on **Seed 42** first to inspect training dynamics before launching the remaining 4 seeds, or proceed directly with the full 5-seed battery?
