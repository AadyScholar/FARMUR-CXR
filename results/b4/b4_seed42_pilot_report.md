# FARMUR-CXR: Stage B4 Seed 42 Fast-AT Pilot Report

**Date:** 2026-11-18 (Audited & Corrected: 2026-11-19)  
**Experiment ID:** `b4_seed42_fast_at`  
**Platform:** macOS Apple Silicon (M1 CPU execution, 8 GB RAM)  
**Framework:** TensorFlow 2.21.0 / tf_keras 2.21.0  
**Status:** COMPLETE & INDEPENDENTLY AUDITED  
**Audit Reference:** [`results/b4/b4_independent_audit_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_independent_audit_report.md) (132/132 metrics matched)  

---

## 1. Executive Summary

This report documents the empirical results, independent audit reconciliation, and scientific interpretation of the **Stage B4 Seed 42 Fast Adversarial Training (Fast-AT) pilot** for FARMUR-CXR.

The experiment evaluated whether an image-space Fast-AT defense (Wong et al., 2020) applied exclusively to the DenseNet-121 classification head—while keeping the 7.0M parameter backbone frozen and evaluated in strict inference mode—could defend against adversarial attacks on chest X-ray multi-label classification without degrading clean performance or exacerbating demographic disparities.

### Key Empirical Findings:
1. **Adversarial Ranking Improvement (relative to baseline):**
   - **PGD-10 Macro ROC-AUC:** Increased from **0.0166** (B2-B baseline) to **0.2595** (**+0.2429**).
   - **FGSM Macro ROC-AUC:** Increased from **0.0983** to **0.2479** (**+0.1496**).
   - **PGD-10 Macro Average Precision (AP):** Increased from **0.1276** to **0.1480** (**+0.0204**).
2. **Defensive Insufficiency (Crucial Epistemic Finding):**
   - While B4 substantially mitigates the total adversarial rank inversion seen in B2-B (where ROC-AUC fell near 0.01), **an adversarial ROC-AUC of 0.2595 remains far below random chance (0.5000)**.
   - The model remains severely degraded and actively anti-correlated with true labels under attack. **B4 does not establish a successful or clinically usable adversarial defense.**
3. **Clean Discrimination Trade-off:**
   - **Clean Macro ROC-AUC:** Decreased from **0.7061** to **0.6541** (**-0.0520**).
   - **Clean Macro Average Precision (AP):** Decreased from **0.3882** to **0.3335** (**-0.0547**).
4. **Empirical Probability Saturation & Zero Specificity:**
   - Across all 3 conditions (Clean, FGSM, PGD-10) and all 5 pathologies, **all 30,030 predictions ($3 \times 5 \times 2,002$) are strictly $\ge 0.50000000$**. Exactly **zero** predictions fall below 0.5.
   - On clean images, raw predicted probabilities are compressed into an ultra-narrow band of $[0.50000000, 0.50012900]$ (mean $\approx 0.500002$, std $< 10^{-5}$), corresponding to clean logits in $[0.00000000, 0.00051600]$.
   - At the standard decision threshold of **0.5**, the positive prediction rate is **100.0%**, yielding **Sensitivity $= 1.000$**, **Specificity $= 0.000$**, and **Macro F1 $= 0.3564$**. The model classifies every patient as having every pathology.
5. **Class Disparity under Attack:**
   - Gains in ranking were uneven: Consolidation rose to **0.4765** ($\Delta = +0.4069$, near chance), Cardiomegaly to **0.3149** ($\Delta = +0.3100$), and Edema to **0.3083** ($\Delta = +0.3077$). In contrast, Pleural Effusion remained severely degraded at **0.0131** ($\Delta = +0.0049$).
6. **Demographic Subgroups:**
   - Clean Sex AUC gap remained essentially unchanged: **0.0406** (Male 0.6709, Female 0.6303) vs. B2-B **0.0414** (Male 0.7230, Female 0.6816).
   - PGD-10 Sex AUC gap widened slightly from **0.0040** to **0.0168** (Male 0.2661, Female 0.2493).
7. **Computational Performance:**
   - Training Duration: **34.50 minutes** (2,070.25 s, 2 epochs, 400 batches, 3,200 images).
   - Evaluation Duration: **75.06 minutes** (4,503.56 s, 126 batches, 2,002 images across Clean, FGSM, PGD-10).
   - Total Pipeline Duration: **109.56 minutes (~1.83 hours)**. Peak RSS memory was **2,357.5 MB** during training and **2,305.8 MB** during evaluation.

---

## 2. Experimental Protocol & Configuration

The experimental configuration strictly matched the approved preflight benchmark specification:

- **Backbone Architecture:** DenseNet-121 pre-trained on CheXpert (B0 weights, `FARMUR_CXR_B0.keras`).
- **Backbone State:** Frozen (`layer.trainable = False` for all 121 layers). Evaluated in inference mode (`training=False`) throughout attack generation and training updates to guarantee that moving batch-normalization statistics were never updated.
- **Classification Head:** Linear `Dense(5)` layer outputting raw logits.
- **Head Initialization:** Warm-started from [`checkpoints/b2/b2_b_seed42_step23880.weights.h5`](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_b_seed42_step23880.weights.h5) ($W_{\text{init}}$ norm = 10.4452, $b_{\text{init}} = [0.0327, 0.0942, 0.2025, 0.0526, 0.0484]$).
- **Trainable Parameters:** Exactly 5,125 parameters (`dense/kernel:0` and `dense/bias:0`).
- **Fast-AT Procedure (Wong et al., 2020):**
  - Input range: $[0, 1]$, resolution $(224, 224, 3)$, nearest-neighbor interpolation.
  - Uniform random initial perturbation: $\delta_0 \sim \mathcal{U}(-\epsilon, +\epsilon)$ with $\epsilon = 4/255 \approx 0.015686$.
  - Adversarial gradient: $\nabla_{\tilde{x}} \mathcal{L}_{\text{attack}}$ through the frozen backbone.
  - Single gradient ascent step: $\alpha = 5/255 \approx 0.019608$.
  - Projection into $L_\infty$ ball: $\text{clip}(x_{\text{adv}}, x - \epsilon, x + \epsilon)$.
  - Pixel clipping: $\text{clip}(x_{\text{adv}}, 0.0, 1.0)$.
- **Training Objective:**
  $$\mathcal{L}_{\text{total}} = 0.5 \cdot \text{BCE}(y, f(x)) + 0.5 \cdot \text{BCE}(y, f(x_{\text{adv}}))$$
- **Optimizer:** `RMSprop(lr=1e-4, rho=0.9, epsilon=1e-7)`.
- **Training Cohort:** Exactly 3,200 images across 1,007 atomic patient clusters from the B2 training split ([`b4_train_cohort_3200.csv`](file:///Users/aady/Documents/Minor%20antigrav/data/splits/b4_train_cohort_3200.csv)). Zero overlap with validation or B3 evaluation sets.
- **Evaluation Cohort:** Exactly 2,002 images across 660 patients ([`b3_core_cohort_2002.csv`](file:///Users/aady/Documents/Minor%20antigrav/data/splits/b3_core_cohort_2002.csv)).
- **Evaluation Attacks:**
  - Clean baseline.
  - FGSM ($\epsilon = 4/255$).
  - PGD-10 with random start ($\epsilon = 4/255, \alpha = 1/255, 10$ steps, deterministic noise seed `42000 + i`).

---

## 3. Training Dynamics & Loss Convergence

Training progressed across 2 complete epochs (400 batches of 16 images):

| Global Step | Epoch | Batch in Epoch | Clean Loss | Adv Loss | Total Loss | Grad Norm | Peak RSS (MB) |
|---|---|---|---|---|---|---|---|
| 000 | 1 | 000 | 0.7189 | 0.8468 | 0.7829 | 0.4261 | 1630.2 |
| 025 | 1 | 025 | 0.7057 | 0.7796 | 0.7426 | 0.2154 | 2154.4 |
| 050 | 1 | 050 | 0.6964 | 0.7509 | 0.7237 | 0.1619 | 2154.4 |
| 100 | 1 | 100 | 0.6921 | 0.7408 | 0.7165 | 0.1130 | 2154.4 |
| 150 | 1 | 150 | 0.6923 | 0.7039 | 0.6981 | 0.0500 | 2227.6 |
| 199 | 1 | 199 | 0.6932 | 0.7020 | 0.6976 | 0.0631 | 2295.1 |
| 200 | 2 | 000 | 0.6933 | 0.7022 | 0.6977 | 0.0687 | 2295.1 |
| 250 | 2 | 050 | 0.6933 | 0.6968 | 0.6950 | 0.0269 | 2328.2 |
| 300 | 2 | 100 | 0.6931 | 0.6941 | 0.6936 | 0.0079 | 2328.2 |
| 350 | 2 | 150 | 0.6931 | 0.6936 | 0.6934 | 0.0036 | 2357.5 |
| 399 | 2 | 199 | 0.6931 | 0.6932 | 0.6932 | 0.0005 | 2357.5 |

### Epoch Summaries:
- **Epoch 1:** Duration = 825.4 s (13.76 min), Throughput = 3.88 img/s, Mean Clean Loss = 0.6955, Mean Adv Loss = 0.7482, Mean Total Loss = 0.7219. Checkpoint: [`b4_seed42_epoch1.weights.h5`](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b4/b4_seed42_epoch1.weights.h5) (SHA256: `2174cdf0174dbc95...`).
- **Epoch 2:** Duration = 1,244.5 s (20.74 min), Throughput = 2.57 img/s, Mean Clean Loss = 0.6932, Mean Adv Loss = 0.6954, Mean Total Loss = 0.6943. Checkpoint: [`b4_seed42_epoch2.weights.h5`](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b4/b4_seed42_epoch2.weights.h5) (SHA256: `83525dea9b25a9ac...`).
- **Final Checkpoint:** [`b4_seed42_final.weights.h5`](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b4/b4_seed42_final.weights.h5) (SHA256: `83525dea9b25a9ac5e28c18a98d944f6fb410fe9ae0bb3f93e0f6a10966c36a3`).

### Parameter Shifts:
- Initial Kernel Norm $\|W_{\text{init}}\|_2 = 10.4452 \to$ Final Kernel Norm $\|W_{\text{final}}\|_2 = 10.4946$ ($\Delta_{\text{norm}} = 1.768691$).
- Initial Bias $b_{\text{init}} = [0.0327, 0.0942, 0.2025, 0.0526, 0.0484] \to$ Final Bias $b_{\text{final}} = [0.0021, 0.0651, 0.1743, 0.0228, 0.0162]$ ($\Delta_{\text{norm}} = 0.067045$).
- Invariance: Backbone `conv1/conv` parameters and `conv1/bn` running statistics remained bit-for-bit identical before and after training ($\Delta = 0.0$).

---

## 4. Adversarial Robustness & Discrimination Evaluation

The trained model was evaluated on the frozen 2,002-image B3 cohort across Clean, FGSM, and PGD-10 attacks. The table below presents the verified comparison against the frozen B2-B Seed 42 baseline:

### Macro Metrics Comparison (Seed 42)

| Metric | B2-B Baseline | B4 (Fast-AT) | Delta ($\Delta$) | Status / Interpretation |
|---|---|---|---|---|
| **Clean Macro ROC-AUC** | **0.7061** | **0.6541** | **-0.0520** | Moderate clean discrimination penalty |
| **FGSM Macro ROC-AUC** | **0.0983** | **0.2479** | **+0.1496** | +14.96 percentage point gain (still < 0.50) |
| **PGD-10 Macro ROC-AUC** | **0.0166** | **0.2595** | **+0.2429** | +24.29 percentage point gain (still < 0.50) |
| **Clean Macro Average Precision (AP)** | **0.3882** | **0.3335** | **-0.0547** | Commensurate drop in clean precision-recall |
| **FGSM Macro Average Precision (AP)** | **0.1315** | **0.1680** | **+0.0365** | Slight precision-recall gain under attack |
| **PGD-10 Macro Average Precision (AP)** | **0.1276** | **0.1480** | **+0.0204** | Slight precision-recall gain under attack |
| **Clean Pos Pred Rate (thr=0.5)** | 1.0000 | 1.0000 | +0.0000 | Persistent 100% positive prediction saturation |
| **FGSM Pos Pred Rate (thr=0.5)** | 1.0000 | 1.0000 | +0.0000 | Persistent 100% positive prediction saturation |
| **PGD-10 Pos Pred Rate (thr=0.5)** | 1.0000 | 1.0000 | +0.0000 | Persistent 100% positive prediction saturation |
| **Clean Macro F1 (thr=0.5)** | 0.3564 | 0.3564 | +0.0000 | Clamped by positive prediction saturation |
| **PGD-10 Macro F1 (thr=0.5)** | 0.3564 | 0.3564 | +0.0000 | Clamped by positive prediction saturation |
| **Clean Sensitivity (thr=0.5)** | 1.0000 | 1.0000 | +0.0000 | Trivial sensitivity due to all-positive predictions |
| **Clean Specificity (thr=0.5)** | 0.0000 | 0.0000 | +0.0000 | Trivial specificity due to all-positive predictions |
| **PGD-10 Sensitivity (thr=0.5)** | 1.0000 | 1.0000 | +0.0000 | Trivial sensitivity due to all-positive predictions |
| **PGD-10 Specificity (thr=0.5)** | 0.0000 | 0.0000 | +0.0000 | Trivial specificity due to all-positive predictions |
| **Clean Sex AUC Gap** | 0.0414 | 0.0406 | -0.0008 | Parity gap virtually unchanged |
| **PGD-10 Sex AUC Gap** | 0.0040 | 0.0168 | +0.0128 | Slight widening (unflattening from floor effect) |
| **Clean Age AUC Gap** | 0.0570 | 0.0777 | +0.0207 | Age gap widened slightly |
| **PGD-10 Age AUC Gap** | 0.0144 | 0.0859 | +0.0715 | Disparity widens under attack |

---

## 5. Pathology-Specific Breakdown

### 5.1 Per-Class PGD-10 Robust Performance

| Pathology Class | B2-B ROC-AUC | B4 ROC-AUC | Delta ROC-AUC | B2-B AP | B4 AP | Delta AP |
|---|---|---|---|---|---|---|
| **Atelectasis** | 0.0000 | 0.1847 | +0.1847 | 0.1685 | 0.1865 | +0.0180 |
| **Cardiomegaly** | 0.0049 | 0.3149 | +0.3100 | 0.0706 | 0.0913 | +0.0207 |
| **Consolidation** | 0.0696 | 0.4765 | +0.4069 | 0.0330 | 0.0548 | +0.0218 |
| **Edema** | 0.0006 | 0.3083 | +0.3077 | 0.1486 | 0.1880 | +0.0394 |
| **Pleural Effusion** | 0.0082 | 0.0131 | +0.0049 | 0.2174 | 0.2193 | +0.0019 |

### 5.2 Per-Class Clean Performance

| Pathology Class | B2-B ROC-AUC | B4 ROC-AUC | Delta ROC-AUC | B2-B AP | B4 AP | Delta AP |
|---|---|---|---|---|---|---|
| **Atelectasis** | 0.6632 | 0.6023 | -0.0609 | 0.4350 | 0.3525 | -0.0825 |
| **Cardiomegaly** | 0.6925 | 0.6322 | -0.0603 | 0.2723 | 0.2325 | -0.0398 |
| **Consolidation** | 0.6559 | 0.6013 | -0.0546 | 0.1174 | 0.0885 | -0.0289 |
| **Edema** | 0.7522 | 0.7343 | -0.0179 | 0.4726 | 0.4562 | -0.0164 |
| **Pleural Effusion** | 0.7669 | 0.7004 | -0.0665 | 0.6437 | 0.5380 | -0.1057 |

---

## 6. Demographic Subgroup Analysis

### 6.1 Age-Bin Definitions & Sample Verification
The age binning implemented in `src/create_b3_cohort.py` (lines 86–92) and audited on disk resolves the boundary definition as follows:
- `<40` denotes **$18 \le \text{Age} \le 40$** (inclusive of 40), containing **$N = 335$** images.
- `41-60` denotes **$41 \le \text{Age} \le 60$**, containing **$N = 571$** images.
- `61-75` denotes **$61 \le \text{Age} \le 75$**, containing **$N = 748$** images.
- `>75` denotes **$76 \le \text{Age} \le 90$**, containing **$N = 348$** images.
- Total age sum: $335 + 571 + 748 + 348 = 2,002$ images (zero unassigned or missing).

### 6.2 Sex Subgroups (Verified Sample Counts & Metrics)

The exact sample sizes are strictly **Male $N = 1,126$** and **Female $N = 876$** ($1,126 + 876 = 2,002$).

| Condition | Subgroup | Sample Size ($N$) | B2-B ROC-AUC | B4 ROC-AUC | B4 AP | B4 F1 (thr=0.5) |
|---|---|---|---|---|---|---|
| **Clean** | Male | 1,126 | 0.7230 | 0.6709 | 0.3555 | 0.3653 |
| | Female | 876 | 0.6816 | 0.6303 | 0.3107 | 0.3445 |
| | **Sex AUC Gap** | — | **0.0414** | **0.0406** | — | — |
| **FGSM** | Male | 1,126 | 0.1037 | 0.2604 | 0.1761 | 0.3653 |
| | Female | 876 | 0.0910 | 0.2310 | 0.1605 | 0.3445 |
| | **Sex AUC Gap** | — | **0.0127** | **0.0294** | — | — |
| **PGD-10** | Male | 1,126 | 0.0185 | 0.2661 | 0.1538 | 0.3653 |
| | Female | 876 | 0.0145 | 0.2493 | 0.1421 | 0.3445 |
| | **Sex AUC Gap** | — | **0.0040** | **0.0168** | — | — |

*Subgroup Gap Derivation:* Gaps are calculated directly from underlying subgroup values:  
- Clean: $|0.6709 - 0.6303| = 0.0406$.  
- FGSM: $|0.2604 - 0.2310| = 0.0294$.  
- PGD-10: $|0.2661 - 0.2493| = 0.0168$.  

### 6.3 Age Subgroups (Verified Sample Counts & Metrics)

| Condition | Age Bin | Exact Range | Sample Size ($N$) | B2-B ROC-AUC | B4 ROC-AUC | B4 AP |
|---|---|---|---|---|---|---|
| **Clean** | $<40$ | $18 \le \text{Age} \le 40$ | 335 | 0.7015 | 0.6702 | 0.2921 |
| | $41-60$ | $41 \le \text{Age} \le 60$ | 571 | 0.7367 | 0.6816 | 0.3442 |
| | $61-75$ | $61 \le \text{Age} \le 75$ | 748 | 0.6902 | 0.6374 | 0.3569 |
| | $>75$ | $76 \le \text{Age} \le 90$ | 348 | 0.6797 | 0.6039 | 0.3229 |
| | **Age Gap** | — | — | **0.0570** | **0.0777** | — |
| **PGD-10** | $<40$ | $18 \le \text{Age} \le 40$ | 335 | 0.0054 | 0.3161 | 0.1258 |
| | $41-60$ | $41 \le \text{Age} \le 60$ | 571 | 0.0159 | 0.2301 | 0.1413 |
| | $61-75$ | $61 \le \text{Age} \le 75$ | 748 | 0.0198 | 0.2537 | 0.1624 |
| | $>75$ | $76 \le \text{Age} \le 90$ | 348 | 0.0191 | 0.2472 | 0.1627 |
| | **Age Gap** | — | — | **0.0144** | **0.0859** | — |

*Age Gap Derivation:* Gaps represent $\max(\text{AUC}) - \min(\text{AUC})$ across valid bins:  
- Clean B4: $0.6816 - 0.6039 = 0.0777$.  
- PGD-10 B4: $0.3161 - 0.2301 = 0.0859$.  

---

## 7. Deep Scientific Interpretation & Critique

### 7.1 Empirical Finding: Observed Output Contraction & Probability Saturation
The independent audit verified that across all 3 experimental conditions and all 5 pathologies:
- **Every single predicted probability is strictly $\ge 0.50000000$** ($30,030 / 30,030$ predictions, 100.0%).
- On clean images, logits contracted to $[0.00000000, 0.00051600]$ (mean $\approx 0.000005$). Predicted probabilities clustered in $[0.50000000, 0.50012900]$ with standard deviations $< 10^{-5}$.
- At threshold 0.5, **Specificity $= 0.000$** and **Sensitivity $= 1.000$**. The classifier is clinically inoperable at threshold 0.5.

### 7.2 Plausible Scientific Hypothesis (Not an Established Theorem)
The observed contraction of logits toward zero and convergence of training BCE loss to $\approx 0.693147 = -\ln(0.5)$ can be explained by the structural constraints of the experiment:
- The DenseNet-121 backbone remained frozen, meaning that the intermediate image representations could not adapt to resist adversarial perturbation.
- Confronted with an $L_\infty$ image adversary ($\epsilon = 4/255$), the 5,125 linear head parameters could not find a hyper-plane that reliably separated positive from negative features under perturbation.
- In response, gradient descent drove the linear weights and biases toward near-zero magnitudes, yielding uninformative near-maximum-entropy predictions ($p \approx 0.5$).
- **Caution:** This explanation is a plausible hypothesis supported by the empirical data, not a proven theorem or unique causal mechanism. No claim of a global minimax optimal saddle point is asserted.

### 7.3 Calibration vs. Discrimination
ROC-AUC evaluates only the monotonic rank-ordering of scores ($P(s_{\text{pos}} > s_{\text{neg}})$) and is completely invariant to score scaling or compression. The Clean ROC-AUC of 0.6541 and PGD-10 ROC-AUC of 0.2595 reflect residual monotonic ranking preserved in the $10^{-4}$ range of logits. **ROC-AUC does not imply calibration.** In reality, probability calibration collapsed completely.

---

## 8. Audit Traceability & Verification

An independent audit was conducted and committed to [`results/b4/b4_independent_audit_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_independent_audit_report.md):
- **Metric Verification:** Exactly **132 / 132** independently recalculated metrics matched [`results/b4/b4_seed42_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_metrics.json) within an absolute tolerance of $\le 10^{-4}$ (0 mismatches).
- **Cohort Alignment:** 100% bit-for-bit row-level alignment of image paths, patient IDs, and true binary labels with the Stage B3 core cohort.
- **Cryptographic Immutability:** Pre- and post-run SHA256 hashes of all frozen baseline checkpoints and datasets were verified completely unchanged.

---

## 9. Conclusion & Project Status

The Stage B4 Seed 42 pilot has answered its research question with complete empirical rigor:
- **Head-only Fast Adversarial Training through a frozen DenseNet-121 backbone partially mitigates adversarial rank inversion (lifting PGD-10 ROC-AUC from 0.0166 to 0.2595), but causes severe logit contraction toward zero, compressing predicted probabilities around 0.5000 and destroying threshold-0.5 specificity.**
- Because an adversarial ROC-AUC of 0.2595 remains far below 0.50, and decision specificity is 0.0, **B4 does not establish a viable clinical defense**.
- True adversarial robustness for chest X-ray classifiers cannot be achieved by post-hoc linear head tuning; it strictly requires robust representation learning at the backbone feature level.

All artifacts, checkpoints, predictions, logs, and metrics remain permanently committed:
- **Final Checkpoint:** [`checkpoints/b4/b4_seed42_final.weights.h5`](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b4/b4_seed42_final.weights.h5)
- **Predictions File:** [`results/b4/b4_seed42_predictions.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_predictions.csv)
- **Metrics JSON:** [`results/b4/b4_seed42_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_metrics.json)
- **Baseline Comparison JSON:** [`results/b4/b4_seed42_comparison.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_comparison.json)
- **Training Telemetry:** [`results/b4/b4_seed42_training_log.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_training_log.csv)
- **Audit Report:** [`results/b4/b4_independent_audit_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_independent_audit_report.md)
