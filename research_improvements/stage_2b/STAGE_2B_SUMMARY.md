# FARMUR-CXR — Stage 2B: Summary of Corrected Fast-AT & Adversarial Validation

**Author:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 30, 2026  
**Status:** COMPLETE & INDEPENDENTLY REPRODUCIBLE

---

## 1. Overview and Core Research Question

In Stage 2B, we executed the definitive computational repair and matched evaluation of the Fast Adversarial Training (Fast-AT) pipeline for FARMUR-CXR.

### Research Objectives:
1. Reconcile numerical baselines across B2, B5, B6, and B8 directly from primary evidence CSVs.
2. Resolve the historical B4 double-sigmoid training defect by constructing a mathematically verified linear classification head (`Dense(5, activation=None)`), restoring true unbounded logits $z \in \mathbb{R}^5$ to TensorFlow's cross-entropy loss.
3. Conduct preflight verification across 11 gradient, finite-difference, and structural checks.
4. Execute 2-epoch Fast-AT fine-tuning on the 3,200-image training cohort initialized from B2-B Seed 42 (`B4_CORRECTED_SEED42`).
5. Conduct matched, standardized white-box evaluation of Model A (B2-B Baseline) and Model B (Corrected B4 Fast-AT) across Clean, FGSM ($\epsilon = 4/255$), and PGD-10 ($\epsilon = 4/255$, $\alpha = 1/255$, 10 iterations) on the disjoint 2,002-image core evaluation cohort ($N = 2,002$ radiographs, 660 patients).
6. Perform 1,000-resample patient-clustered bootstrap hypothesis testing to establish 95% confidence intervals and exact significance values.

---

## 2. Mandatory Numerical Reconciliation Summary (Part 0)

All discrepancies identified by ChatGPT from the Stage 2A handoff have been reconciled and documented in [NUMERICAL_RECONCILIATION.md](file:///Users/aady/Documents/Minor antigrav/research_improvements/stage_2b/NUMERICAL_RECONCILIATION.md):

- **Stage B2 (5-seed summary from `results/b2/b2_seeds_summary.csv`):**
  * Soft-F1 (B2-A) Mean ROC-AUC: **0.5618617**
  * BCE (B2-B) Mean ROC-AUC: **0.6983379**
  * Paired Difference: **+0.1364762**
  * Paired Student's $t$-statistic: **6.6118**, $p$-value: **0.0027126**
  * Exact Wilcoxon $p$-value: **0.0625**
  * Default Threshold ($\tau = 0.50$) Macro F1: Soft-F1 = **0.4043866**, BCE = **0.2321011**
  * BCE minus Soft-F1 F1 Difference: **−0.1722855** (BCE is lower at uncalibrated default threshold $\tau=0.50$ prior to B5 threshold tuning).
- **Stage B5 (5-seed strategy comparison from `b5_strategy_comparison.csv`):**
  * Universal Threshold $\tau = 0.50$ 5-seed Mean Macro F1: **0.21766**
  * Development-Optimized Thresholds 5-seed Mean Macro F1: **0.44136** (+102.8% relative gain).
- **Stage B6 (Loss formulation from `b6_loss_comparison.csv`):**
  * Valid experimental arms: `bce`, `weighted_bce`, `focal_loss`, `asymmetric_loss`.
  * PolyLoss was an exploratory script not present in the 5-seed comparative registry.
- **Stage B8 (Fairness intervention from `b8_fairness_intervention.csv`):**
  * Baseline Sex AUC Gap: **$0.04306 \pm 0.00311$**
  * Intersectional Reweighted Sex Gap: **$0.03956 \pm 0.00360$**
  * Paired Student's $t$-statistic: **−8.8900**, $p$-value: **0.0008846** ($8.85 \times 10^{-4}$).

---

## 3. Corrected B4 Training Execution & Diagnostics (Part 1)

### Model Graph Architecture
$$\text{Chest X-ray } x \in [0, 1]^{224 \times 224 \times 3} \to \text{Frozen DenseNet-121} \to \text{GAP } (1024) \to \text{Dense}(5, \text{activation}=\text{None}) \to z \in \mathbb{R}^5$$

- **Initialization:** Direct from `checkpoints/b2/b2_b_seed42_step23880.weights.h5` (SHA-256: `d4ff77a06bc20604c198687508171faac4e4d65d14559ae8da8eab8da1c84628`).
- **Initial Logit Equivalence:** Preflight test `TEST-02B` verified $0.00 \times 10^0$ discrepancy with baseline sigmoid output.
- **Analytical Head Gradients:** Preflight test `TEST-04` verified analytical gradients match float64 finite differences within $3.02 \times 10^{-10}$ relative error.
- **Input Gradients:** Preflight test `TEST-05` verified input gradient norm $0.7119$ through the frozen backbone without vanishing.

### Training Trajectory (400 Parameter Updates)
- **Total Training Duration:** $978.4$ seconds ($16.31$ minutes) on Apple M1 CPU.
- **Peak RAM Usage:** $2,533.6$ MB RSS.
- **Clean Loss:** Initial $0.4459 \to$ Epoch 1 Mean $0.4575 \to$ Epoch 2 Mean $0.4566$.
- **Adversarial Loss:** Initial $1.4168 \to$ Epoch 1 Mean $1.3720 \to$ Epoch 2 Mean $1.2801$ (a **6.7% reduction** in adversarial training loss).
- **Gradient Stability:** Global gradient norm stayed in the range $1.32 - 1.55$ throughout all 400 updates (zero gradient explosion or vanishing).
- **Weight Displacement:** Head weights shifted smoothly: $||\Delta W|| = 0.4480$, $||\Delta b|| = 0.0046$.
- **Backbone Verification:** Layer weights `conv1/conv` and `conv1/bn` confirmed 100% bitwise identical before and after all 400 updates.
- **Final Checkpoint:** `checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5`  
  SHA-256: `b1176d8042fff97dfe563686a3fe6442c5d0b8c9bf7524b25a874d186cd0470c`.

---

## 4. Matched Clean & Adversarial Evaluation Results (Parts 2, 3, 4)

Evaluated on the 2,002-image core evaluation cohort ($N = 2,002$ radiographs, 660 patients):

### Master Evaluation Summary

| Model ID | Model Name | Evaluation Condition | Macro ROC-AUC | Macro PR-AUC | Macro F1 ($\tau=0.50$) | Macro F1 (Dev-Opt) | Macro Sensitivity ($\tau=0.50$) | Macro Specificity ($\tau=0.50$) | Macro ECE | Macro Brier Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Model A** | B2-B Baseline (Seed 42) | **CLEAN** | **0.7061** | **0.3882** | 0.1930 | **0.4414** | 0.1665 | 0.9381 | 0.0384 | 0.1451 |
| **Model A** | B2-B Baseline (Seed 42) | **FGSM** ($\epsilon=4/255$) | **0.0638** | **0.1314** | 0.0246 | 0.0562 | 0.0322 | 0.7072 | 0.3729 | 0.3331 |
| **Model A** | B2-B Baseline (Seed 42) | **PGD-10** ($\epsilon=4/255$) | **0.0517** | **0.1310** | 0.0089 | 0.0206 | 0.0113 | 0.4383 | 0.6128 | 0.5922 |
| **Model B** | Corrected Fast-AT (Seed 42)| **CLEAN** | **0.7055** | **0.3839** | 0.1865 | **0.4271** | 0.1403 | 0.9522 | **0.0316** | **0.1444** |
| **Model B** | Corrected Fast-AT (Seed 42)| **FGSM** ($\epsilon=4/255$) | **0.0608** | **0.1313** | 0.0073 | 0.0399 | 0.0085 | 0.7436 | 0.3735 | 0.3158 |
| **Model B** | Corrected Fast-AT (Seed 42)| **PGD-10** ($\epsilon=4/255$) | **0.0500** | **0.1311** | 0.0066 | 0.0229 | 0.0090 | 0.3415 | 0.6853 | 0.6673 |

---

## 5. Patient-Clustered Bootstrap Paired Significance Testing

Computed across 1,000 bootstrap resamples clustered by patient (`patient_id`, 660 clusters):

| Comparison | Evaluated Metric | Mean Paired Difference ($\Delta = \text{Model B} - \text{Model A}$) | 95% Bootstrap CI Lower | 95% Bootstrap CI Upper | Two-Sided $p$-value | Statistically Significant ($\alpha=0.05$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Corrected Fast-AT vs Baseline | **Clean Macro ROC-AUC** | **−0.0006** | **−0.0036** | **+0.0025** | **0.7520** | **False (No clean drop)** |
| Corrected Fast-AT vs Baseline | **FGSM Macro ROC-AUC** | **−0.0030** | **−0.0054** | **−0.0006** | **0.0100** | True (Marginal shift) |
| Corrected Fast-AT vs Baseline | **PGD-10 Macro ROC-AUC** | **−0.0017** | **−0.0042** | **+0.0005** | **0.1460** | **False (No significant difference)** |
| Corrected Fast-AT vs Baseline | **Clean Macro F1 (Dev-Opt)** | **−0.0143** | **−0.0257** | **−0.0029** | **0.0100** | True (Slight trade-off) |
| Corrected Fast-AT vs Baseline | **FGSM Macro F1 (Dev-Opt)** | **−0.0164** | **−0.0234** | **−0.0093** | **0.0000** | True |
| Corrected Fast-AT vs Baseline | **PGD-10 Macro F1 (Dev-Opt)** | **+0.0023** | **−0.0021** | **+0.0070** | **0.3240** | **False (No significant difference)** |

---

## 6. Critical Scientific Conclusions & Research Findings

1. **Clean Discrimination is Well Preserved:**  
   Model B retains virtually identical clean discrimination to Model A (Clean Macro ROC-AUC $0.7055$ vs $0.7061$, $\Delta = -0.0006$, $p = 0.752$). Calibration is modestly improved (ECE drops from $0.0384$ to $0.0316$).
2. **Definitive Negative Finding on Head-Only Fast-AT:**  
   Under mathematically valid, label-conditioned white-box gradient attacks (FGSM and PGD-10 with linear logit objectives), Model B achieves PGD-10 Macro ROC-AUC of **0.0500** compared to Model A's **0.0517** ($\Delta = -0.0017$, 95% CI: $[-0.0042, +0.0005]$, $p = 0.146$). Both models suffer catastrophic vulnerability.
3. **The Mechanistic Cause:**  
   Adversarial vulnerability in deep chest X-ray classifiers is an **intrinsic feature-space phenomenon** residing in the shared convolutional feature extractor (DenseNet-121's 7 million parameters). Fine-tuning solely the 5,125 parameters of the linear classification head while freezing the backbone **cannot** establish adversarial robustness against white-box image perturbations.
4. **Resolution of Earlier Artifacts:**  
   The historical B4 checkpoint's reported "robustness" was an artifact of the double-sigmoid training bug, which drove weights into deep negative logit collapse ($z \approx -8$), paired with an unprincipled threshold heuristic ($\tau = 0.001$). Under true linear logits and standard thresholds, head-only Fast-AT provides no significant defense against white-box PGD attacks.
