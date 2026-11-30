# FARMUR-CXR — Stage 3B: Controlled Experimental Protocol (Multi-Step PGD-Based Training)

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3B (Seed 42 Controlled Pilot — Model E)
**Predeclared Date:** November 2026

---

## 1. Objective & Scientific Question

Stage 3A-P0 established that partially unfreezing four DenseBlock 4 Conv2D layers preserves clean discrimination (`0.7023–0.7059` Core Test ROC-AUC; `0.7740–0.7793` Expert Validation ROC-AUC) without representation collapse, yet single-step Fast-AT (Model D) failed to prevent white-box adversarial inversion (`PGD-10 ROC-AUC = 0.0296`).

**Stage 3B Hypothesis:**
Does replacing the single-step Fast-AT adversary in Model D with a stronger **5-step iterative PGD adversary** ($\epsilon = 4/255$, $\alpha = 2/255$, uniform random init) improve white-box adversarial robustness under the exact same partially unfrozen DenseNet-121 backbone, initialization, mixed-loss weighting, and optimization budget?

---

## 2. Five-Arm Controlled Comparison (Seed 42)

All five models use Stage 2B/3A-P0's verified linear-logit DenseNet-121 architecture (`Dense(5, activation=None, name='linear_head')` attached directly to `global_average_pooling2d`, feeding `tf.nn.sigmoid_cross_entropy_with_logits` during training/attacks and single `tf.nn.sigmoid` during probability conversion):

| Model ID | Backbone Trainability | Initialization Source | Training Objective | Checkpoint Source |
| :--- | :--- | :--- | :--- | :--- |
| **Model A** | Frozen (5,125 head params) | B0 + B2-B Seed 42 | Standard BCE | `checkpoints/b2/b2_b_seed42_step23880.weights.h5` |
| **Model B** | Frozen (5,125 head params) | B0 + B2-B Seed 42 | Stage 2B Fast-AT (1-step) | `checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5` |
| **Model C** | 4 DenseBlock 4 Convs + Head (328,709 params) | B0 + B2-B Seed 42 | Standard BCE | `research_improvements/stage_3a_corrected/checkpoints/model_C_corrected_seed42_final.weights.h5` |
| **Model D** | 4 DenseBlock 4 Convs + Head (328,709 params) | B0 + B2-B Seed 42 | Stage 2B Fast-AT (1-step, 50/50 mixed BCE) | `research_improvements/stage_3a_corrected/checkpoints/model_D_corrected_seed42_final.weights.h5` |
| **Model E (NEW)** | 4 DenseBlock 4 Convs + Head (328,709 params) | **B0 + B2-B Seed 42** | **PGD-5 Mixed BCE (5-step, 50/50 mixed BCE)** | `research_improvements/stage_3b/checkpoints/model_E_seed42_selected.weights.h5` |

### Exact Trainable Layers for Model E
- **Unfrozen (328,709 parameters):** `conv5_block15_1_conv`, `conv5_block15_2_conv`, `conv5_block16_1_conv`, `conv5_block16_2_conv`, and `linear_head`.
- **Strictly Frozen:** All 116 earlier Conv2D layers and all 121 `BatchNormalization` layers (`trainable=False`, inference mode `training=False`).

---

## 3. Controlled Multi-Step Training Objective (Model E)

- **Training Cohort:** `data/splits/b4_train_cohort_3200.csv` (3,200 frontal radiographs, 1,007 patients).
- **Seed & Shuffling:** Seed `42`; deterministic per-epoch permutation `np.random.RandomState(42 + epoch * 1000)` (identical sample order to Stage 3A-P0 Models C and D).
- **Optimization Budget:** 2 epochs, batch size `16`, `400` optimizer updates. Do **not** extend automatically if results are disappointing.
- **Optimizers:** Two-rate `tf_keras.optimizers.legacy.RMSprop` (`head_lr = 1e-4`, `backbone_lr = 1e-5`, `rho = 0.9`, `epsilon = 1e-7`).
- **Inner Adversary (PGD-5):**
  - Random initialization: $\delta_0 \sim \mathcal{U}(-4/255, +4/255)$, $x^{(0)} = \text{clip}(x + \delta_0, 0, 1)$.
  - 5 gradient ascent iterations with step size $\alpha = 2/255 \approx 0.00784314$:
    $$x^{(t+1)} = \text{clip}_{[0,1]}\!\left(\Pi_{\| \cdot - x \|_\infty \le \epsilon}\!\left(x^{(t)} + \alpha \cdot \text{sign}\left(\nabla_{x^{(t)}} \mathcal{L}_{\text{BCE}}(f_\theta(x^{(t)}), y)\right)\right)\right)$$
  - Perturbation budget: $\epsilon = 4/255 \approx 0.01568627$.
- **Outer Mixed Loss:**
  $$\mathcal{L}_{\text{total}} = 0.5 \, \mathcal{L}_{\text{BCE}}(f_\theta(x), y) + 0.5 \, \mathcal{L}_{\text{BCE}}(f_\theta(x^{(5)}), y)$$
- **Methodological Clarification:** Keeping the exact 50/50 mixed clean+adversarial BCE objective isolates single-step Fast-AT (Model D) vs. 5-step PGD generation (Model E). This multi-step PGD-based mixed-loss protocol is **not** automatically equivalent to 100%-adversarial Madry PGD-AT or KL-regularized TRADES.

---

## 4. Predeclared Development-Only Checkpoint Selection Rule

Candidate checkpoints are saved at optimizer steps `100`, `200` (Epoch 1 end), `300`, and `400` (Epoch 2 end). Each candidate is evaluated strictly on the patient-disjoint development calibration split (`data/splits/dev_calibration_1000.csv`):
- Clean dev metrics on the first `128` dev images (`dev_clean_roc_auc`, `dev_logit_std`, `dev_prob_std`, `dev_gap_feat_var`).
- PGD-10 dev metrics on the first `64` dev images ($\epsilon = 4/255$, $\alpha = 1/255$, deterministic init `seed = 42000 + i`).

**Selection Criterion (Predeclared Before Training):**
1. **Eligibility Gate:** `dev_clean_roc_auc >= 0.65`, `dev_logit_std >= 0.20`, and `dev_prob_std >= 0.05` (preventing selection of a collapsed/degenerate checkpoint).
2. **Primary Selector:** Among eligible checkpoints (`steps 100, 200, 300, 400`), select the checkpoint maximizing `dev_pgd10_roc_auc` (ties broken by highest `dev_clean_roc_auc`).
3. **Fallback:** If no candidate passes eligibility, select the last non-NaN checkpoint (step 400) and report clean/stability degradation candidly.
4. Neither Internal Core Test ($N=2,002$) nor CheXpert Expert Validation ($N=202$) nor Adversarial Subset ($N=500$) may influence checkpoint selection or decision thresholds.

---

## 5. Matched Full-Precision Evaluation & Statistical Rules

- **Full-Precision Computing:** Store and compute all ROC-AUC, PR-AUC, F1, calibration, and bootstrap metrics directly from unrounded float arrays (never from 6-decimal rounded CSV strings).
- **Primary Comparisons:** `Model E vs Model D` (multi-step PGD vs. single-step Fast-AT) and `Model E vs Model C` (PGD mixed-loss vs. standard BCE fine-tuning).
- **Stronger Verification Gate:** If Model E achieves credible PGD-10 improvement (`dev/subset PGD-10 ROC-AUC > 0.25` with `Clean ROC-AUC > 0.60`, or `E - D > +0.05` on PGD-10), trigger white-box **PGD-20 with 3 random restarts** ($\epsilon = 4/255$, $\alpha = 1/255$) and inspect attack-loss escalation for gradient masking.
- **Bootstrap Resolution:** Compute 1,000-resample patient-clustered bootstrap confidence intervals and Phipson-Smyth `+1`-corrected two-sided p-values $p = \min(1, 2 (k + 1) / (B + 1))$, never reporting `p = 0.000`.
