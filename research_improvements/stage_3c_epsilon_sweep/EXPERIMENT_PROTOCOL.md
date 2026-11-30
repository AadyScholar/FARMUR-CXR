# FARMUR-CXR Stage 3C: Predeclared Experiment Protocol

## 1. Scope & Multi-Seed Disclaimer

> **Exploratory Seed 42 Comparison:** Stage 3A-P0, Stage 3B, and Stage 3C were conducted using Seed 42 only. Their results are exploratory fixed-checkpoint comparisons, not multi-seed evidence. Earlier five-seed frozen-backbone experiments (Stage 2C / Stage 2E, Models A & B across Seeds 42–46) are separate.

No retraining, fine-tuning, or checkpoint modification is performed in Stage 3C. All historical Stage 2B, 2C, 2E, 3A, 3A-P0, and 3B artifacts remain untouched.

---

## 2. Evaluated Checkpoints (Seed 42)

All five models share the `DenseNet-121` backbone initialized from `FARMUR_CXR_B0.keras`, with the final sigmoid `dense` layer replaced by a linear logit head `Dense(5, activation=None, name="linear_head")` attached directly to `global_average_pooling2d`, and all 121 `BatchNormalization` layers strictly frozen (`trainable=False`).

| Model ID | Architecture / Trainable Policy | Training Objective | Authoritative Seed 42 Checkpoint |
| :--- | :--- | :--- | :--- |
| `ModelA` | Frozen DenseNet-121 + `linear_head` (5,125 params) | Standard BCE on logits (B2-B) | `checkpoints/b2/b2_b_seed42_step23880.weights.h5` |
| `ModelB` | Frozen DenseNet-121 + `linear_head` (5,125 params) | Corrected Fast-AT, $\epsilon=4/255$ (Stage 2B/2C) | `checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5` |
| `ModelC` | Unfrozen 4 Block-4 Convs + `linear_head` (328,709 params) | Standard BCE on logits (Stage 3A-P0) | `research_improvements/stage_3a_corrected/checkpoints/model_C_corrected_seed42_final.weights.h5` |
| `ModelD` | Unfrozen 4 Block-4 Convs + `linear_head` (328,709 params) | Corrected Fast-AT, $\epsilon=4/255$ (Stage 3A-P0) | `research_improvements/stage_3a_corrected/checkpoints/model_D_corrected_seed42_final.weights.h5` |
| `ModelE` | Unfrozen 4 Block-4 Convs + `linear_head` (328,709 params) | 0.5 Clean + 0.5 PGD-5 Mixed BCE, $\epsilon=4/255$ (Stage 3B Step 100 selected) | `research_improvements/stage_3b/checkpoints/model_E_seed42_selected.weights.h5` |

---

## 3. Non-Bypassable Validation Contract

Prior to any inference, training, or adversarial optimization, every model passes `validate_model_contract(...)` in `research_improvements/stage_3a_corrected/scripts/model_utils.py`, verifying:

1. Final layer is `keras.layers.Dense(5, activation='linear')` directly consuming `global_average_pooling2d`, with zero hidden probability activations downstream.
2. `tf.nn.sigmoid_cross_entropy_with_logits` matches $\text{softplus}(z) - y z$ within $10^{-6}$ and diverges from sigmoid-compressed inputs.
3. Logits span unbounded negative/positive values on real CXR probes (`min_logit < 0`) and single-sigmoid conversion never exhibits double-sigmoid compression (`[0.5, 0.731059]`).
4. Exact trainable layer allowlist, 121 frozen BN layers (`delta = 0.0` moving mean/variance), finite non-zero input and trainable-parameter gradients.
5. Checkpoint save/reload logit identity ($\le 10^{-6}$) and Stage 2B/Stage 2E manifest alignment for `ModelA` and `ModelB`.

Loss computation and logit-to-probability conversion in active scripts go through `validated_bce_with_logits(...)` and `validated_logits_to_probs(...)`.

---

## 4. Matched Cohort & Operating Thresholds

- **Cohort:** `data/splits/b3_core_subset_500.csv` ($N = 500$ frontal chest X-rays, $166$ unique patients, stratified from Internal Core Test `b3_core_cohort_2002.csv`, patient-disjoint from training and dev calibration splits).
- **Pathologies ($K = 5$):** `Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Pleural Effusion`.
- **Operating Thresholds:**
  - Primary dev-calibrated F1-optimal thresholds frozen from Stage 3B (`research_improvements/stage_3b/manifests/dev_thresholds_stage3b.json`).
  - Secondary universal reference threshold $0.50$ across all classes.

---

## 5. Adversarial $\epsilon$-Sweep Protocol

Evaluated at exact pixel scale $[0, 1]$ (`float32` tensors; full-precision `float64` probabilities and logits recorded unrounded in Stage 3C manifests):

- **$\epsilon = 0$ (Clean Reference):** Standard forward pass (`training=False`), verifying exact clean parity with Stage 3B.
- **$\epsilon \in \{1/255, 2/255, 4/255\}$:**
  - **FGSM:** Single-step $L_\infty$ ascent on `validated_bce_with_logits` with step size $\epsilon$, projected onto $[x - \epsilon, x + \epsilon] \cap [0, 1]$.
  - **PGD-10:** Uniform random initialization $\delta_0 \sim \mathcal{U}(-\epsilon, +\epsilon)$ using deterministic sample seed `42000 + sample_idx`, clipped to $[0, 1]$, followed by 10 projected ascent steps with step size $\alpha = \epsilon / 4$, constrained to $[x - \epsilon, x + \epsilon] \cap [0, 1]$.
- **Invariants enforced per batch:**
  - $\max \|x_{\text{adv}} - x\|_\infty \le \epsilon + 10^{-6}$, pixel range $\subseteq [0, 1]$, and PGD-10 loss strictly exceeds clean loss for all $\epsilon > 0$.
  - $\epsilon = 4/255$ results cross-checked against `research_improvements/stage_3b/manifests/adversarial_subset_predictions_stage3b.csv`.

---

## 6. Conditional Confirmatory PGD-20 Trigger

If `ModelE` outperforms `ModelC` by at least **+0.010** macro PGD-10 ROC-AUC at $\epsilon = 1/255$ or $\epsilon = 2/255$, confirmatory **PGD-20 with 3 random restarts** ($\alpha = \epsilon/4$, deterministic restart noise seeds, retaining the worst-case highest-loss adversarial example per image) will be executed on BOTH `ModelE` and `ModelC` at the qualifying $\epsilon$ level(s) to rule out step-count insufficiency or gradient masking.

---

## 7. Statistical Inference Protocol

- **Patient-Clustered Paired Bootstrap CIs:** Resample $166$ patient clusters with replacement ($B = 1{,}000$, fixed RNG seed 42), keeping only resamples containing both positive and negative instances across all 5 pathologies, and compute paired percentile 95% confidence intervals for `ModelE - ModelC`, `ModelE - ModelD`, `ModelE - ModelA`, `ModelD - ModelC`, `ModelC - ModelA`, and `ModelB - ModelA`. Bootstrap proportions are **never** labeled Phipson–Smyth permutation $p$-values.
- **Paired Patient-Level Permutation / Randomization Tests:** Compute per-patient cluster-mean losses (`bce_loss`), Brier scores, F1 scores, and patient-level rank/margin discrimination metrics or paired cluster sign-flip randomization ($B_{\text{perm}} = 1{,}999$) swapping paired model predictions identically at the patient-cluster level, reporting Monte Carlo two-sided exact $p$-values $(k + 1) / (B_{\text{perm}} + 1)$ alongside effect sizes.
