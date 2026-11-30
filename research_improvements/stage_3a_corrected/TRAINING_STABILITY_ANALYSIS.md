# FARMUR-CXR — Stage 3A-P0: Training Stability & Representation Diagnostics Analysis

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3A-P0 (Repaired Linear-Logit Architecture, Seed 42)
**Source Manifests:** `CORRECTED_TRAINING_RESULTS.csv`, `FEATURE_AND_GRADIENT_DIAGNOSTICS.csv`, `manifests/model_C_corrected_seed42_training_log.csv`, `manifests/model_D_corrected_seed42_training_log.csv`

---

## 1. Optimization Protocol Verification

Both Model C (Standard BCE) and Model D (Stage 2B Fast-AT) were trained for 2 epochs (400 optimizer steps, batch size 16, 3,200 images across 1,007 patients) from identical B2-B Seed 42 initial head weights and identical per-epoch deterministic shuffling (`RandomState(42 + epoch * 1000)`):

- **Trainable Parameters:** `328,709` (`conv5_block15_1_conv`, `conv5_block15_2_conv`, `conv5_block16_1_conv`, `conv5_block16_2_conv`, plus `linear_head`), with all 116 earlier Conv2D layers and all 121 BatchNormalization layers frozen (`training=False`, moving stats verified bitwise invariant `delta = 0.0` post-training).
- **Optimizers:** Two-rate `legacy.RMSprop` (`head_lr = 1e-4`, `backbone_lr = 1e-5`).
- **Fast-AT Budget Compliance (Model D):** Every batch in steps 1–400 verified uniform random initialization in `[-4/255, +4/255]` followed by $\alpha = 5/255$ FGSM ascent and $L_\infty$ projection; measured `max_adv_delta_linf` across all 400 steps was `0.015686` ($\le 4/255 + 10^{-6}$).

---

## 2. Diagnostic Trajectory: Model C vs. Model D

### 2.1 Loss Convergence & Training Stability

| Metric | Model C (Standard BCE) | Model D (Corrected Fast-AT) |
| :--- | :---: | :---: |
| **Epoch 1 Mean Clean Loss** | `0.454669` | `0.458131` |
| **Epoch 2 Mean Clean Loss** | `0.451505` | `0.458199` |
| **Epoch 1 Mean Adv Loss** | N/A | `1.317447` |
| **Epoch 2 Mean Adv Loss** | N/A | `1.193975` |
| **Epoch 1 -> Epoch 2 Total Loss** | `0.454669 -> 0.451505` | `0.887789 -> 0.826087` |
| **Mean Head Gradient Norm** | `1.166650` | `1.395178` |
| **Mean Backbone Gradient Norm** | `1.238782` | `1.193721` |
| **Train Step Time (400 batches)** | `183.47 s (3.06 min)` | `960.99 s (16.02 min)` |
| **Total Wall Time (incl. Dev Diags)** | `1553.1 s (25.89 min)` | `1342.34 s (22.37 min)` |

**Key Observations:**
1. **No Training Instability or Divergence:** Neither Model C nor Model D exhibited NaN/Inf values, gradient explosions, or gradient vanishing. Throughout steps 50–400, 50-step window mean `head_grad_norm` stayed within `[1.103, 1.253]` for Model C and `[1.312, 1.489]` for Model D; `backbone_grad_norm` stayed within `[1.175, 1.313]` for Model C and `[1.042, 1.470]` for Model D.
2. **Smooth Adversarial Loss Reduction in Model D:** Mean window adversarial loss decreased steadily from `1.3758` (steps 1–50) to `1.1508` (steps 351–400), while dev PGD-10 loss declined modestly from `5.6330` (step 0) to `4.9075` (step 400). However, clean loss remained practically constant (`0.4508 -> 0.4537` on batches; `0.3959 -> 0.4041` on the 128-image dev slice).

### 2.2 Distinguishing Feature Collapse, Output Saturation, and Failure of Robustness

Tracking intermediate `global_average_pooling2d` (GAP) features and pre-sigmoid logits at 50-step intervals on the fixed 128-image dev calibration slice cleanly separates failure modes:

| Step | Model C `dev_gap_var` | Model C `dev_logit_std` | Model C `dev_clean_auc` | Model D `dev_gap_var` | Model D `dev_logit_std` | Model D `dev_clean_auc` | Model D `dev_pgd10_auc` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0.157056` | `1.479496` | `0.711271` | `0.157056` | `1.479496` | `0.711271` | `0.033371` |
| **50** | `0.156932` | `1.446082` | `0.714092` | `0.154244` | `1.229471` | `0.711599` | — |
| **100** | `0.156737` | `1.373678` | `0.715262` | `0.152689` | `1.125245` | `0.709876` | `0.030320` |
| **150** | `0.156843` | `1.418525` | `0.714426` | `0.151693` | `1.122628` | `0.705879` | — |
| **200** | `0.156707` | `1.406718` | `0.715485` | `0.150793` | `1.097387` | `0.703597` | `0.028199` |
| **250** | `0.156951` | `1.435908` | `0.717645` | `0.150349` | `1.099875` | `0.702426` | — |
| **300** | `0.157414` | `1.504708` | `0.717920` | `0.150164` | `1.149396` | `0.699559` | `0.025372` |
| **350** | `0.157175` | `1.428503` | `0.718724` | `0.149492` | `1.069220` | `0.697989` | — |
| **400** | `0.157262` | `1.467965` | `0.718475` | `0.149346` | `1.089119` | `0.695291` | `0.023103` |

From these diagnostics, we classify each potential failure mechanism explicitly:

1. **Implementation / Loss Misconfiguration (Historical Stage 3A Only — RESOLVED):** In Stage 3A, double-sigmoid compression pushed Model D's pre-sigmoid logits to `[-39.93, -22.81]` and collapsed probabilities to `0.500000`. In Stage 3A-P0, this bug is completely absent.
2. **Output Saturation (ABSENT in Stage 3A-P0):** Model D's step-400 dev logits span `[-5.2230, +0.9638]` (`mean = -1.7294`, `std = 1.0891`), mapping to calibrated clinical probabilities `[0.0054, 0.7239]` (`mean = 0.1959`, `std = 0.1479`). On Internal Core Test ($N=2,002$), logits span `[-6.5963, +1.9099]` (`std = 1.0761`).
3. **Genuine Feature-Representation Collapse (ABSENT in Stage 3A-P0):** Mean GAP feature variance dropped only slightly by 4.9% in Model D (`0.157056 -> 0.149346`), compared to `0.157262` in Model C. All 4 unfrozen Conv2D layers updated stably (`||ΔW||` between `0.1086` and `0.1827`).
4. **Gradient Masking (ABSENT):** True white-box PGD-10 escalated Model D's BCE loss cleanly from `0.4492` to `4.8878` on the 500-image subset and inverted its ROC-AUC from `0.6990` to `0.0296`, confirming non-obfuscated, exploitable gradients.
5. **Failure of Adversarial Robustness (CONFIRMED):** Under repaired linear-logit training, single-step Fast-AT with 4 unfrozen DenseBlock 4 Conv2D layers preserves clean generalization (`0.7023` on Core Test, `0.7740` on Expert Val) with mild logit shrinkage (`std: 1.419 -> 1.076`), which lowers attacked BCE loss slightly (`4.8878` vs. `5.8475` for Model C), **but fails to prevent white-box adversarial inversion** (`PGD-10 ROC-AUC = 0.0296`, `FGSM ROC-AUC = 0.0414`). Note that lower attacked BCE loss in Model D reflects smaller logit scale, NOT improved ranking discrimination or clinical robustness.
