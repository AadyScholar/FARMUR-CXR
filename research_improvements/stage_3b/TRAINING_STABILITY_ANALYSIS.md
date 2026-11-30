# FARMUR-CXR — Stage 3B: Model E Training Stability & Diagnostics Analysis

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3B (Seed 42 PGD-5 Mixed-Loss Pilot — Model E)
**Source Files:** `TRAINING_RESULTS.csv`, `DEVELOPMENT_DIAGNOSTICS.csv`, `manifests/model_E_seed42_training_log.csv`, `manifests/model_E_seed42_summary.json`

---

## 1. Training Configuration & Resource Execution

Model E was trained using the repaired Stage 2B/3A-P0 linear-logit DenseNet-121 architecture (`328,709` trainable parameters across `conv5_block15_{1,2}_conv`, `conv5_block16_{1,2}_conv`, and `linear_head`; all `121` BatchNormalization layers and `116` earlier Conv2D layers strictly frozen) initialized from B2-B Seed 42 (`CKPT_A`).

- **Inner Adversary:** 5-step $L_\infty$ PGD ($\epsilon = 4/255$, $\alpha = 2/255$, uniform random init in $[-\epsilon, +\epsilon]$, pixel clip $[0, 1]$).
- **Outer Mixed Loss:** $0.5 \, \mathcal{L}_{\text{BCE}}(f_\theta(x), y) + 0.5 \, \mathcal{L}_{\text{BCE}}(f_\theta(x^{(5)}), y)$.
- **Actual Training Step Runtime:** **70.66 minutes** (`4,239.61 s` across 400 batches, `~10.60 s/batch` average including warmup).
- **Total Wall Runtime (incl. Dev Checks):** **78.52 minutes** (`4,711.16 s`).
- **Peak Memory RSS:** `3,892.62 MB` (within 8.0 GB M1 budget).
- **Invariance & Update Checks:** Post-training verification confirmed `conv1/conv`, `conv5_block14_2_conv`, `bn`, and `conv5_block16_1_bn` moving stats changed by `0.00000000`, while all 6 trainable parameter tensors updated (`||ΔW||` = `0.2394`, `0.1584`, `0.2658`, `0.1832` for the 4 conv kernels; `0.6541` and `0.0048` for `linear_head` kernel and bias).

---

## 2. Step-by-Step Optimization & Representation Diagnostics

All technical-failure stop guards remained clean throughout all 400 steps: zero NaN/Inf values, zero non-positive gradient norms, and `max_adv_delta_linf = 0.0156863` ($\le 4/255 + 10^{-6}$).

| Step | Window Clean Loss | Window Adv Loss | Window Total Loss | Head Grad Norm | Backbone Grad Norm | Dev Clean Loss | Dev PGD-10 Loss | Dev Clean AUC | Dev PGD-10 AUC | Dev Logit Std | Dev GAP Var | Dev Prob Range |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | — | — | — | — | — | `0.3959` | `5.6330` | `0.7113` | `0.0334` | `1.4795` | `0.1571` | `[0.0028, 0.8632]` |
| **50** | `0.4531` | `3.5214` | `1.9872` | `1.8808` | `2.3511` | `0.3960` | — | `0.7085` | — | `1.2932` | `0.1546` | `[0.0034, 0.7762]` |
| **100** | `0.4760` | `3.2883` | `1.8822` | `1.9191` | `1.8177` | `0.4009` | `4.8247` | **`0.7023`** | **`0.0194`** | `1.1437` | `0.1529` | `[0.0045, 0.7081]` |
| **150** | `0.4607` | `3.0158` | `1.7382` | `1.9435` | `1.5732` | `0.4029` | — | `0.6955` | — | `1.1351` | `0.1520` | `[0.0046, 0.6881]` |
| **200** | `0.4665` | `2.9536` | `1.7100` | `1.7990` | `1.4500` | `0.4027` | `4.3892` | `0.6905` | `0.0136` | `1.0950` | `0.1513` | `[0.0065, 0.6760]` |
| **250** | `0.4775` | `2.8660` | `1.6717` | `1.8811` | `1.4324` | `0.4028` | — | `0.6865` | — | `1.0888` | `0.1511` | `[0.0058, 0.6852]` |
| **300** | `0.4641` | `2.7385` | `1.6013` | `1.7059` | `1.2889` | `0.4089` | `4.0520` | `0.6822` | `0.0103` | `1.1263` | `0.1510` | `[0.0048, 0.6589]` |
| **350** | `0.4593` | `2.6359` | `1.5476` | `1.7000` | `1.2729` | `0.4082` | — | `0.6803` | — | `1.0468` | `0.1508` | `[0.0066, 0.6428]` |
| **400** | `0.4635` | `2.5326` | `1.4981` | `1.7199` | `1.2820` | `0.4096` | `3.7696` | `0.6758` | `0.0083` | `1.0411` | `0.1509` | `[0.0056, 0.6577]` |

---

## 3. Diagnostic Interpretation & Checkpoint Selection

1. **No Catastrophic Overfitting (in the classic sudden-jump sense) or Collapse, Yet Monotonic Clean & Attacked AUC Drift:**
   - Batch clean loss stayed steady (`~0.453–0.477`), while batch adversarial PGD-5 loss decreased smoothly (`3.5214 -> 2.5326`) and dev PGD-10 loss declined monotonically (`5.6330 -> 3.7696`).
   - GAP feature variance stayed stable (`0.1571 -> 0.1509`, `-3.9%`) and `dev_logit_std` remained healthy (`1.4795 -> 1.0411`), confirming **neither feature collapse nor output saturation** occurred (`dev_sat_high_frac = 0.0` at all steps; `dev_sat_low_frac` fell from `0.0344` to `0.0016`).
   - However, **both** `dev_clean_roc_auc` (`0.7113 -> 0.6758`) and `dev_pgd10_roc_auc` (`0.0334 -> 0.0083`) drifted steadily downward! Stronger PGD-5 mixed-loss updates pushed positive tail logits downward (`dev_logit_max: 1.8424 -> 0.6532`, `dev_prob_max: 0.8632 -> 0.6577`), reducing BCE loss magnitude under attack without creating robust feature separation.
2. **Predeclared Development-Only Checkpoint Selection:**
   - All four intermediate candidate checkpoints (`steps 100, 200, 300, 400`) satisfied the predeclared eligibility gate (`dev_clean_roc_auc >= 0.65`, `dev_logit_std >= 0.20`, `dev_prob_std >= 0.05`).
   - Applying the primary selector (`max dev_pgd10_roc_auc` among eligible candidates) selected **Step 100** (`model_E_seed42_selected.weights.h5`: `dev_clean_roc_auc = 0.702331`, `dev_pgd10_roc_auc = 0.019420`) without inspecting any test or expert validation labels.
3. **Implication for Longer Schedules:** Because both clean discrimination and attacked ranking deteriorated monotonically from step 100 through step 400, extending this protocol beyond 2 epochs / 400 steps would likely worsen clean accuracy without fixing adversarial inversion.
