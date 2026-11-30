# FARMUR-CXR — Stage 3B Executive Summary (Multi-Step PGD-5 Mixed-Loss Pilot)

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3B (Seed 42 Controlled Extension — Model E)
**Author:** Computational Research Engineer & Auditor (Antigravity)
**Export Package:** `research_exports/stage_3b_pgd_training.zip`

---

## 1. Mission & Controlled Design

Stage 3A-P0 proved that once the double-sigmoid defect was repaired, partially unfreezing four DenseBlock 4 Conv2D layers (`328,709` trainable parameters, all `121` BatchNorm layers frozen) preserved clean accuracy (`0.7023–0.7059` Core Test ROC-AUC), yet single-step Fast-AT (Model D) failed under white-box attacks (`PGD-10 ROC-AUC = 0.0296`).

**Stage 3B** tested whether replacing Model D's single-step adversary with a **5-step iterative PGD adversary** ($\epsilon = 4/255$, $\alpha = 2/255$, uniform random init in $[-\epsilon, +\epsilon]$, 5 ascent steps) under the identical partially unfrozen architecture, B2-B Seed 42 initialization, two-rate RMSprop (`head_lr=1e-4`, `backbone_lr=1e-5`), batch size 16, 400-step budget, and `0.5 * L_clean + 0.5 * L_adv` mixed-loss objective (**Model E**) improves pixel-space adversarial robustness.

---

## 2. Preflight, Training Execution & Checkpoint Selection

- **Mandatory Preflight (`ARCHITECTURE_VALIDATION.csv`):** Passed `7/7` checks prior to training, including baseline sample probability equivalence (`diff <= 3.62e-7` vs. Stage 2B), Model E B2-B initialization identity (`0.0`), linear head structural assertion & raw sigmoid B0 rejection, monotonic PGD-5 ascent (`0.3735 -> 3.6589`, $L_\infty = 0.015686$), 121-BN & earlier-conv invariance (`0.0`), checkpoint save/reload identity (`0.0`), and a real 20-batch PGD-5 benchmark (`9.672 s/batch`, projecting `~70.83 min` > 30-min `AGENTS.md` threshold — user approval obtained before launching).
- **Measured Runtime & Memory (`TRAINING_RESULTS.csv`):**
  - Training step time (400 batches): **70.66 minutes** (`4,239.61 s`).
  - Total wall time (including periodic clean + PGD-10 dev diagnostics): **78.52 minutes** (`4,711.16 s`).
  - Peak RSS: `3,892.62 MB` (within 8.0 GB M1 RAM).
- **Development-Only Checkpoint Selection (`DEVELOPMENT_DIAGNOSTICS.csv`):**
  - Confirmed all 5 pathologies had both positive and negative cases in `dev[:64]` (29 patients) and `dev[:128]` (54 patients).
  - Clean dev ROC-AUC drifted downward across training (`0.7113 [step 0] -> 0.7023 [100] -> 0.6905 [200] -> 0.6822 [300] -> 0.6758 [400]`) while dev PGD-10 ROC-AUC also declined (`0.0334 [0] -> 0.0194 [100] -> 0.0136 [200] -> 0.0103 [300] -> 0.0083 [400]`).
  - Applying the predeclared dev-only rule (`dev_clean_roc_auc >= 0.65`, `dev_logit_std >= 0.20`, `dev_prob_std >= 0.05` $\to$ max `dev_pgd10_roc_auc`) selected **Step 100** (`model_E_seed42_selected.weights.h5`).

---

## 3. Authoritative Five-Model Evaluation Summary (Full Float Precision)

| Model | Core Test AUC ($N=2,002$) | Expert Val AUC ($N=202$) | Subset Clean AUC ($N=500$) | FGSM AUC ($\epsilon=4/255$) | PGD-10 AUC ($\epsilon=4/255$) | PGD-10 BCE Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** (Frozen BCE) | `0.706149` | `0.770633` | `0.704055` | `0.059910` | `0.046135` | `5.755184` |
| **Model B** (Frozen Fast-AT) | `0.705514` | `0.777638` | `0.700511` | `0.053127` | `0.045081` | `5.352942` |
| **Model C** (Unfrozen BCE) | `0.705858` | `0.779341` | `0.702675` | `0.062822` | `0.047591` | `5.847499` |
| **Model D** (Unfrozen Fast-AT) | `0.702323` | `0.774024` | `0.698983` | `0.041444` | `0.029597` | `4.887787` |
| **Model E** (Unfrozen PGD-5) | **`0.702854`** | **`0.764160`** | **`0.701828`** | **`0.043714`** | **`0.023296`** | `4.891793` |

---

## 4. Conclusions & Recommendation

1. **Multi-Step PGD-5 Did NOT Improve Adversarial Robustness:** Model E suffered severe white-box inversion under both FGSM (`0.0437`) and PGD-10 (`0.0233`, F1@devopt `0.0000`), performing statistically worse under PGD-10 than Model D (`-0.006262`, Phipson-Smyth `p < 0.0020`, `0/1,000` crossed 0) and Model C (`-0.024101`, `p < 0.0020`).
2. **Clean Preservation Without Collapse:** Model E retained Core Test clean ROC-AUC (`0.7029` vs. Model D `0.7023`, `p = 0.7952`), healthy GAP variance (`0.1529` at selected step 100), and unbounded logits (`[-6.691, 1.919]`), though Expert Validation clean AUC declined modestly (`0.7642` vs. Model C `0.7793`, `p = 0.0100`).
3. **No Gradient Masking:** PGD-10 escalated Model E's loss cleanly (`0.4561 -> 4.8918`) and inverted predictions (`ROC-AUC = 0.0233`), confirming true white-box vulnerability.
4. **Recommendation Against Five-Seed Replication:** Five-seed replication of this identical partial-backbone mixed-loss PGD-5 configuration (~79 min/seed) is **not justified**. Leaving 95.3% of DenseNet-121's earlier layers frozen under `backbone_lr = 1e-5` with 50/50 clean/adv BCE fails to defend against pixel-space perturbations even with iterative 5-step PGD generation.
