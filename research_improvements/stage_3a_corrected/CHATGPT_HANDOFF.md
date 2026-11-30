# FARMUR-CXR — Stage 3A-P0: Academic Author Handoff for Master Research Report

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3A-P0 (Critical Architecture Repair & Controlled Seed 42 Rerun)
**Computational Engineer & Auditor:** Antigravity
**Academic Report Author:** ChatGPT
**Export Archive:** `research_exports/stage_3a_corrected.zip`
**Date:** November 2026

---

## 1. Executive Summary for Academic Synthesis

Independent audit by ChatGPT caught a critical **sigmoid-output / logits-loss mismatch (double-sigmoid bug)** in the invalidated Stage 3A experiment (`research_improvements/stage_3a/`), alongside omission of Fast-AT uniform random initialization and $\alpha = 5/255$ projection and a superficial preflight check.

In **Stage 3A-P0**, we repaired the computational graph using Stage 2B's verified linear-logit architecture (`Dense(5, activation=None, name='linear_head')` attached directly to `global_average_pooling2d`), passed a **30/30 Mandatory Baseline Equivalence Gate** matching Stage 2B (`<= 2.98e-8` probability diff) and Stage 2E (`<= 5.26e-6` probability diff), passed a **10/10 Repaired Structural Preflight & Regression Suite** (including a negative regression test rejecting raw `FARMUR_CXR_B0.keras`), and repeated the controlled **Seed 42** partial-backbone experiment (`328,709` trainable parameters across `conv5_block15_{1,2}_conv`, `conv5_block16_{1,2}_conv`, and `linear_head`, with all 121 BatchNormalization layers strictly frozen).

### Key Revised Scientific Findings

1. **Model D Does NOT Collapse Under Repaired Architecture & Loss:**
   - On Internal Core Test ($N=2,002$), corrected Model D achieved **Macro ROC-AUC = `0.702323`** (95% CI `[0.6843, 0.7190]`, vs. Model C `0.705858`, Model B `0.705514`, Model A `0.706149`). The paired clean difference `D - C = -0.003484` is statistically non-significant (`p = 0.152`).
   - On CheXpert Expert Validation ($N=202$), corrected Model D achieved **`0.774024`** (vs. Model C `0.779341`, Model B `0.777638`, Model A `0.770633`).
   - Training diagnostics confirm healthy GAP feature variance (`0.1571 -> 0.1493`), unbounded well-spread logits (`std = 1.0761` on Test), non-vanishing gradient norms, and no output saturation.
2. **Invalidated Stage 3A's `0.5000` Collapse & `0.2440` PGD-10 AUC Were Implementation Artifacts:**
   - Historical Stage 3A Model D did not flatten representations; rather, passing sigmoid outputs into `sigmoid_cross_entropy_with_logits` drove pre-sigmoid logits deeply negative (`mean = -30.11`), compressing $\sigma(\sigma(z)) \to 0.500000$ and attenuating attack gradients.
3. **Partial Backbone Unfreezing + Single-Step Fast-AT Still Fails to Confer Robustness:**
   - Under true white-box FGSM ($\epsilon=4/255$) and PGD-10 ($\epsilon=4/255, \alpha=1/255$) on the 500-image subset, **all four models collapse to near-zero ROC-AUC**:
     - **Model A (Frozen BCE):** Clean `0.7041` $\to$ FGSM `0.0599` $\to$ PGD-10 `0.0461` (Loss: `0.4547 -> 5.7552`)
     - **Model B (Frozen Fast-AT):** Clean `0.7005` $\to$ FGSM `0.0531` $\to$ PGD-10 `0.0451` (Loss: `0.4456 -> 5.3529`)
     - **Model C (Unfrozen BCE):** Clean `0.7027` $\to$ FGSM `0.0628` $\to$ PGD-10 `0.0476` (Loss: `0.4449 -> 5.8475`)
     - **Model D (Unfrozen Fast-AT):** Clean `0.6990` $\to$ FGSM `0.0414` $\to$ PGD-10 `0.0296` (Loss: `0.4492 -> 4.8878`)
   - Paired patient-clustered bootstrap comparisons show Model D performed statistically *worse* than both Model C (`D - C = -0.017839`, 95% CI `[-0.0237, -0.0121]`, `p = 0.000`) and Model B (`D - B = -0.015303`, 95% CI `[-0.0199, -0.0111]`, `p = 0.000`) under PGD-10. While Model D had slightly lower attacked loss (`4.8878` vs. `5.8475` for C), this reflects slight logit-scale shrinkage (`logit_std = 1.076` vs. `1.404`), NOT improved robustness.
   - Because neither Model C nor Model D exceeded `0.30` PGD-10 ROC-AUC, the conditional PGD-20 multi-restart verification gate did not trigger (true PGD-10 already bypassed any potential masking).
4. **Recommendation on Five-Seed Replication: DO NOT REPLICATE (Seed 42 Config Only):**
   - A single-seed experiment does **not** prove deterministic failure across all seeds or all possible adversarial training algorithms. However, five-seed replication of this exact configuration (`4` Conv2D layers, `backbone_lr = 1e-5`, 2-epoch single-step Fast-AT) is **not justified**: Seed 42 cleanly showed no robustness gain (`PGD-10 = 0.0296`, worse than Model B and Model C), and repeating weak single-step hyperparameters across Seeds 43–46 would expend ~90 minutes of M1 compute without testing a viable defense (such as multi-step PGD-AT or broader backbone adaptation with TRADES/logit regularization).

---

## 2. Authoritative Results Tables (All Traceable to CSVs)

### Table 1: Clean Generalization (`CLEAN_EVALUATION.csv`)

| Model | Cohort | Macro ROC-AUC (95% CI) | Macro PR-AUC | F1 (@0.50) | F1 (Dev-Opt) | Spec (@0.50) | ECE | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | Core Test ($N=2,002$) | `0.706149` [`0.6884, 0.7233`] | `0.388206` | `0.193012` | `0.441396` | `0.938051` | `0.038443` | `0.145075` |
| **Model B** | Core Test ($N=2,002$) | `0.705514` [`0.6874, 0.7223`] | `0.383944` | `0.186454` | `0.440979` | `0.952150` | `0.031642` | `0.144388` |
| **Model C** | Core Test ($N=2,002$) | `0.705858` [`0.6872, 0.7236`] | `0.387767` | `0.222379` | `0.437739` | `0.932206` | `0.024253` | `0.143456` |
| **Model D** | Core Test ($N=2,002$) | `0.702323` [`0.6843, 0.7190`] | `0.380260` | `0.154261` | `0.431161` | `0.962414` | `0.030160` | `0.144879` |
| **Model A** | Expert Val ($N=202$) | `0.770633` [`0.7351, 0.8029`] | `0.534021` | `0.173633` | `0.563269` | `0.958067` | `0.106030` | `0.177670` |
| **Model B** | Expert Val ($N=202$) | `0.777638` [`0.7423, 0.8115`] | `0.552885` | `0.171974` | `0.577431` | `0.976632` | `0.096359` | `0.169967` |
| **Model C** | Expert Val ($N=202$) | `0.779341` [`0.7449, 0.8127`] | `0.550669` | `0.208085` | `0.505465` | `0.961290` | `0.097364` | `0.171750` |
| **Model D** | Expert Val ($N=202$) | `0.774024` [`0.7397, 0.8081`] | `0.539379` | `0.143023` | `0.463559` | `0.980382` | `0.104423` | `0.172499` |

### Table 2: Matched Adversarial Subset Evaluation ($N=500$, `ADVERSARIAL_EVALUATION.csv`)

| Model | Condition | BCE Loss | $\Delta$ Loss vs Clean | Macro ROC-AUC | Macro PR-AUC | F1 (Dev-Opt) | TP$\to$FN Flips | TN$\to$FP Flips |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | `CLEAN` | `0.454748` | `0.000000` | `0.704055` | `0.392726` | `0.434858` | 0 | 0 |
| **Model A** | `FGSM` | `1.426360` | `+0.971612` | `0.059910` | `0.127452` | `0.045920` | 349 | 404 |
| **Model A** | `PGD10` | `5.755184` | `+5.300436` | `0.046135` | `0.126187` | `0.013022` | 391 | 676 |
| **Model B** | `CLEAN` | `0.445598` | `0.000000` | `0.700511` | `0.388411` | `0.432712` | 0 | 0 |
| **Model B** | `FGSM` | `1.177288` | `+0.731690` | `0.053127` | `0.127121` | `0.030852` | 374 | 471 |
| **Model B** | `PGD10` | `5.352942` | `+4.907343` | `0.045081` | `0.126314` | `0.009273` | 401 | 800 |
| **Model C** | `CLEAN` | `0.444897` | `0.000000` | `0.702675` | `0.393587` | `0.440876` | 0 | 0 |
| **Model C** | `FGSM` | `1.401710` | `+0.956813` | `0.062822` | `0.127816` | `0.046248` | 337 | 443 |
| **Model C** | `PGD10` | `5.847499` | `+5.402602` | `0.047591` | `0.126461` | `0.014152` | 379 | 775 |
| **Model D** | `CLEAN` | `0.449192` | `0.000000` | `0.698983` | `0.381940` | `0.424858` | 0 | 0 |
| **Model D** | `FGSM` | `1.095989` | `+0.646798` | `0.041444` | `0.125976` | `0.021380` | 347 | 445 |
| **Model D** | `PGD10` | `4.887787` | `+4.438596` | `0.029597` | `0.125182` | `0.007986` | 364 | 900 |

---

## 3. Complete Deliverable Manifest (`research_improvements/stage_3a_corrected/`)

- **Audits & Tests:** `ROOT_CAUSE_AUDIT.md`, `BASELINE_EQUIVALENCE_TESTS.csv` (30/30 PASS), `ARCHITECTURE_AND_LOSS_TESTS.csv` (10/10 PASS)
- **Training & Diagnostics:** `CORRECTED_TRAINING_RESULTS.csv`, `FEATURE_AND_GRADIENT_DIAGNOSTICS.csv`, `TRAINING_STABILITY_ANALYSIS.md`
- **Evaluations & Comparisons:** `CLEAN_EVALUATION.csv`, `ADVERSARIAL_EVALUATION.csv`, `PER_CLASS_RESULTS.csv`, `SUBGROUP_RESULTS.csv`, `STATISTICAL_RESULTS.csv`, `HISTORICAL_VS_CORRECTED.md`, `CHATGPT_HANDOFF.md`
- **Figures (`figures/`):** `fig1_double_sigmoid_root_cause.png`, `fig2_training_stability_and_diagnostics.png`, `fig3_four_arm_clean_and_adversarial_auc.png`, `fig4_historical_vs_corrected_comparison.png`
- **Scripts (`scripts/`):** `model_utils.py`, `verify_baseline_equivalence.py`, `preflight_architecture_and_loss.py`, `train_stage_3a_corrected.py`, `aggregate_training_diagnostics.py`, `evaluate_clean_corrected.py`, `evaluate_adversarial_corrected.py`, `generate_corrected_figures.py`
- **Manifests (`manifests/`):** Training logs, dev diagnostics, summary JSONs, `dev_thresholds_corrected.json`, `clean_paired_bootstrap_stats.csv`, and non-identifying logit+probability prediction manifests for Core Test ($N=2,002$), Expert Validation ($N=202$), and Adversarial Subset ($N=500$).
