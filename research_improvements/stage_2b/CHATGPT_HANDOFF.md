# FARMUR-CXR — Stage 2B: ChatGPT Authoritative Handoff Dossier

**To:** Independent Academic Report Author (ChatGPT)  
**From:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 30, 2026  
**Subject:** Definitive Experimental Closures, Reconciled Baselines, and Validated Robustness Findings

---

## 1. Instructions for Writing the Final Master Research Report

ChatGPT is the sole author of the final Master Research Report. As computational research engineer, Antigravity has executed all code, repaired the training pipeline, rerun preflight checks, generated valid white-box attacks, and performed patient-clustered bootstrap testing.

When authoring the report, adhere strictly to the following evidence hierarchy and scientific findings:

### Core Authoritative Numbers to Cite

1. **Stage B2 (Loss Function Comparison, $N = 5$ Seeds, 2,002 Radiographs):**
   * Soft-F1 (B2-A) Mean ROC-AUC: **$0.5618617 \pm 0.04495$**
   * BCE (B2-B) Mean ROC-AUC: **$0.6983379 \pm 0.00412$**
   * Paired Difference: **+0.1364762**
   * Paired Student's $t$-statistic: **6.6118**, $p$-value: **0.0027126**
   * Exact Wilcoxon $p$-value: **0.0625**
   * Universal Threshold ($\tau = 0.50$) Macro F1: Soft-F1 = **0.4043866**, BCE = **0.2321011** (Paired difference: **−0.1722855**; Soft-F1 has higher uncalibrated default F1 because it optimizes an F1 surrogate).
   * Primary Source: `results/b2/b2_seeds_summary.csv`.

2. **Stage B5 (Calibration & Threshold Strategy, $N = 5$ Seeds):**
   * Universal Threshold $\tau = 0.50$ Mean Macro F1: **0.21766**
   * Development-Optimized Thresholds Mean Macro F1: **0.44136** (+102.8% relative improvement).
   * Post-hoc Platt Scaling: Reduces ECE from **0.0456 to 0.0125** (-72.6%).
   * Primary Source: `research_advancement/B5/b5_strategy_comparison.csv`.

3. **Stage B6 (Multi-Objective Loss Formulation, $N = 5$ Seeds):**
   * Four valid experimental arms: `bce` ($0.7054 \pm 0.0019$), `weighted_bce` ($0.7048 \pm 0.0017$), `focal_loss` ($0.6994 \pm 0.0013$), `asymmetric_loss` ($0.7000 \pm 0.0015$).
   * Standard BCE achieves the best discrimination and calibration. PolyLoss must **not** be presented as an experimental arm.
   * Primary Source: `research_advancement/B6/b6_loss_comparison.csv`.

4. **Stage B8 (Fairness Intervention, $N = 5$ Seeds):**
   * Baseline BCE Sex AUC Gap: **$0.04306 \pm 0.00311$**
   * Intersectional Reweighted Sex Gap: **$0.03956 \pm 0.00360$**
   * Paired Student's $t$-statistic: **−8.8900**, $p$-value: **0.0008846** ($8.85 \times 10^{-4}$).
   * Statistically significant reduction in sex disparity with minimal drop in overall ROC-AUC ($0.7054 \to 0.7039$).
   * Primary Source: `research_advancement/B8/b8_fairness_intervention.csv`.

5. **Stage 2B (Corrected Fast-AT & Matched Robustness, $N = 2,002$ Radiographs, 660 Patients):**
   * **Model A (B2-B Baseline Seed 42):**
     - Clean Macro ROC-AUC: **0.7061**, PR-AUC: **0.3882**, F1 (Dev-Opt): **0.4414**, ECE: **0.0384**
     - FGSM ($\epsilon=4/255$) Macro ROC-AUC: **0.0638**, PR-AUC: **0.1314**, F1 (Dev-Opt): **0.0562**
     - PGD-10 ($\epsilon=4/255$) Macro ROC-AUC: **0.0517**, PR-AUC: **0.1310**, F1 (Dev-Opt): **0.0206**
   - **Model B (Corrected Fast-AT Seed 42):**
     - Clean Macro ROC-AUC: **0.7055**, PR-AUC: **0.3839**, F1 (Dev-Opt): **0.4271**, ECE: **0.0316**
     - FGSM ($\epsilon=4/255$) Macro ROC-AUC: **0.0608**, PR-AUC: **0.1313**, F1 (Dev-Opt): **0.0399**
     - PGD-10 ($\epsilon=4/255$) Macro ROC-AUC: **0.0500**, PR-AUC: **0.1311**, F1 (Dev-Opt): **0.0229**
   - **Bootstrap Paired Differences (1,000 Patient-Clustered Resamples):**
     - Clean ROC-AUC Difference: **−0.0006**, 95% CI: **[−0.0036, +0.0025]**, $p = 0.752$ (Not significant, clean performance preserved).
     - PGD-10 ROC-AUC Difference: **−0.0017**, 95% CI: **[−0.0042, +0.0005]**, $p = 0.146$ (Not significant).
     - PGD-10 F1 Difference: **+0.0023**, 95% CI: **[−0.0021, +0.0070]**, $p = 0.324$ (Not significant).
   - Primary Sources: `research_improvements/stage_2b/CLEAN_EVALUATION.csv`, `ADVERSARIAL_EVALUATION.csv`, `PAIRED_STATISTICAL_RESULTS.csv`.

---

## 2. Scientific Framing & Academic Narrative

In the final report, frame the Stage 2B findings with complete scientific integrity:

1. **Resolution of Implementation Defects:**
   Explain clearly how historical B4 suffered from passing sigmoid probabilities into `tf.nn.sigmoid_cross_entropy_with_logits`, causing 98.31% head gradient vanishing, 94.25% input gradient vanishing, and weight collapse ($z \approx -8$).
2. **Authentic Negative Finding:**
   Do **not** attempt to spin head-only Fast-AT as a success. It is a rigorously verified negative result:
   * Fast Adversarial Training applied *only* to the classification head (5,125 parameters) while keeping the DenseNet-121 backbone frozen does **not** protect against white-box adversarial attacks.
   * White-box gradient ascent easily circumvents head-only defenses because the feature representations produced by the frozen convolutional backbone remain vulnerable.
   * True adversarial defense in medical imaging requires end-to-end adversarial training through the convolutional layers, or non-gradient-based input filtering/purification.
3. **Preservation of Clean Performance:**
   Emphasize that the corrected model avoids weight collapse, preserves clean discrimination ($0.7055$ vs $0.7061$), achieves better calibration (ECE $0.0316$ vs $0.0384$), and operates under standard, uncorrupted thresholds.

---

## 3. Directory & Artifact Manifest

All artifacts are organized in `research_improvements/stage_2b/`:

- `NUMERICAL_RECONCILIATION.md`: Authoritative baseline reconciliation across B2, B5, B6, B8.
- `CORRECTED_B4_IMPLEMENTATION.md`: Mathematical specification of the corrected model graph and 11 preflight tests.
- `HISTORICAL_VS_CORRECTED_COMPARISON.md`: Side-by-side audit of defects, gradient proofs, and Phase P0 scope.
- `STAGE_2B_SUMMARY.md`: Full synthesis of training, evaluation, and statistical test results.
- `TRAINING_CONFIG.json`: Complete training hyperparameter and system record.
- `TRAINING_RESULTS.csv`: 400-update step-level trajectory of losses, gradient norms, and weight norms.
- `CLEAN_EVALUATION.csv`: Matched clean evaluation metrics.
- `ADVERSARIAL_EVALUATION.csv`: Matched clean vs FGSM vs PGD-10 evaluation metrics.
- `PER_CLASS_RESULTS.csv`: Pathology-specific metrics across all conditions.
- `PAIRED_STATISTICAL_RESULTS.csv`: 1,000-resample patient-clustered bootstrap results with 95% CIs.
- `ATTACK_CONFIGURATION.json`: Standardized white-box FGSM and PGD-10 parameter records.
- `GRADIENT_AND_ATTACK_TESTS.csv`: 11 preflight test logs.
- `COMPUTATIONAL_COSTS.csv`: Wall-clock runtimes, hardware specs, and peak RAM consumption.
- `figures/`: 4 high-resolution publication PNG figures (300 DPI).
- `scripts/`: 4 reproducible standalone execution scripts.
- `manifests/`: Sample-level predictions for Clean, FGSM, and PGD-10 across all 2,002 images.
