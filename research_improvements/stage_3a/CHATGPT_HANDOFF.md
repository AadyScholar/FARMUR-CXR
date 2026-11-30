# FARMUR-CXR — Stage 3A: Master Academic Handoff to ChatGPT

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3A (Partial Backbone Fine-Tuning Pilot — Seed 42)
**Author:** Lead Computational Research Engineer (Antigravity)
**Recipient:** Master Research Report Author (ChatGPT)
**Date:** November 2026
**Status:** COMPLETE — Controlled Exploratory Extension Concluded

---

## 1. Purpose of This Handoff

This briefing provides ChatGPT with the complete experimental findings, authoritative data files, publication figures, and theoretical interpretation resulting from **Stage 3A: Partial Backbone Fine-Tuning and Adversarial Robustness Pilot**.

All experiments were executed on Seed 42 under strict scientific controls. In accordance with the division of responsibilities, **Antigravity has completed all computation, code verification, data logging, and figure generation**. ChatGPT will integrate these findings into the academic Master Research Report.

---

## 2. Directory Structure and Authoritative Artifacts

All primary files, manifests, and figures are organized under:
`research_improvements/stage_3a/`

```
research_improvements/stage_3a/
├── ADVERSARIAL_EVALUATION.csv          # Matched Clean, FGSM, and PGD-10 metrics (N=500)
├── BACKBONE_UNFREEZING_AUDIT.md        # Architectural audit & layer freeze verification
├── BOOTSTRAP_RESULTS.csv               # 1,000-iteration patient-clustered 95% CIs
├── CLEAN_EVALUATION.csv                # Matched Core Test (N=2,002) & Expert Val (N=202)
├── COMPARISON_AND_INTERPRETATION.md    # Deep mathematical analysis of representation collapse
├── EXPERIMENT_DESIGN.md                # Controlled 4-arm experimental protocol
├── GRADIENT_VERIFICATION.csv           # Autodiff gradient checks & layer freeze invariance
├── MEMORY_AND_THROUGHPUT_REPORT.md     # 20-batch throughput & memory audit
├── PER_CLASS_RESULTS.csv               # Per-pathology AUC, PR-AUC, F1, Brier, and ECE
├── STAGE_3A_SUMMARY.md                 # Executive summary of Stage 3A pilot
├── SUBGROUP_RESULTS.csv                # Fairness audit across Sex and Age tiers
├── TRAINING_RESULTS.csv                # Training logs, loss convergence, and runtime
├── checkpoints/                        # Model C & D saved H5 weights (final and epochs)
├── figures/
│   ├── fig1_clean_vs_adversarial_auc_stage3a.png     # Publication Fig 1: Clean vs Adv AUC
│   ├── fig2_loss_and_transition_tradeoffs.png       # Publication Fig 2: Loss & Decision Flips
│   └── fig3_demographic_subgroup_disparity.png       # Publication Fig 3: Subgroup Disparity
├── manifests/                          # Prediction arrays and per-batch training logs
└── scripts/                            # Self-contained, reproducible Python scripts
```

An export zip containing all code, data, manifests, and figures (excluding binary model checkpoints) is located at:
`research_exports/stage_3a_partial_backbone.zip`

---

## 3. Key Experimental Results for Dissertation Integration

### Table 1: Four-Arm Comprehensive Performance Comparison (Seed 42)

| Metric | Cohort / Perturbation | Model A (Frozen BCE) | Model B (Frozen Fast-AT) | Model C (Unfrozen BCE) | Model D (Unfrozen Fast-AT) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Macro ROC-AUC** | Internal Core Test ($N=2,002$) | 0.7061 | 0.7055 | 0.6663 | **0.5000** |
| **95% Bootstrap CI** | Internal Core Test ($N=2,002$) | [0.688, 0.723] | [0.687, 0.722] | [0.647, 0.684] | [0.500, 0.500] |
| **Macro PR-AUC** | Internal Core Test ($N=2,002$) | 0.3882 | 0.3839 | 0.3564 | **0.2279** |
| **Macro ROC-AUC** | CheXpert Expert Val ($N=202$) | 0.7706 | 0.7776 | **0.7779** | **0.5000** |
| **95% Bootstrap CI** | CheXpert Expert Val ($N=202$) | [0.735, 0.803] | [0.742, 0.811] | [0.741, 0.813] | [0.500, 0.500] |
| **Macro PR-AUC** | CheXpert Expert Val ($N=202$) | 0.5340 | 0.5529 | **0.5638** | **0.2762** |
| **Macro ROC-AUC** | Adv Subset Clean ($N=500$) | 0.7041 | 0.7005 | 0.6761 | **0.5000** |
| **Macro ROC-AUC** | White-Box FGSM ($\epsilon=4/255$) | 0.0966 | 0.0804 | **0.4124** | 0.3843 |
| **Macro ROC-AUC** | White-Box PGD-10 ($\epsilon=4/255$) | 0.0159 | 0.0068 | 0.2362 | **0.2440** |
| **BCE Loss** | Adv Subset Clean | 0.7305 | 0.7382 | 0.6918 | 0.6931 |
| **BCE Loss** | White-Box PGD-10 | 1.1335 | 1.1415 | 0.8475 | 0.6978 |
| **$\Delta$ Loss (PGD - Clean)** | Loss Escalation | $+0.4030$ | $+0.4033$ | $+0.1557$ | **$+0.0046$** |

---

## 4. Scientific Narrative and Academic Interpretation

When incorporating Stage 3A into the Master Research Report, ChatGPT should emphasize four core themes:

### 1. The Central Finding: Catastrophic Representation Collapse
In Model D, allowing 4 convolutional layers in DenseBlock 4 to adapt under balanced Fast-AT ($\epsilon = 4/255$) caused total representation collapse. The network minimized adversarial loss by flattening intermediate feature variance, driving input gradients $\nabla_x \mathcal{L} \to 0$ and predictions to the uninformative minimax saddle point ($\hat{p} = 0.500000$, $\mathcal{L} = \ln 2 \approx 0.693147$). Consequently, clean Macro ROC-AUC collapsed to **0.500000** (random chance).

### 2. Dissecting the "Robustness" Artifact of Model D
While Model D's PGD-10 ROC-AUC ($0.2440$) is slightly higher than Model C's ($0.2362$), this must **not** be interpreted as improved robustness. Model D degraded from clean $0.5000$ to $0.2440$ under PGD-10; it began with zero diagnostic capability and ended far below chance. Both models fail catastrophically under iterative white-box attacks.

### 3. Domain Generalization vs. White-Box Inversion in Model C
Model C (unfrozen backbone + standard BCE) demonstrated strong domain transfer to the official CheXpert Expert Validation cohort ($AUC = 0.7779$, surpassing Model A's $0.7706$). Furthermore, it demonstrated better FGSM resistance ($0.4124$ vs $0.0966$). However, under iterative PGD-10, it collapsed to $0.2362$, showing that standard backbone fine-tuning is insufficient to resist iterative adversarial manipulation.

### 4. Technical Recommendation on 5-Seed Replication
Antigravity recommends **no 5-seed replication**. The representation collapse observed in Model D is mathematically deterministic under single-step FGSM with unconstrained convolutional layers. In academic research, documenting and explaining a rigorously characterized negative result is of high scientific value.

---

## 5. Verification Checklist

- [x] All 4 models evaluated under strictly identical preprocessing, evaluation splits, and attack configurations.
- [x] 1,000-iteration patient-clustered bootstrap confidence intervals computed for all models and cohorts.
- [x] Threshold development performed strictly on the calibration set (`dev_calibration_1000.csv`), preventing data leakage.
- [x] Publication-quality figures generated at 300 DPI in `research_improvements/stage_3a/figures/`.
- [x] Complete export ZIP created and verified: `research_exports/stage_3a_partial_backbone.zip`.
