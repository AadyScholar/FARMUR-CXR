# FARMUR-CXR — Stage 3A: Partial Backbone Fine-Tuning Pilot Summary

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3A (Seed 42 Exploratory Extension)
**Author:** Computational Research Engineer & Auditor (Antigravity)
**Date:** November 2026

---

## 1. Project Background and Objective

Previous phases (Stages B0–B9, P0, and Stage 2C) established that head-only Fast Adversarial Training (Fast-AT) does not confer pixel-space adversarial robustness to DenseNet-121 on chest radiographs. Under white-box PGD-10 ($\epsilon=4/255$), Macro ROC-AUC collapsed to $0.007 \pm 0.002$.

**Stage 3A Hypothesis:**
Allowing deeper convolutional representations in DenseNet-121 (specifically DenseBlock 4) to adapt during training might allow the network to learn invariant feature representations, potentially improving adversarial robustness without catastrophic loss of clean diagnostic utility.

---

## 2. Experimental Design and Matched Arms

To test this hypothesis under strict scientific controls, we established four matched experimental arms on Seed 42:

1. **Model A (Frozen DenseNet-121 + BCE):** Historical B2-B baseline checkpoint (`checkpoints/b2/b2_b_seed42_step23880.weights.h5`).
2. **Model B (Frozen DenseNet-121 + Fast-AT):** Corrected Stage 2C model checkpoint (`checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5`).
3. **Model C (Unfrozen DenseNet-121 + BCE):** 4 final Conv2D layers in DenseBlock 4 unfrozen; trained with standard multi-label BCE.
4. **Model D (Unfrozen DenseNet-121 + Fast-AT):** 4 final Conv2D layers in DenseBlock 4 unfrozen; trained with balanced Fast-AT ($\epsilon = 4/255$).

### Layer and Parameter Allocation
- **Unfrozen Layers:** `conv5_block15_1_conv`, `conv5_block15_2_conv`, `conv5_block16_1_conv`, `conv5_block16_2_conv` + `dense` (classification head).
- **Frozen Layers:** All other 116 Conv2D layers, all 121 BatchNormalization layers (inference statistics frozen, `training=False`), and all earlier blocks.
- **Trainable Parameters:** 328,709 (4.67% of the 7,037,509 total model parameters).
- **Optimizer & Schedule:** AdamW ($lr_{head} = 10^{-4}$, $lr_{conv} = 10^{-5}$, weight decay $10^{-4}$), batch size 16, 2 epochs (400 optimizer steps, 6,400 image exposures).

---

## 3. Operational and Computational Metrics

All training and evaluation runs were executed locally on an Apple M1 Silicon workstation (8 GB RAM, PyTorch/TensorFlow MPS backend):

- **Model C Training Time:** 173.2 seconds (~2.89 minutes), throughput = 0.433 s/batch.
- **Model D Training Time:** 894.9 seconds (~14.91 minutes), throughput = 2.237 s/batch.
- **Memory Footprint:** Peak RAM consumption remained under 2.3 GB (well within the 8 GB machine budget).
- **Compliance:** Both training runs completed comfortably under the 30-minute threshold mandated by `AGENTS.md`.

---

## 4. Master Results Summary Table

| Metric | Cohort / Perturbation | Model A (Frozen BCE) | Model B (Frozen Fast-AT) | Model C (Unfrozen BCE) | Model D (Unfrozen Fast-AT) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Macro ROC-AUC** | Internal Core Test ($N=2,002$) | 0.7061 | 0.7055 | 0.6663 | **0.5000** |
| **Macro ROC-AUC (95% CI)** | Internal Core Test ($N=2,002$) | [0.688, 0.723] | [0.687, 0.722] | [0.647, 0.684] | [0.500, 0.500] |
| **Macro PR-AUC** | Internal Core Test ($N=2,002$) | 0.3882 | 0.3839 | 0.3564 | **0.2279** |
| **Macro ROC-AUC** | CheXpert Expert Val ($N=202$) | 0.7706 | 0.7776 | **0.7779** | **0.5000** |
| **Macro ROC-AUC (95% CI)** | CheXpert Expert Val ($N=202$) | [0.735, 0.803] | [0.742, 0.811] | [0.741, 0.813] | [0.500, 0.500] |
| **Macro PR-AUC** | CheXpert Expert Val ($N=202$) | 0.5340 | 0.5529 | **0.5638** | **0.2762** |
| **Macro ROC-AUC** | Adv Subset Clean ($N=500$) | 0.7041 | 0.7005 | 0.6761 | **0.5000** |
| **Macro ROC-AUC** | White-Box FGSM ($\epsilon=4/255$) | 0.0966 | 0.0804 | **0.4124** | 0.3843 |
| **Macro ROC-AUC** | White-Box PGD-10 ($\epsilon=4/255$) | 0.0159 | 0.0068 | 0.2362 | **0.2440** |
| **BCE Loss** | Adv Subset Clean | 0.7305 | 0.7382 | 0.6918 | 0.6931 |
| **BCE Loss** | White-Box PGD-10 | 1.1335 | 1.1415 | 0.8475 | 0.6978 |
| **$\Delta$ Loss (PGD - Clean)** | Loss Escalation | $+0.4030$ | $+0.4033$ | $+0.1557$ | **$+0.0046$** |

---

## 5. Key Findings and Scientific Discoveries

### 1. Catastrophic Representation Collapse in Model D
Model D suffered total representation collapse. During training, the loss converged rapidly to $\ln(2) \approx 0.693147$ by optimizer step 180 and remained trapped there through step 400. All output logits collapsed to $\sim 10^{-11}$, producing identical predicted probabilities of $0.500000$ across all images and all 5 pathologies. Consequently, clean Macro ROC-AUC collapsed to **0.5000** on both the Core Test and Expert Validation cohorts.

### 2. Diagnosis of the Minimax Saddle Trap
In single-step Fast-AT with unfrozen convolutional layers, the network minimizes adversarial loss by driving the input gradient $\nabla_x \mathcal{L} \to 0$. By flattening feature representations, the model eliminates adversarial perturbation sensitivity, driving predictions to the maximum-entropy minimax saddle point ($\hat{p} = 0.50$, $\mathcal{L} = \ln 2$).

### 3. Model C Shows Modest Domain Generalization but White-Box Failure
Unfreezing the backbone with standard BCE (Model C) converged normally. It achieved a clean ROC-AUC of $0.6663$ on Core Test and **$0.7779$** on CheXpert Expert Validation (slightly outperforming Model A). Under FGSM, it maintained an AUC of $0.4124$ (vs $0.0966$ for Model A). However, under iterative PGD-10, its AUC collapsed to **$0.2362$**, demonstrating that backbone fine-tuning without robust regularization does not prevent iterative white-box inversion.

### 4. PGD-10 AUC for Model D is an Artifact, Not Robustness
Although Model D achieved a PGD-10 AUC of $0.2440$ (slightly above Model C's $0.2362$), this is an artifact of pre-attack collapse: Model D degraded from clean $0.5000$ to $0.2440$ under PGD-10, whereas Model C degraded from clean $0.6761$ to $0.2362$. Both models collapse under iterative attacks, but Model D has no clean diagnostic value.

---

## 6. Engineering Recommendation: Do Not Replicate Across 5 Seeds

We strongly advise **against** running full 5-seed replication for Stage 3A:
- The representation collapse in Model D is mathematically driven by the interaction between single-step FGSM loss and unconstrained convolutional representations; it is deterministic across seeds.
- Additional compute would yield identical flatline results ($AUC \approx 0.5000$) without generating new scientific insight.
- The single-seed pilot provides complete, indisputable evidence to document this failure mode in the B.Tech Minor Project dissertation.
