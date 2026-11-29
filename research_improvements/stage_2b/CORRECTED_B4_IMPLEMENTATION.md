# FARMUR-CXR — Stage 2B: Corrected B4 Fast-AT Architecture & Preflight Validation

**Author:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 30, 2026  
**Status:** VERIFIED & VALIDATED

---

## 1. Architectural Redesign

### The Defect in Historical B4
In historical B4 (`src/train_b4.py`), the classification model was loaded directly from `FARMUR_CXR_B0.keras`. The terminal layer of this checkpoint was configured as:
$$\text{dense} = \text{Dense}(5, \text{activation}='sigmoid')$$
Consequently, forward passes produced squashed probabilities $p = \sigma(z) \in (0, 1)$ rather than unbounded logits $z \in \mathbb{R}$. These probabilities were then passed into `tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=probabilities)`, inducing a double-sigmoid distortion:
$$\mathcal{L}_{\text{corrupted}} = -y \log \sigma(p) - (1-y) \log(1 - \sigma(p))$$
This caused:
1. **Head gradient vanishing by 98.31%:** $\frac{\partial \mathcal{L}_{\text{corrupted}}}{\partial z} = \sigma(p)(1-\sigma(p)) \cdot (\sigma(p) - y) \cdot \sigma(z)(1-\sigma(z))$.
2. **Input gradient vanishing by 94.25%:** $\nabla_x \mathcal{L}_{\text{corrupted}}$ had only 53.65% sign agreement with true adversarial gradients.
3. **Weight collapse:** The model learned to drive logits to extreme negative values ($z \approx -8$), causing predicted probabilities to collapse to $p \approx 0.001$.

### Corrected Graph Architecture
The corrected computational graph strictly decouples the feature backbone from the classification head:

```
Input Image x ∈ [0, 1]^{224×224×3}
            │
            ▼
┌──────────────────────────────────────────────────┐
│ Frozen DenseNet-121 Backbone                     │
│ (trainable = False, inference mode: training=False)│
└──────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────┐
│ Global Average Pooling 2D                        │
│ Output: h ∈ ℝ^{1024}                             │
└──────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────┐
│ Linear Classification Head                       │
│ Dense(5, activation = None, name = 'linear_head')│
│ Variables: W ∈ ℝ^{1024×5}, b ∈ ℝ^{5}             │
└──────────────────────────────────────────────────┘
            │
            ▼
   True Unbounded Logits z ∈ ℝ^5
   z = h · W + b
```

### Analytical Loss and Gradients
Under the corrected formulation, cross-entropy is computed directly on unbounded logits:
$$\mathcal{L}_{\text{BCE}}(z, y) = \max(z, 0) - z \cdot y + \log(1 + e^{-|z|})$$
The exact analytical head gradients are:
$$\frac{\partial \mathcal{L}}{\partial W} = h^T (\sigma(z) - y), \quad \frac{\partial \mathcal{L}}{\partial b} = \sigma(z) - y$$
The analytical input gradients for adversarial perturbation generation are:
$$\nabla_x \mathcal{L} = \left(\frac{\partial h}{\partial x}\right)^T W (\sigma(z) - y)$$
These propagate back through the frozen DenseNet-121 backbone via `tf.GradientTape(watch_accessed_variables=False)`.

---

## 2. Checkpoint Initialization and Immutability

1. **Initialization:** The linear head is initialized from the original B2-B Seed 42 checkpoint (`checkpoints/b2/b2_b_seed42_step23880.weights.h5`), which contains weights and biases trained under logit BCE.
2. **Backbone Immutability:** All 120+ layers of the DenseNet-121 feature extractor are set to `trainable = False`.
3. **Trainable Parameter Count:** Exactly 5,125 parameters (kernel $1024 \times 5 = 5120$, bias $5$).
4. **Logit Reproduction Verification:** As verified in preflight check `TEST-02B-LOGIT-EQUIV`, $\sigma(\text{corrected\_model}(x))$ matches the original B2-B checkpoint's sigmoid output on identical input tensors with **$0.00 \times 10^0$** discrepancy (identical to machine precision).

---

## 3. Preflight Test Suite Results

All 11 preflight checks executed successfully before launching full training:

| Test ID | Test Name | Status | Observed Value / Details | Scientific Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **TEST-00** | B2-B Seed 42 SHA-256 Checksum | **PASS** | `d4ff77a06bc20604c198687508171faac4e4d65d14559ae8da8eab8da1c84628` | Cryptographically matches baseline |
| **TEST-01** | Model Tensor Shapes | **PASS** | Input `(None, 224, 224, 3)`, Output `(None, 5)` | Shape compliance |
| **TEST-02** | Linear Head Activation | **PASS** | `activation = None` (linear unbounded logits) | No terminal sigmoid |
| **TEST-02B**| Equivalence with B2-B Output | **PASS** | Max absolute discrepancy = **$0.00 \times 10^0$** | $< 10^{-5}$ tolerance |
| **TEST-03** | BCE Implementation vs Reference | **PASS** | Max discrepancy = **$2.98 \times 10^{-8}$** | $< 10^{-6}$ tolerance |
| **TEST-04** | Head Gradients vs Finite Diff | **PASS** | Max relative error = **$3.02 \times 10^{-10}$** | $< 10^{-3}$ tolerance |
| **TEST-05** | Input Gradients Through Backbone | **PASS** | $\text{Norm} = 0.7119$, mean abs $= 9.39 \times 10^{-4}$, all finite | Non-zero, finite |
| **TEST-06** | Fast-AT Perturbation Budget | **PASS** | $L_\infty \le 4/255$ ($0.015686$), clipping in $[0.0, 1.0]$ | Exact budget satisfaction |
| **TEST-07** | Trainable Variables Restriction | **PASS** | Exactly 2 variables updated: `linear_head/kernel:0`, `linear_head/bias:0` | Only head updates |
| **TEST-08** | DenseNet Backbone Immutability | **PASS** | `conv1/conv` and `conv1/bn` weights identical before and after update | Zero drift in backbone |
| **TEST-09** | Compiled Step Execution Timing | **PASS** | Compiled batch time = **$2.10$s**, estimated 2 epochs = **$\approx 14.0$ minutes** | Feasible on Apple M1 |

Detailed record saved to `research_improvements/stage_2b/GRADIENT_AND_ATTACK_TESTS.csv`.

---

## 4. Corrected Fast-AT Training Specification

- **Experiment Identifier:** `B4_CORRECTED_SEED42`
- **Backbone Model:** `FARMUR_CXR_B0.keras` (DenseNet-121, frozen)
- **Base Checkpoint:** `checkpoints/b2/b2_b_seed42_step23880.weights.h5`
- **Training Cohort:** 3,200 chest X-rays across 1,007 patients (`data/splits/b4_train_cohort_3200.csv`)
- **Evaluation Isolation:** Core evaluation cohort (2,002 images, 660 patients) remains completely disjoint from training
- **Total Epochs:** 2 epochs (200 batches/epoch, 400 parameter updates total)
- **Batch Size:** 16
- **Optimizer:** RMSprop (learning rate $\eta = 1 \times 10^{-4}$)
- **Perturbation Norm:** $L_\infty$
- **Epsilon:** $\epsilon = 4/255 \approx 0.015686$
- **Step Size:** $\alpha = 5/255 \approx 0.019608$
- **Objective Function:** $\mathcal{L} = 0.5 \cdot \mathcal{L}_{\text{clean}}(z_{\text{clean}}, y) + 0.5 \cdot \mathcal{L}_{\text{adv}}(z_{\text{adv}}, y)$
