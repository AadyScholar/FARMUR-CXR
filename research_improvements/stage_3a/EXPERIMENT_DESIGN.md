# FARMUR-CXR: Stage 3A Experimental Design & Protocol

## 1. Scientific Objective

In Stages B4 through 2D, Fast Adversarial Training (Fast-AT) was restricted to tuning only the linear classification head (`Dense(5, activation=None)`) while keeping all 1024-dimensional DenseNet-121 feature representations strictly frozen. Although this formulation preserved clean test set discrimination ($0.7054 \rightarrow 0.7053$ Macro ROC-AUC), it failed to confer meaningful pixel-space adversarial robustness under FGSM or PGD attacks because the underlying feature representations remained vulnerable to adversarial perturbation.

**Stage 3A Hypothesis**: Allowing deeper convolutional representations in DenseNet-121 to adapt during adversarial training will enable the network to learn perturbation-resistant feature representations, potentially improving pixel-space robustness without causing catastrophic clean-performance collapse.

---

## 2. Four Matched Experimental Arms (Seed 42)

To rigorously test this hypothesis while maintaining strict experimental control, we establish four matched experimental arms evaluated on Seed 42:

| Arm | Model Identifier | Backbone Architecture | Classification Objective | Trainable Parameter Budget | Initial Checkpoint Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A** | `ModelA_Frozen_BCE` | DenseNet-121 (100% Frozen) | Standard BCE | 5,125 params (`dense` only) | B2-B Seed 42 (`b2_b_seed42_step23880`) |
| **B** | `ModelB_Frozen_FastAT` | DenseNet-121 (100% Frozen) | Corrected Fast-AT ($\epsilon = 4/255$) | 5,125 params (`dense` only) | B4/Stage 2C Seed 42 (`b4_corrected_seed42_final`) |
| **C** | `ModelC_Unfrozen_BCE` | DenseNet-121 (Partially Unfrozen) | Standard BCE | 328,709 params (4 Convs + `dense`) | B2-B Seed 42 (`b2_b_seed42_step23880`) |
| **D** | `ModelD_Unfrozen_FastAT` | DenseNet-121 (Partially Unfrozen) | Corrected Fast-AT ($\epsilon = 4/255$) | 328,709 params (4 Convs + `dense`) | B2-B Seed 42 (`b2_b_seed42_step23880`) |

### Strict Controls for Arms C and D:
1. **Identical Initialization**: Both Model C and Model D initialize from the **exact same B2-B Seed 42 checkpoint** (`checkpoints/b2/b2_b_seed42_step23880.weights.h5`). Model D does NOT initialize from the previously adversarially trained model.
2. **Identical Trainable Subnetwork**: Both C and D unfreeze the exact same 4 convolutional layers in DenseBlock 4:
   - `conv5_block15_1_conv` (Conv2D 1x1, 122,880 params)
   - `conv5_block15_2_conv` (Conv2D 3x3, 36,864 params)
   - `conv5_block16_1_conv` (Conv2D 1x1, 126,976 params)
   - `conv5_block16_2_conv` (Conv2D 3x3, 36,864 params)
   - `dense` (Dense 1024 -> 5, 5,125 params)
3. **Identical Training Data**: Both train on the exact 3,200 radiographs across 1,007 patients from `data/splits/b4_train_cohort_3200.csv`.
4. **Identical Optimization Budget**: Both train for 2 epochs (400 batches of size 16 = 400 optimizer updates) using Legacy RMSprop with two-rate scheduling ($10^{-5}$ for backbone convs, $10^{-4}$ for linear head).
5. **Single Independent Variable**: The ONLY difference between Model C and Model D is the loss function: Standard BCE vs Equal-Weight Fast-AT ($\mathcal{L} = 0.5 \mathcal{L}_{\text{clean}} + 0.5 \mathcal{L}_{\text{adv}}$).

---

## 3. Training Protocol & Hyperparameters

| Hyperparameter / Setting | Value | Justification |
| :--- | :--- | :--- |
| **Random Seed** | `42` | Primary pilot seed for Stage 3A exploratory investigation |
| **Training Cohort** | `data/splits/b4_train_cohort_3200.csv` | Exactly 3,200 images, 1,007 patients; zero leakage to dev/test |
| **Input Resolution** | $224 \times 224 \times 3$ (RGB) | Bit-identical to B0, nearest-neighbor interpolation, scaled $1/255.0$ |
| **Batch Size** | `16` | Verified in preflight; matches B4 effective batch size |
| **Epochs** | `2` | 200 batches/epoch $\times$ 2 = 400 total optimizer steps |
| **Optimizer** | `legacy.RMSprop` | $\rho = 0.9, \epsilon = 10^{-7}, \text{momentum} = 0.0$ |
| **Head Learning Rate** | $1 \times 10^{-4}$ | Proven stable rate from B2-B / B4 |
| **Backbone Learning Rate** | $1 \times 10^{-5}$ | 10x smaller to prevent catastrophic representation drift |
| **Adversarial Budget ($\epsilon$)** | $4 / 255 \approx 0.015686$ | Project-standard $L_\infty$ perturbation budget |
| **Fast-AT Loss Formulation** | $\mathcal{L} = 0.5 \mathcal{L}_{\text{BCE}}(f(x), y) + 0.5 \mathcal{L}_{\text{BCE}}(f(x_{\text{adv}}), y)$ | Balanced objective preventing clean-loss degradation |
| **Adversarial Generation** | $x_{\text{adv}} = \text{clip}(x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}_{\text{clean}}), 0, 1)$ | True input gradient through active computational graph |
| **Checkpointing Rule** | Epoch 1 & Epoch 2 end checkpoints | Model selection based on development cohort clean AUC |

---

## 4. Evaluation Protocol

All four models will be evaluated under identical, matched protocols:

### 4.1 Matched Clean Evaluation
1. **Internal Core Test Cohort**: 2,002 images across 660 patients (`data/splits/b3_core_cohort_2002.csv`).
2. **Official CheXpert Expert Validation Cohort**: 202 frontal radiographs across 200 patients (`valid.csv`).
- Metrics: Macro and per-class ROC-AUC, PR-AUC, F1 (both $\tau = 0.50$ and $\tau_{\text{dev}}$), Sensitivity, Specificity, Brier score, ECE.
- Patient-clustered bootstrap 95% confidence intervals (1,000 resamples).

### 4.2 Matched Adversarial Evaluation
- **Adversarial Subset Cohort**: 500 images across 166 patients (`data/splits/b3_core_subset_500.csv`).
- **Attacks**:
  1. **White-Box FGSM**: $\epsilon = 4/255$, single-step gradient ascent.
  2. **White-Box PGD-10**: $\epsilon = 4/255, \alpha = 1/255$, 10 iterations with deterministic per-sample uniform noise restart.
  3. *(Conditional)* **PGD-20 Check**: If Model D exhibits apparent robustness gains, run PGD-20 with 2 restarts to verify against gradient masking or catastrophic overfitting.
- Metrics: Attacked ROC-AUC, PR-AUC, robust F1, robust recall, attack-induced loss increase, directional prediction flips.

---

## 5. Primary Scientific Comparisons

1. **D minus C**: Does adversarial training improve pixel-space robustness once feature adaptation is permitted?
2. **D minus B**: Does partial backbone unfreezing improve upon head-only Fast-AT?
3. **C minus A**: What is the impact of ordinary backbone fine-tuning on clean and robust performance?
