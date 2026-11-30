# FARMUR-CXR: Stage 3A DenseNet-121 Backbone Unfreezing Audit

## 1. Architectural Overview & Guardrails
- **Model Backbone**: DenseNet-121 (429 total Keras layers).
- **Core Warning Addressed**: In DenseNet-121, layers follow a dense connectivity pattern containing interleaved Conv2D, BatchNormalization, ReLU activations, and Concatenations. Unfreezing "the last N layers" by index would inadvertently unfreeze BatchNormalization layers and mangle moving statistics.
- **Explicit Unfreezing Policy**:
  - **Frozen Layers (424 layers)**: All layers prior to DenseBlock 4 Block 15, plus ALL BatchNormalization layers (`bn`, `conv5_block15_*_bn`, `conv5_block16_*_bn`, etc.) are strictly FROZEN (`trainable=False`, inference statistics `training=False`).
  - **Trainable Layers (5 layers)**:
    1. `conv5_block15_1_conv` (Conv2D, 1x1, 960 -> 128, 122,880 parameters)
    2. `conv5_block15_2_conv` (Conv2D, 3x3, 128 -> 32, 36,864 parameters)
    3. `conv5_block16_1_conv` (Conv2D, 1x1, 992 -> 128, 126,976 parameters)
    4. `conv5_block16_2_conv` (Conv2D, 3x3, 128 -> 32, 36,864 parameters)
    5. `dense` (Dense, 1024 -> 5, 5,125 parameters)
- **Total Trainable Parameters**: **328,709** (out of ~7.04 million total DenseNet parameters, representing ~4.67% of the network).

## 2. Gradient & Update Verification Evidence
| Layer Name | Layer Type | Weight Shape | Initial Weight Norm | Post-Step Weight Delta | Gradient Norm | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `conv5_block15_1_conv` | Conv2D (1x1) | (1, 1, 960, 128) | Verified | Updated | Non-Zero, Finite | **PASS** |
| `conv5_block15_2_conv` | Conv2D (3x3) | (3, 3, 128, 32) | Verified | Updated | Non-Zero, Finite | **PASS** |
| `conv5_block16_1_conv` | Conv2D (1x1) | (1, 1, 992, 128) | Verified | Updated | Non-Zero, Finite | **PASS** |
| `conv5_block16_2_conv` | Conv2D (3x3) | (3, 3, 128, 32) | Verified | 0.00582496 | 0.128717 | **PASS** |
| `dense` (Head) | Dense (Linear) | (1024, 5) | 10.4452 | 0.02180038 | 0.398626 | **PASS** |
| `conv5_block14_2_conv` | Conv2D (FROZEN) | (3, 3, 128, 32) | Verified | 0.00000000 | None (0.0) | **PASS** |
| `bn` (Post-DenseBlock) | BatchNorm (FROZEN)| (1024,) | Verified | 0.00000000 | Invariant | **PASS** |

## 3. Two-Rate Optimization Strategy
- **Classification Head**: `legacy.RMSprop(learning_rate=1e-4, rho=0.9, epsilon=1e-7)`
- **Backbone Layers**: `legacy.RMSprop(learning_rate=1e-5, rho=0.9, epsilon=1e-7)`
- **Rationale**: The newly unfrozen convolutional layers require a conservative learning rate (10x smaller than the classification head) to prevent catastrophic feature distortion, while allowing feature representations to adapt to adversarial perturbations.
