# FARMUR-CXR: Stage B1.2 — Training Mechanism Audit Report

**Date:** 2026-11-17  
**Status:** Completed (Read-Only Audit)  
**Target:** Baseline Model B0 Checkpoint (`FARMUR_CXR_B0.keras`) & Kaggle Training Notebook (`notebooke443e74d1d (1).ipynb`)  

---

## A. Exact Loss-Function Code & Mathematical Explanation

### 1. Code Extracted from Notebook (Cell 25)

```python
@tf.function
def macro_soft_f1(y, y_hat):
    """Compute the macro soft F1-score as a cost (average 1 - soft-F1 across all labels).
    Use probability values instead of binary predictions.
    
    Args:
        y (int32 Tensor): targets array of shape (BATCH_SIZE, N_LABELS)
        y_hat (float32 Tensor): probability matrix from forward propagation of shape (BATCH_SIZE, N_LABELS)
        
    Returns:
        cost (scalar Tensor): value of the cost function for the batch
    """
    y = tf.cast(y, tf.float32)
    y_hat = tf.cast(y_hat, tf.float32)
    tp = tf.reduce_sum(y_hat * y, axis=0)
    fp = tf.reduce_sum(y_hat * (1 - y), axis=0)
    fn = tf.reduce_sum((1 - y_hat) * y, axis=0)
    soft_f1 = 2*tp / (2*tp + fn + fp + 1e-16)
    cost = 1 - soft_f1 # reduce 1 - soft-f1 in order to increase soft-f1
    macro_cost = tf.reduce_mean(cost) # average on all labels
    return macro_cost
```

### 2. Mathematical Formulation

Let $B$ be the batch size ($B=16$), $C=5$ the number of target classes, $y_{ic} \in \{0, 1\}$ the ground truth indicator for sample $i$ and class $c$, and $\hat{y}_{ic} \in (0, 1)$ the predicted probability from the final sigmoid activation.

1. **Continuous Surrogates for Batch Confusion Matrix Entries:**
   $$\text{tp}_c = \sum_{i=1}^B \hat{y}_{ic} y_{ic}$$
   $$\text{fp}_c = \sum_{i=1}^B \hat{y}_{ic} (1 - y_{ic})$$
   $$\text{fn}_c = \sum_{i=1}^B (1 - \hat{y}_{ic}) y_{ic}$$

2. **Denominator Simplification:**
   $$2 \cdot \text{tp}_c + \text{fn}_c + \text{fp}_c = \sum_{i=1}^B y_{ic} + \sum_{i=1}^B \hat{y}_{ic}$$

3. **Per-Class Soft-F1 & Cost:**
   $$\text{soft\_f1}_c = \frac{2 \sum_{i=1}^B \hat{y}_{ic} y_{ic}}{\sum_{i=1}^B y_{ic} + \sum_{i=1}^B \hat{y}_{ic} + \epsilon}$$
   $$\text{cost}_c = 1 - \text{soft\_f1}_c$$
   where $\epsilon = 10^{-16}$.

4. **Macro Averaging:**
   $$\mathcal{L}_{\text{macro\_soft\_f1}} = \frac{1}{C} \sum_{c=1}^C \text{cost}_c = 1 - \frac{1}{5} \sum_{c=1}^5 \text{soft\_f1}_c$$

### 3. Key Mathematical Characteristics & Limitations

- **Continuous Operation:** The loss operates directly on continuous probabilities $\hat{y}_{ic}$, not thresholded binary decisions.
- **Batch-Coupled Non-Decomposable Metric:** Unlike Binary Cross-Entropy (BCE), where $\mathcal{L} = \sum_i \ell(y_i, \hat{y}_i)$, Soft-F1 is a global batch statistic. The gradient on sample $i$ depends on all other $15$ samples in the mini-batch.
- **Zero-Positive Batches:** If a batch of 16 images contains zero positive cases for class $c$ ($\sum_i y_{ic} = 0$), the numerator $\text{tp}_c = 0$, so $\text{soft\_f1}_c \equiv 0$ and $\text{cost}_c \equiv 1.0$. The gradient $\frac{\partial \text{cost}_c}{\partial \hat{y}_{ic}}$ is **identically zero**. Negative instances receive no penalization on batches without positive cases.
- **Sigmoid Derivative Retention (No Gradient Cancellation):**
  In standard BCE, the backpropagated gradient with respect to logit $z$ is:
  $$\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial z} = \frac{\partial \mathcal{L}_{\text{BCE}}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} = \frac{\hat{y} - y}{\hat{y}(1 - \hat{y})} \cdot \hat{y}(1 - \hat{y}) = \hat{y} - y$$
  The sigmoid derivative $\hat{y}(1 - \hat{y})$ cancels out.  
  Under Soft-F1, **no such cancellation occurs**. The gradient with respect to logit $z_{ic}$ retains the factor $\hat{y}_{ic}(1 - \hat{y}_{ic})$. As $\hat{y}_{ic} \to 1.0$, this factor approaches zero, causing gradients to vanish.

---

## B. Architecture & Optimizer Verification

### 1. Final Output Layer Configuration
Inspection of `model_config` inside `FARMUR_CXR_B0.keras`:
- **Layer Type:** `Dense` (units = 5)
- **Activation:** `sigmoid`
- **Use Bias:** `True`
- **Kernel Initializer:** `GlorotUniform(seed=None)`
- **Bias Initializer:** `Zeros()`
- **Regularization:** None (`kernel_regularizer=None`, `bias_regularizer=None`, `activity_regularizer=None`)
- **Constraints:** None
- **Input Node:** Output of `GlobalAveragePooling2D` (1024 features from frozen DenseNet-121 backbone)

### 2. Output Class Ordering
The 5 output units strictly map to:
1. `Atelectasis` (Index 0)
2. `Cardiomegaly` (Index 1)
3. `Consolidation` (Index 2)
4. `Edema` (Index 3)
5. `Pleural Effusion` (Index 4)

### 3. Initial Weights Availability
- The exact floating-point initial weights at step 0 were **not saved**. Only the distribution definition (`GlorotUniform` with bounds $\pm \sqrt{6 / (1024 + 5)} \approx \pm 0.0763$ and zero bias) is recorded.

### 4. Optimizer Configuration
From both the notebook (Cell 27) and `training_config` in `FARMUR_CXR_B0.keras`:
- **Optimizer:** `RMSprop`
- **Learning Rate:** $0.001$
- **Rho ($\rho$):** $0.9$
- **Momentum:** $0.0$
- **Epsilon:** $10^{-7}$
- **Centered:** `False`
- **Total Optimizer Iterations Recorded:** `iter:0 = 23,880` ($11,940 \text{ steps/epoch} \times 2 \text{ epochs}$)

---

## C. Training-History & Weight-Availability Findings

1. **Epoch-Wise History in Notebook Cell 29:**
   - **Epoch 1/2:** Loss = `0.6325`, Macro-F1 = `0.3689` | Val Loss = `0.5547`, Val Macro-F1 = `0.3991` (Time: 3801s)
   - **Epoch 2/2:** Loss = `0.6276`, Macro-F1 = `0.3734` | Val Loss = `0.5886`, Val Macro-F1 = `0.3991` (Time: 2802s)
2. **Missing Granular Training Logs:**
   - No step-by-step TensorBoard event files, loss logs, or per-class F1 histories were saved in the Kaggle run.
   - Intermediate checkpoints (e.g. after Epoch 1) were not saved; only the final checkpoint after Epoch 2 exists.
3. **Establishing Point of Saturation:**
   - Because granular step-by-step logs were not recorded, the exact step or epoch at which Atelectasis, Edema, and Pleural Effusion first saturated **cannot be established with certainty**.

---

## D. Analysis of the Saturation Evidence

### 1. Pre-Sigmoid Logits & Feature Magnitudes
- DenseNet-121 feature outputs after `GlobalAveragePooling2D` are non-negative ReLU activations ($h_j \ge 0$) with vector sum $\sum_{j=1}^{1024} h_j \approx 375$.
- In the final checkpoint, the Dense kernel columns for the 3 saturated classes have a positive mean ($\approx +0.040$).
- When pooled features are dot-producted with these weights, the resulting pre-sigmoid logits are:
  - **Atelectasis:** $+19.53$ to $+27.97$ (mean $+24.64$)
  - **Edema:** $+21.06$ to $+28.19$ (mean $+25.22$)
  - **Pleural Effusion:** $+20.26$ to $+27.63$ (mean $+24.09$)
- In 32-bit floating point arithmetic, $\sigma(z) = 1.0000000$ for any $z > 16.0$.

### 2. Physical Evidence in RMSprop Optimizer State

| Pathology | Final Bias ($b$) | Kernel Column Norm ($\|W_{:, c}\|$) | Kernel Weight Mean | Final RMSprop Bias Accumulator ($v_b$) | Final RMSprop Mean Kernel Accumulator ($v_W$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | +0.0677 | 1.967 | +0.0404 | $8.34 \times 10^{-18}$ | $1.53 \times 10^{-18}$ |
| **Cardiomegaly** | +0.4175 | 11.667 | +0.0881 | $2.44 \times 10^{-5}$ | $2.02 \times 10^{-5}$ |
| **Consolidation** | +0.5541 | 13.665 | +0.0730 | $1.21 \times 10^{-5}$ | $1.02 \times 10^{-5}$ |
| **Edema** | +0.0781 | 1.976 | +0.0398 | $3.15 \times 10^{-17}$ | $5.79 \times 10^{-18}$ |
| **Pleural Effusion** | +0.0618 | 1.934 | +0.0377 | $4.26 \times 10^{-17}$ | $7.83 \times 10^{-18}$ |

- **What the Accumulators Establish:** The accumulator maintains $v_t = 0.9 v_{t-1} + 0.1 g_t^2$. Values on the order of $10^{-17}$ to $10^{-18}$ confirm that for hundreds or thousands of steps preceding step 23,880, the gradient magnitudes $g_t$ for these three classes were near machine zero.
- **What the Accumulators Cannot Establish:** Because $v_t$ exponentially decays (half-life $\approx 6.6$ steps), the accumulators cannot identify the specific training step at which saturation began.

---

## E. Verified Facts versus Hypotheses

### Verified Facts (Direct Empirical Observations)
1. In the B1 evaluation ($N=202$), predicted probabilities for Atelectasis, Edema, and Pleural Effusion are identically $1.000000$.
2. Pre-sigmoid logits for these three classes on the validation cohort range from $+19.5$ to $+28.2$.
3. The Dense layer kernel columns for these three classes have small norms ($\approx 1.95$) and positive means ($\approx +0.040$), whereas Cardiomegaly and Consolidation have large norms ($11.7$ and $13.7$) and strong negative weights (down to $-1.98$).
4. RMSprop second-moment accumulators for the three saturated classes are on the order of $10^{-17}$ to $10^{-18}$, compared to $10^{-5}$ to $10^{-3}$ for Cardiomegaly and Consolidation.
5. The optimizer iteration counter is exactly $23,880$.
6. The loss function in the B0 notebook is `macro_soft_f1`, which operates on continuous sigmoid probabilities and averages across the 5 classes.
7. Dense layer initialization was `GlorotUniform(seed=None)` and `Zeros()`, with no regularization.

### Hypotheses & Plausible Interpretations
1. **Hypothesis:** The mathematical formulation of Soft-F1 (which does not cancel the sigmoid derivative $\hat{y}(1 - \hat{y})$) contributed to irreversible gradient vanishing once logits exceeded $+15$.
2. **Hypothesis:** The absence of gradient penalty on zero-positive mini-batches allowed false positives to accumulate unpenalized early in training.
3. **Hypothesis:** The unnormalized, non-negative feature activations from the frozen DenseNet backbone ($\sum h_j \approx 375$) facilitated positive logit drift.
4. **Hypothesis:** The optimizer entered stagnation early in training, leaving the model unable to adjust weights for these three classes.

---

## F. Recommended Next Step

**Do not modify B0 or retrain within B1.2.**  
To conclusively test the training mechanism hypotheses, the recommended next experimental step is:
- **Design a controlled training experiment comparing loss formulations:**
  1. Baseline replication with identical architecture under standard Weighted Binary Cross-Entropy (BCE with positive class weighting).
  2. Baseline replication with normalized features (e.g., LayerNorm / BatchNorm after GlobalAveragePooling).
  3. Step-wise logging of per-class logits, gradients, and loss components to monitor the exact trajectory of training dynamics.
