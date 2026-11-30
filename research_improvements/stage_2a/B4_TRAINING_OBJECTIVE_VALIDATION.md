# FARMUR-CXR — Stage 2A: Critical Audit of the B4 Fast-AT Training Objective

**Project:** Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification (B.Tech Minor Project)  
**Lead Computational Research Engineer:** Antigravity  
**Target Recipient:** Independent Scientific Review & Report Author (ChatGPT)  
**Target Script Audited:** [`src/train_b4.py`](file:///Users/aady/Documents/Minor%20antigrav/src/train_b4.py)  
**Target Model Audited:** `FARMUR_CXR_B0.keras`  
**Date:** November 2026  
**Status:** **CRITICAL IMPLEMENTATION ERROR CONFIRMED**  

---

## 1. Executive Summary & Verdict

An exhaustive architectural and mathematical audit of the Stage B4 Fast Adversarial Training (Fast-AT) training script [`src/train_b4.py`](file:///Users/aady/Documents/Minor%20antigrav/src/train_b4.py) and its loaded backbone model `FARMUR_CXR_B0.keras` was conducted.

### Formal Classification:
$$\mathbf{IMPLEMENTATION\ ERROR:\ Trained\ Using\ Probabilities\ as\ Logits}$$

### Key Findings:
1. **The Model Outputs Probabilities:** Direct inspection of the loaded `FARMUR_CXR_B0.keras` model artifact proves that its final linear classification layer (`dense`, Layer 428) contains a built-in `sigmoid` activation function (`activation='sigmoid'`). The forward pass $f(x)$ outputs post-sigmoid probabilities $p \in (0, 1)$, not unbounded linear logits $z \in (-\infty, \infty)$.
2. **The Sigmoid Was Not Removed:** The training script [`src/train_b4.py`](file:///Users/aady/Documents/Minor%20antigrav/src/train_b4.py) loaded the model directly via `keras.models.load_model(BACKBONE_PATH, compile=False)` and un-froze `dense` without stripping or replacing the sigmoid activation.
3. **Double-Sigmoid Training Loss:** During both adversarial perturbation generation (`tape_x`) and parameter optimization (`tape_theta`), `train_b4.py` passed the model's probability outputs directly into `tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=model(x))`.
4. **Catastrophic Gradient Distortion:**
   - **Weight Gradients:** Crushed to **1.68%** of their true magnitude (attenuation ratio $\approx 0.0168$).
   - **Adversarial Input Gradients:** Crushed to **5.75%** of their true magnitude (attenuation ratio $\approx 0.0575$).
   - **Perturbation Direction:** Pixel sign agreement between the implemented adversarial gradient and the mathematically true logit gradient was only **53.65%** (statistically indistinguishable from a random coin flip).
5. **Impact on Results:** The B4 model checkpoint (`checkpoints/b4/b4_seed42_final.weights.h5`) was **not trained against true Fast-AT adversarial perturbations**, nor did its classification head optimize standard binary cross-entropy. The apparent PGD-10 robustness reported in historical logs was an artifact of severe logit saturation, probability collapse ($p \approx 0.001$), and gradient masking.

---

## 2. Step-by-Step Architectural Audit

### 2.1 Inspection of the Backbone Artifact
We inspected the HDF5 metadata and layers of `/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras`:

```python
import h5py, json
with h5py.File(BACKBONE_PATH, "r") as f:
    cfg = json.loads(f.attrs["model_config"])
    last_layers = cfg["config"]["layers"][-5:]
    for l in last_layers:
        print(f"{l['name']:30s} class: {l['class_name']:25s} activation: {l.get('config', {}).get('activation')}")
```

**Output:**
```
conv5_block16_concat           class: Concatenate               activation: None
bn                             class: BatchNormalization        activation: None
relu                           class: Activation                activation: relu
global_average_pooling2d       class: GlobalAveragePooling2D    activation: None
dense                          class: Dense                     activation: sigmoid
```

The final layer is explicitly configured with `activation: 'sigmoid'`.

### 2.2 Forward Pass Verification
We loaded the model in Python using `tf_keras` and evaluated a batch of test images:

```python
out = model(x, training=False)
# out min: 0.010348, max: 0.999952
```

The model output is strictly bounded in $(0, 1)$. It does NOT produce unbounded real-valued logits.

### 2.3 Training Code Audit in `src/train_b4.py`
In [`src/train_b4.py`](file:///Users/aady/Documents/Minor%20antigrav/src/train_b4.py#L184-L245):
```python
# Lines 184-192:
model = keras.models.load_model(BACKBONE_PATH, compile=False)
for layer in model.layers[:-1]:
    layer.trainable = False
dense_layer = model.get_layer("dense")
dense_layer.trainable = True

# Lines 228-231 (Adversarial Step):
with tf.GradientTape(watch_accessed_variables=False) as tape_x:
    tape_x.watch(x_tilde)
    logits_tilde = model(x_tilde, training=False)  # <-- RETURNS PROBABILITIES p!
    loss_att = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_tilde)) # <-- COMPUTES LOSS ON p!
grad_x = tape_x.gradient(loss_att, x_tilde)

# Lines 240-245 (Parameter Optimization Step):
with tf.GradientTape() as tape_theta:
    logits_clean = model(x, training=False)         # <-- RETURNS PROBABILITIES p!
    logits_adv = model(x_adv, training=False)       # <-- RETURNS PROBABILITIES p_adv!
    loss_clean = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_clean))
    loss_adv = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_adv))
    total_loss = 0.5 * loss_clean + 0.5 * loss_adv
```

No layer replacement, activation modification, or logit inversion was performed.

---

## 3. Mathematical Analysis of the Implementation Error

### 3.1 What Standard Logistic Regression Requires
In standard binary logistic regression, let $z = W^T h + b \in \mathbb{R}^C$ denote the unbounded real-valued logit vector. The cross-entropy loss is:
$$\mathcal{L}_{\text{true}}(y, z) = - y \log \sigma(z) - (1 - y) \log (1 - \sigma(z))$$

The derivative with respect to the logit $z$ is linear and well-conditioned:
$$\frac{\partial \mathcal{L}_{\text{true}}}{\partial z} = \sigma(z) - y$$

The parameter gradient with respect to head weights $W$ is:
$$\nabla_W \mathcal{L}_{\text{true}} = h \cdot (\sigma(z) - y)^T$$

The input gradient with respect to image pixels $x$ is:
$$\nabla_x \mathcal{L}_{\text{true}} = \sum_{c=1}^C (\sigma(z_c) - y_c) \nabla_x z_c$$

### 3.2 What `train_b4.py` Actually Computed
In `train_b4.py`, the model output was $p = \sigma(z) \in (0, 1)$. Passing $p$ as the `logits` parameter to `sigmoid_cross_entropy_with_logits` computed:
$$\mathcal{L}_{\text{impl}}(y, p) = - y \log \sigma(p) - (1 - y) \log (1 - \sigma(p))$$
where:
$$\sigma(p) = \frac{1}{1 + e^{-p}}$$

Because $p \in [0, 1]$, the internal argument $\sigma(p)$ was artificially compressed into:
$$\sigma(p) \in [\sigma(0), \sigma(1)] = [0.500000, 0.731059]$$

### 3.3 Pathological Consequences:
1. **Severe Loss Floor & Ceiling Distortion:**
   - For a true negative ($y = 0$), the model could never achieve $\sigma(p) \to 0$. The minimum possible loss for a correct negative prediction was $-\log(1 - \sigma(0)) = -\log(0.5) \approx \mathbf{0.69315}$.
   - For a true positive ($y = 1$), the model could never achieve $\sigma(p) \to 1$. The minimum possible loss for a correct positive prediction was $-\log(\sigma(1)) = -\log(0.731059) \approx \mathbf{0.31326}$.
   - Every reported batch loss was strictly confined to $[\approx 0.31, \approx 1.31]$, explaining why the training log recorded flat losses hovering around $0.69$ throughout both epochs.
2. **Catastrophic Parameter Gradient Vanishing:**
   By the chain rule:
   $$\frac{\partial \mathcal{L}_{\text{impl}}}{\partial z} = \frac{\partial \mathcal{L}_{\text{impl}}}{\partial p} \cdot \frac{\partial p}{\partial z} = (\sigma(p) - y) \cdot p(1 - p)$$
   The true gradient $(\sigma(z) - y)$ was multiplied by an extra damping factor:
   $$\frac{(\sigma(p) - y)}{\sigma(z) - y} \cdot p(1 - p)$$
   Near saturation ($p \to 0$ or $p \to 1$), $p(1 - p) \to 0$, causing exponential gradient vanishing.
3. **Adversarial Perturbation Corruption:**
   The adversarial generation gradient was:
   $$\nabla_x \mathcal{L}_{\text{impl}} = \sum_{c=1}^C (\sigma(p_c) - y_c) \cdot p_c(1 - p_c) \nabla_x z_c$$
   The heavy weighting of $p(1 - p)$ caused intermediate probabilities to dominate the gradient while highly confident classes contributed near-zero gradients.

---

## 4. Controlled Empirical Verification Experiment

We constructed an isolated numerical benchmark on Apple Silicon M1 using identical weights from `checkpoints/b4/b4_seed42_final.weights.h5` and `FARMUR_CXR_B0.keras`:

```python
# Head Gradient Comparison (Norms)
B4 Implemented Loss:                0.7403
True Mathematical Logit Loss:       3.5110

B4 Head Gradient Norm:              0.053602
True Head Gradient Norm:            3.199512
Gradient Attenuation Ratio:         0.0168  (1.68% of true gradient)

# Input Gradient Comparison (Norms & Sign Agreement)
B4 Input Gradient Norm:             0.117753
True Input Gradient Norm:           2.046591
Input Gradient Attenuation Ratio:   0.0575  (5.75% of true gradient)
Input Gradient Sign Agreement:      53.65%  (Near random chance)
```

The sign agreement of **53.65%** confirms that the Fast-AT perturbations added during B4 training were essentially uncorrelated with true adversarial directions.

---

## 5. Scope of Impact on Project Results

The confirmation of this implementation error invalidates the interpretation of B4 as a successful adversarial defense:

1. **Stage B4 Pilot Results:** Checkpoints (`checkpoints/b4/b4_seed42_final.weights.h5`), training logs, and evaluations in [`results/b4/`](file:///Users/aady/Documents/Minor%20antigrav/results/b4) are **HISTORICALLY PRESERVED**, but must be explicitly documented as **pathologically trained under an erroneous loss objective**.
2. **Patient-Clustered Bootstrap Analysis:**
   - In [`results/statistical_analysis/bootstrap_patient_clustered_report.md`](file:///Users/aady/Documents/Minor%20antigrav/results/statistical_analysis/bootstrap_patient_clustered_report.md), the paired comparison claiming B4 improved PGD-10 robustness over B3 by $+0.2430$ ($[0.2270, 0.2596]$) must be qualified. The apparent robustness of B4 was not genuine adversarial resistance, but an artifact of severe logit negative-shift ($z \approx -8$) and gradient vanishing.
3. **Phase B7 Stress-Testing:** The anomalous behavior observed in B7 (where B4 PGD-10 AUC rose from $0.0816$ to $0.2283$ and required a hacked threshold $\tau=0.001$) is now fully explained: it was caused by evaluating a model with collapsed negative logits under an external linear evaluation head.

---

## 6. Corrected Training Implementation (For Stage 2B)

To correctly train Fast-AT, the sigmoid activation must be removed from the forward pass, and the classification head must output pure linear logits:

```python
def build_linear_fast_at_model(backbone_path: str, ckpt_init_path: str = None) -> keras.Model:
    """Builds a DenseNet-121 model with an unconstrained linear head (activation=None)."""
    backbone = keras.models.load_model(backbone_path, compile=False)
    gap_out = backbone.get_layer("global_average_pooling2d").output
    
    # Linear classification head (NO SIGMOID)
    linear_head = keras.layers.Dense(5, activation=None, name="linear_head")
    logits_out = linear_head(gap_out)
    
    model = keras.Model(inputs=backbone.inputs, outputs=logits_out, name="linear_fast_at_model")
    
    # Freeze backbone
    for layer in model.layers[:-1]:
        layer.trainable = False
    model.get_layer("linear_head").trainable = True
    
    if ckpt_init_path:
        with h5py.File(ckpt_init_path, "r") as f:
            W = f["layers/dense/vars/0"][:]
            b = f["layers/dense/vars/1"][:]
        linear_head.set_weights([W, b])
        
    return model

# In the training step:
# logits_clean = model(x, training=False)  <-- Pure linear logits z in (-inf, +inf)
# loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_clean)) <-- Mathematically exact!
```

---

## 7. Computational Cost Estimate for Corrected Retraining

If approved in a future experimental stage (Stage 2B):
- **Training Cohort:** $N = 3,200$ images (`data/splits/b4_train_cohort_3200.csv`), batch size 16 (200 batches/epoch).
- **Epochs:** 2 epochs.
- **Hardware:** Apple M1 (8 GB unified memory, MPS backend / CPU).
- **Benchmarked Step Time:** $\approx 5.1$ seconds per 16-image batch (forward pass + input gradient + backward pass).
- **Total Retraining Runtime:** $400 \text{ steps} \times 5.1 \text{ s} \approx 2,040 \text{ seconds} \approx \mathbf{34.0\text{ minutes}}$.
- **Full Core Evaluation Runtime ($N = 2,002$ under PGD-10):** $\approx \mathbf{45\text{ minutes}}$.

**Status:** Per Stage 2A boundaries, **no retraining was launched.**
