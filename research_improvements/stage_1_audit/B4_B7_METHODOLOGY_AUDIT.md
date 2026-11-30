# FARMUR-CXR Audit: B4 & B7 Adversarial Methodology and Cohort Audit
**Document Identifier:** `research_improvements/stage_1_audit/B4_B7_METHODOLOGY_AUDIT.md`  
**Investigation Focus:** Algorithmic Space of B4 (Image vs. Feature) and B7 Evaluation Cohort Discrepancies  
**Auditor:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 2026  

---

## 1. Executive Summary & Core Inconsistencies

ChatGPT flagged two major methodological concerns:
1. **B4 Perturbation Space Contradiction:**  
   The experimental description claimed Fast Adversarial Training with $\epsilon = 4/255$, whereas the mathematical methods document (`14_METHODS_AND_EQUATIONS.md`, Section 4.3) described perturbations on 1,024-dimensional feature embeddings $h_{\text{adv}} = h + \epsilon_h \text{sign}(\nabla_h \mathcal{L})$.
2. **B7 Evaluation Cohort Disparities:**  
   Some reports stated that adversarial evaluations were conducted on the full 2,002-image cohort, while others cited 128 or 256 images.

---

## 2. Definitive Audit of Stage B4 Fast-AT Codebase

We inspected the actual executed training code in `src/train_b4.py` (lines 180–255).

### 2.1 The Concrete Training Algorithm in `src/train_b4.py`
```python
@tf.function
def fast_at_train_step(x, y, eps, alpha):
    # Step A: Uniform random initial perturbation in [-eps, +eps]
    delta0 = tf.random.uniform(tf.shape(x), -eps, eps, dtype=tf.float32)
    x_tilde = tf.clip_by_value(x + delta0, 0.0, 1.0)

    # Step B: Compute input-gradient through frozen backbone in inference mode
    with tf.GradientTape(watch_accessed_variables=False) as tape_x:
        tape_x.watch(x_tilde)
        logits_tilde = model(x_tilde, training=False)
        loss_att = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_tilde))
    grad_x = tape_x.gradient(loss_att, x_tilde)

    # Step C: Single Fast-AT step with sign gradient, projection to L_inf ball, clipping to [0,1]
    x_adv = x_tilde + alpha * tf.sign(grad_x)
    x_adv = tf.clip_by_value(x_adv, x - eps, x + eps)
    x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)

    # Step D: Training forward pass on clean and adversarial images
    with tf.GradientTape() as tape_theta:
        logits_clean = model(x, training=False)
        logits_adv = model(x_adv, training=False)
        loss_clean = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_clean))
        loss_adv = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits_adv))
        total_loss = 0.5 * loss_clean + 0.5 * loss_adv

    # Step E: Backward pass for head parameters only and optimizer update
    grads = tape_theta.gradient(total_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
```

### 2.2 Answers to Methodological Questions
1. **Perturbation Space:** **IMAGE SPACE.** Perturbations $\delta \in \mathbb{R}^{224 \times 224 \times 3}$ were added directly to pixel inputs $x \in [0, 1]^{224 \times 224 \times 3}$.
2. **Backbone Gradient Flow:** **YES.** Input gradients $\nabla_x \mathcal{L}$ backpropagated through all 121 convolutional layers of DenseNet-121 in inference mode (`training=False`).
3. **Role of Frozen Backbone:** The frozen backbone was evaluated in forward passes and backward gradient-tape passes to generate exact pixel-level adversarial perturbations.
4. **Updated Parameters:** **ONLY THE CLASSIFICATION HEAD.** `dense_layer.trainable = True` ($W \in \mathbb{R}^{1024 \times 5}, b \in \mathbb{R}^5$, 5,125 trainable parameters). The backbone parameters remained frozen and bit-for-bit identical (verified by SHA-256 and post-training parameter equality checks).
5. **Perturbation Norm and Budget:** $L_\infty$ norm, with budget $\epsilon = 4.0 / 255.0 \approx 0.015686$ and step size $\alpha = 5.0 / 255.0 \approx 0.019608$.
6. **Algorithmic Qualification:** Does this qualify as Fast Adversarial Training (Wong et al., 2020)?  
   **YES.** This is the exact algorithm formulated by Wong, Rice & Kolter (ICLR 2020): single-step FGSM with uniform random initialization $\pm \epsilon$, step size $\alpha > \epsilon$, and projection onto the image $L_\infty$ ball. The only difference is that the feature representation was frozen to make execution feasible on commodity consumer hardware.
7. **Source of the Contradiction:**  
   The description in `14_METHODS_AND_EQUATIONS.md` Section 4.3 ("Feature-Space Fast-AT") was a **narrative documentation error**. The author mistakenly conflated feature caching in B2/B6 with the true image-space training executed in B4.

---

## 3. Definitive Audit of Stage B7 Evaluation Cohorts

We inspected `research_advancement/B7/run_b7_adversarial_and_corruptions.py` and audited `b7_robustness_curves.csv` and `b7_corruption_analysis.csv`.

### 3.1 Exact Cohort Sizes and Sampling Mechanics
In `run_b7_adversarial_and_corruptions.py` (lines 270–297):
1. **The $N = 244$ Stratified Core Cohort:**
   - Script intended to sample $N = 256$, but enforced patient-level clustering: `if len(indices_256) >= 240: break`.
   - Result: Exactly **$N = 244$ images across 72 unique patients** were selected.
   - Used for: Clean baseline, 9 Common Corruptions, and Multi-Budget FGSM ($\epsilon \in \{1/255, 2/255, 4/255\}$).
2. **The $N = 128$ PGD Core Cohort:**
   - Script sliced the first 128 images: `indices_128 = indices_256[:128]`.
   - Result: Exactly **$N = 128$ images (8 batches) across 36 unique patients**.
   - Used for: Multi-Budget PGD-10 ($\epsilon \in \{1/255, 2/255, 4/255\}$).
3. **The Full $N = 2,002$ Core Cohort:**
   - In B7, the full 2,002 cohort was **NOT re-evaluated under PGD-10** due to runtime constraints on the M1 CPU ($\sim 75$ minutes per model).
   - Only the clean baseline was evaluated on all 2,002 images in B7.

### 3.2 Comparability Analysis: B3 vs. B7
Can the B3 and B7 adversarial numbers be directly compared? **NO.**

| Evaluation Dimension | Stage B3 Baseline | Stage B7 Robustness Engine |
|:---|:---|:---|
| **Evaluation Cohort Size** | Full $N = 2,002$ frontal images | Stratified sub-cohort: $N = 128$ (PGD-10) and $N = 244$ (FGSM) |
| **Unique Patient Count** | 660 unique patients | 36 patients ($N=128$) / 72 patients ($N=244$) |
| **Output Pipeline** | Distorted Double-Sigmoid ($\sigma(\sigma(z)) > 0.50$) | True Linear Logits ($z \in \mathbb{R}^5$, unconstrained) |
| **Backbone Evaluation** | Pre-activated probabilities as logits | Clean linear logits from GAP layer |
| **Standard BCE PGD-10 AUC** | **0.0156 ± 0.0085** (5 seeds, N=2,002) | **0.0510** (Seed 42, N=128) |
| **Fast-AT PGD-10 AUC** | **0.2595** (Seed 42, N=2,002, distorted) | **0.2283** (Seed 42, N=128, exact) |

**Core Conclusion:**  
Both B3 and B7 prove the identical scientific phenomenon: **catastrophic adversarial rank inversion** ($\text{AUC} < 0.10$ for Standard BCE vs. $\sim 0.23 - 0.26$ for Fast-AT). However, the numbers cannot be directly equated because B3 used the full 2,002 cohort under the double-sigmoid pipeline, whereas B7 used clean linear logits on a 128-image subset.

---

## 4. Reproducible Procedure for Stage 2 Rerun (Prepared for Authorization)

To definitively reconcile B3 and B7 without cohort or pipeline differences, we have designed the exact procedure to evaluate PGD-10 on the **full $N = 2,002$ cohort using pure linear logits across all 5 seeds**:

```python
# Standalone evaluation blueprint (for Stage 2 execution):
# 1. Load data/splits/b3_core_cohort_2002.csv (all 2,002 images).
# 2. Reconstruct pure linear model: DenseNet-121 backbone + linear head (activation=None).
# 3. Load checkpoints: b2_b_seed{42..46}.weights.h5 and b4_seed42_final.weights.h5.
# 4. Execute exact PGD-10: eps=4/255, alpha=1/255, 10 iterations, random uniform start.
# 5. Compute exact macro ROC-AUC, PR-AUC, F1, sensitivity, specificity, and ECE.
# Runtime estimate: ~75 min per model on Apple M1 (total ~7.5 hours for all 6 models).
```

> [!IMPORTANT]
> **Stage 1 Compliance:**  
> In strict adherence to Stage 1 execution rules, **this rerun was NOT executed during Stage 1**. It is fully documented here and in `REQUIRED_RERUNS.md` for user approval prior to Stage 2.
