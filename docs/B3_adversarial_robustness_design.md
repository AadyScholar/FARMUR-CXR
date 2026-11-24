# FARMUR-CXR: Stage B3 Adversarial Robustness Design & Feasibility Audit
**Academic B.Tech Minor Project: Fairness-Aware & Adversarially Robust Chest X-ray Classification**  
*Author:* Antigravity Agentic Assistant (on behalf of Aady)  
*Date:* November 18, 2026  
*Status:* Complete Pre-Execution Design Document (Read-Only / Non-Executing)  
*Target Environment:* Apple MacBook Air M1 (8 GB Unified Memory, macOS, MPS / CPU backend)  

---

## 1. Executive Summary

This document establishes the scientific, algorithmic, and computational design for **Stage B3: Adversarial Robustness Evaluation and Feasibility Analysis** in the FARMUR-CXR project.

### A. Context & Stage B2 Transition
Stage B2 successfully evaluated two loss formulations across five matched random seeds (42–46) on pre-computed DenseNet-121 feature representations ($d = 1024$) using 162,155 patient-partitioned training images and 28,872 held-out internal validation images. The audited Stage B2 results definitively established that:
1. The historical B0 baseline failure was a mathematical collapse under the batch-wise Macro Soft-F1 formulation, characterized by runaway positive saturation ($\hat{y} \ge 0.99$ for 100% of Atelectasis and Pleural Effusion predictions), optimizer accumulator collapse ($v_W \sim 10^{-20}$ to $10^{-37}$), and sub-random inverted logit rankings ($\text{ROC-AUC} \approx 0.44 - 0.47$).
2. Numerically stable Binary Cross-Entropy (BCE) with logits completely eradicated high output saturation (0.00% across all classes and seeds), restored optimizer stability ($v_W \sim 10^{-4}$), and significantly improved true discriminatory ranking:
   $$\text{Macro ROC-AUC (Logits): } 0.6983 \pm 0.0006 \quad (\bar{\Delta} = +0.1365, \; 95\%\text{ CI: } [+0.0792, +0.1938])$$
   $$\text{Macro PR-AUC (Average Precision): } 0.3961 \pm 0.0004 \quad (\bar{\Delta} = +0.1157, \; 95\%\text{ CI: } [+0.0760, +0.1554])$$

All ten B2 checkpoints and audit logs are frozen and preserved. Stage B3 now moves from clean loss-function stabilization to **adversarial robustness characterization**.

### B. Core Scientific Focus for Stage B3
1. **Adversarial Evaluation Precedes Adversarial Training:** Before attempting adversarial training, we must first measure the baseline vulnerability of the clean, well-conditioned BCE model under rigorously defined, clinically sensible threat models.
2. **Strict Separation of Input Spaces:** We formally delineate **image-space perturbations** (acting on $224 \times 224 \times 3$ pixel arrays before the 121-layer DenseNet backbone) from **feature-space perturbations** (acting on 1,024-dimensional latent vectors directly before the linear head). Feature-space attacks are recognized as off-manifold mathematical stress tests, not realistic clinical attacks.
3. **Multi-Label Adversarial Metrics:** Adversarial robustness in multi-label clinical diagnosis cannot be captured by standard single-label accuracy. We define multi-label attack objectives, per-pathology degradation curves, and distinct false-positive vs. false-negative evasion metrics.
4. **Feasibility on 8 GB M1 Hardware:** Complete end-to-end gradient backpropagation through DenseNet-121 across 28,872 validation images is computationally demanding on unified memory. We propose a staged evaluation protocol utilizing a verified, patient-stratified core cohort ($N = 2,000$ images) for multi-epsilon curves, with final single-point verification on the complete cohort.

---

## 2. Current Model & Checkpoint Inventory

Stage B3 builds upon the verified model artifacts generated across Stages B0, B1, B1-R, and B2. No existing artifacts will be altered or overwritten.

### A. Architectural Pipeline
The complete diagnostic pipeline consists of two distinct components:
1. **Feature Extractor ($f_\phi: \mathcal{X} \to \mathcal{H}$):**
   - Backbone: DenseNet-121 pre-trained on ImageNet.
   - Input format: $224 \times 224 \times 3$ RGB float32 pixels scaled strictly to $[0.0, 1.0]$ via nearest-neighbor resampling.
   - Output layer: `global_average_pooling2d` producing latent vectors $h \in \mathbb{R}^{1024}$.
   - Weights: Sourced from `FARMUR_CXR_B0.keras` (SHA256: `57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b`).
2. **Classification Head ($g_\theta: \mathcal{H} \to \mathcal{Z}$):**
   - Single linear layer: `Dense(5)` with weights $W \in \mathbb{R}^{1024 \times 5}$ and bias $b \in \mathbb{R}^5$ (5,125 parameters).
   - Logit output: $z = h W + b \in \mathbb{R}^5$.
   - Probability output: $p = \sigma(z) \in [0.0, 1.0]^5$.
   - Target findings: Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion.

```
[Raw CXR Image] -> [Nearest Resize 224x224 & /255.0] -> [DenseNet-121 Backbone] -> [GAP (1024-d)] -> [Dense(5) Head] -> [Logits z / Probs p]
   x in [0,1]                   x in [0,1]                  Frozen f_phi               h in R^1024        Trained g_theta          5 Pathologies
```

### B. Frozen Checkpoint Roster

| Checkpoint Identifier | Objective Arm | Seed | Primary Logit AUC | Primary PR-AUC (AP) | Checkpoint Path | Integrity Status |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `b2_b_seed42_step23880` | B2-B (BCE) | 42 | 0.6979 | 0.3956 | [b2_b_seed42_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_b_seed42_step23880.weights.h5) | **COMMITTED (Primary)** |
| `b2_b_seed43_step23880` | B2-B (BCE) | 43 | 0.6988 | 0.3962 | [b2_b_seed43_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_b_seed43_step23880.weights.h5) | **COMMITTED** |
| `b2_b_seed44_step23880` | B2-B (BCE) | 44 | 0.6982 | 0.3967 | [b2_b_seed44_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_b_seed44_step23880.weights.h5) | **COMMITTED** |
| `b2_b_seed45_step23880` | B2-B (BCE) | 45 | 0.6976 | 0.3962 | [b2_b_seed45_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_b_seed45_step23880.weights.h5) | **COMMITTED** |
| `b2_b_seed46_step23880` | B2-B (BCE) | 46 | 0.6992 | 0.3959 | [b2_b_seed46_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_b_seed46_step23880.weights.h5) | **COMMITTED** |
| `b2_a_seed42_step23880` | B2-A (Soft-F1) | 42 | 0.5921 | 0.3016 | [b2_a_seed42_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_a_seed42_step23880.weights.h5) | **COMMITTED (Reference)** |
| `b2_a_seed43_step23880` | B2-A (Soft-F1) | 43 | 0.4856 | 0.2279 | [b2_a_seed43_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_a_seed43_step23880.weights.h5) | **COMMITTED (Reference)** |
| `b2_a_seed44_step23880` | B2-A (Soft-F1) | 44 | 0.5882 | 0.2984 | [b2_a_seed44_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_a_seed44_step23880.weights.h5) | **COMMITTED (Reference)** |
| `b2_a_seed45_step23880` | B2-A (Soft-F1) | 45 | 0.5507 | 0.2722 | [b2_a_seed45_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_a_seed45_step23880.weights.h5) | **COMMITTED (Reference)** |
| `b2_a_seed46_step23880` | B2-A (Soft-F1) | 46 | 0.5927 | 0.3021 | [b2_a_seed46_step23880.weights.h5](file:///Users/aady/Documents/Minor%20antigrav/checkpoints/b2/b2_a_seed46_step23880.weights.h5) | **COMMITTED (Reference)** |

*Recommendation:* The primary model for Stage B3 robustness characterization is `b2_b_seed42_step23880` (BCE with logits), with multi-seed verification extending across Seeds 43–46 to establish inter-seed variance in robustness.

---

## 3. Threat Model Comparison: Image Space vs. Feature Space

A rigorous clinical adversarial evaluation must formalize the threat model across five dimensions: attacker knowledge, attacker intent, input space, perturbation geometry, and clinical plausibility.

```
+-------------------------------------------------------------------------------------------------------+
|                                    THREAT MODEL TAXONOMY                                              |
+-------------------------------------------------------------------------------------------------------+
| Attack Space    | Input Perturbed    | Transformation Pipeline           | Clinical Realism           |
|-----------------+--------------------+-----------------------------------+----------------------------|
| Image-Space     | Pixel Array        | delta_x -> Backbone -> GAP -> Head| REALISTIC: Digital PACS /  |
|                 | x in [0,1]^(224x224)| Non-linear filtering & pooling   | scanner interception attack|
|-----------------+--------------------+-----------------------------------+----------------------------|
| Feature-Space   | Latent Vector      | delta_h -> Linear Head            | SYNTHETIC: Off-manifold,   |
|                 | h in R^1024        | Direct linear projection W*h + b  | requires internal RAM hack |
+-------------------------------------------------------------------------------------------------------+
```

### A. Scientific Differences: Image Space vs. Feature Space

#### 1. Image-Space Attacks ($x \in [0, 1]^{224 \times 224 \times 3}$)
- **Mechanics:** The adversary adds a perturbation mask $\delta_x$ directly to the scaled input image:
  $$x_{\text{adv}} = \operatorname{clip}_{[0, 1]}(x + \delta_x), \quad \|\delta_x\|_p \le \epsilon$$
- **Gradient Path:** Computing $\delta_x$ requires differentiating the loss through the linear head, through the GAP layer, and back through all 121 convolutional layers of DenseNet:
  $$\nabla_x \mathcal{L} = \left(\frac{\partial h}{\partial x}\right)^T W \nabla_z \mathcal{L}$$
- **Scientific Significance:** This represents a genuine physical/digital threat. An attacker intercepting DICOM radiographs between the image acquisition console and the hospital Picture Archiving and Communication System (PACS) can introduce subtle imperceptible noise to mislead automated triage algorithms.
- **Backbone Filtering Effect:** The convolutional kernels, non-linear activations (ReLU), and spatial average pooling operations in DenseNet act as spatial low-pass filters. High-frequency pixel perturbations must align constructively across deep layers to alter the pooled representation $h$.

#### 2. Feature-Space Attacks ($h \in \mathbb{R}^{1024}$)
- **Mechanics:** The adversary adds a vector $\delta_h$ directly to the pooled 1,024-dimensional feature vector:
  $$h_{\text{adv}} = h + \delta_h, \quad \|\delta_h\|_p \le \epsilon_h$$
- **Gradient Path:** Differentiating with respect to $h$ involves only the linear head:
  $$\nabla_h \mathcal{L} = W \nabla_z \mathcal{L}$$
  For an $L_\infty$ feature attack, the perturbation is simply:
  $$\delta_h = \epsilon_h \operatorname{sign}(W \nabla_z \mathcal{L})$$
- **Scientific Significance & Critical Limitations:**
  - **Off-Manifold Problem:** The manifold of valid chest X-ray features $\mathcal{M} = \{f_\phi(x) \mid x \in \mathcal{X}\}$ occupies a low-dimensional sub-manifold embedded within $\mathbb{R}^{1024}$. An arbitrary feature perturbation $h + \delta_h$ almost certainly pushes the representation off-manifold. There may exist no physically realizable chest X-ray image $x^*$ whose representation equals $h + \delta_h$.
  - **Unrealistic Threat Model:** A feature attack assumes an attacker has compromised the internal memory of the inference execution runtime, bypassed operating system protections, and modified intermediate GPU/CPU tensors. If an adversary possessed such execution privileges, they would simply overwrite the diagnostic prediction directly.
- **Utility:** Feature-space perturbation is **not** an evaluation of chest X-ray robustness. However, it serves as an ultra-fast analytical diagnostic of linear decision-boundary geometry and margin distribution.

*Design Verdict:* Image-space attacks constitute the **primary, scientifically valid robustness benchmark** for Stage B3. Feature-space attacks are retained strictly as a secondary, non-clinical diagnostic probe of head margins.

---

## 4. Threat Model Formalization for Multi-Label Clinical Chest X-rays

In multi-label classification, each radiograph can simultaneously present multiple non-exclusive findings (e.g., both Atelectasis and Pleural Effusion). Standard multi-class threat models (such as forcing $\arg\max_k z_k \ne y$) are mathematically inapplicable.

### A. Attacker Capabilities (White-Box vs. Gray-Box)
1. **White-Box Threat Model (Primary Standard):**
   - The attacker has complete knowledge of the feature extractor architecture, linear head weights $W$ and bias $b$, input preprocessing specifications, and loss formulations.
   - White-box attacks represent the gold standard under Kerckhoffs' principle, providing a rigorous empirical lower bound on model robustness.
2. **Gray-Box Threat Model (Surrogate Transfer):**
   - The attacker calculates adversarial perturbations on a surrogate model (e.g., a standard PyTorch DenseNet-121 or an independently trained linear head) and transfers them to the target model. Evaluates transferability across training configurations.

### B. Attacker Objectives in Multi-Label Medical Imaging
We formalize four distinct adversarial objectives:

1. **Untargeted Multi-Label Loss Maximization (BCE-Ascent):**
   The attacker seeks to maximize the multi-label cross-entropy loss across all 5 heads:
   $$\mathcal{L}_{\text{BCE}}(z(x), y) = \sum_{c=1}^5 \left[ -y_c \log \sigma(z_c(x)) - (1 - y_c) \log (1 - \sigma(z_c(x))) \right]$$
   - Pushes present pathologies toward negative infinity ($z_c \to -\infty$) and absent findings toward positive infinity ($z_c \to +\infty$).
   - Standard benchmark for general robustness degradation.

2. **False-Negative Evasion Attack (Clinical Omission):**
   The attacker specifically attempts to suppress true positive disease detections, creating false negatives:
   $$\mathcal{L}_{\text{FN}}(z(x), y) = \sum_{c=1}^5 y_c \cdot \log(1 + e^{z_c(x)})$$
   - Minimizes logits for all true-positive findings ($y_c = 1$).
   - *Clinical Impact:* A critically ill patient (e.g., severe Pneumothorax or Edema) is triaged as healthy, delaying urgent clinical intervention.

3. **False-Positive Attack (Clinical Commission):**
   The attacker attempts to induce false positive findings on healthy lungs:
   $$\mathcal{L}_{\text{FP}}(z(x), y) = \sum_{c=1}^5 (1 - y_c) \cdot \log(1 + e^{-z_c(x)})$$
   - Maximizes logits for all true-negative findings ($y_c = 0$).
   - *Clinical Impact:* Causes healthy patients to undergo unnecessary invasive procedures, thoracic drainage, or inappropriate pharmacological treatment.

4. **Multi-Label TRADES Formulation (Bernoulli KL-Divergence):**
   For un-labeled or label-agnostic evaluation, the attacker maximizes the symmetric multi-label Bernoulli KL divergence between clean logits $z(x)$ and perturbed logits $z(x_{\text{adv}})$:
   $$\mathcal{L}_{\text{KL}}(z(x), z(x_{\text{adv}})) = \frac{1}{5} \sum_{c=1}^5 \left[ \sigma(z_c) \log \frac{\sigma(z_c)}{\sigma(z_{c,\text{adv}})} + (1 - \sigma(z_c)) \log \frac{1 - \sigma(z_c)}{1 - \sigma(z_{c,\text{adv}})} \right]$$

---

## 5. Proposed Attack Algorithms & Parameter Specifications

### A. Adversarial Attack Formulations

#### 1. Fast Gradient Sign Method (FGSM, $L_\infty$)
Single-step baseline attack:
$$x_{\text{adv}} = \operatorname{clip}_{[0, 1]}\left(x + \epsilon \operatorname{sign}\left(\nabla_x \mathcal{L}(z(x), y)\right)\right)$$
- *Role:* Fast screening benchmark; detects extreme gradient sensitivity.

#### 2. Projected Gradient Descent (PGD, $L_\infty$)
The primary multi-step white-box attack with random initialization:
$$x^{(0)} = \operatorname{clip}_{[0, 1]}\left(x + \mathcal{U}(-\epsilon, +\epsilon)\right)$$
$$x^{(t+1)} = \operatorname{clip}_{[0, 1]}\left(\operatorname{proj}_{B_\infty(x, \epsilon)}\left(x^{(t)} + \alpha \operatorname{sign}\left(\nabla_{x^{(t)}} \mathcal{L}(z(x^{(t)}), y)\right)\right)\right)$$
- Step size: $\alpha = \epsilon / 4$ (or $\alpha = 1/255$ for $\epsilon = 4/255$).
- Iterations: $K = 10$ steps on M1 hardware (preserving `SPEC.md` mandate).

#### 3. $L_2$-Bounded Projected Gradient Descent (PGD, $L_2$)
Iterative normalized gradient ascent projected onto the Euclidean sphere:
$$x^{(t+1)} = \operatorname{clip}_{[0, 1]}\left(\operatorname{proj}_{B_2(x, \epsilon_2)}\left(x^{(t)} + \alpha_2 \frac{\nabla_x \mathcal{L}}{\|\nabla_x \mathcal{L}\|_2}\right)\right)$$
- Evaluates robustness to distributed perturbations across the entire chest cavity rather than worst-case single-pixel bounds.

#### 4. Common Medical Image Corruptions (Non-Adversarial Baseline Suite)
To prevent conflating adversarial vulnerability with ordinary sensor noise, a non-adversarial corruption suite must be evaluated concurrently:
- **Gaussian Sensor Noise:** $x_{\text{corr}} = \operatorname{clip}_{[0, 1]}(x + \mathcal{N}(0, \sigma^2))$, simulating detector readout noise.
- **Quantum Mottle (Poisson Noise):** Simulating low-dose radiation imaging conditions.
- **Contrast Attenuation:** $x_{\text{corr}} = \operatorname{clip}_{[0, 1]}(\gamma (x - 0.5) + 0.5)$, simulating radiograph under-penetration or over-penetration.
- **Spatial Rotation & Translation:** Small affine perturbations ($\pm 5^\circ$ rotation, $\pm 5\%$ translation) simulating patient positioning variability.

```
+---------------------------------------------------------------------------------------------------------+
|                                    CANDIDATE PERTURBATION RANGES                                        |
+---------------------------------------------------------------------------------------------------------+
| Attack Metric       | Candidate Grid (Scaled [0,1]) | Fractional Representation | Visual Perceptibility |
|---------------------+-------------------------------+---------------------------+-----------------------|
| PGD / FGSM L_inf    | 0.000000                      | Clean Baseline            | Bit-identical image   |
| PGD / FGSM L_inf    | 0.003922                      | 1 / 255.0                 | Sub-visual noise      |
| PGD / FGSM L_inf    | 0.007843                      | 2 / 255.0                 | Imperceptible         |
| PGD / FGSM L_inf    | 0.015686                      | 4 / 255.0 (SPEC Baseline) | Subtle zoom grain     |
| PGD / FGSM L_inf    | 0.031373                      | 8 / 255.0 (Stress Test)   | Clearly visible grain |
|---------------------+-------------------------------+---------------------------+-----------------------|
| PGD L_2             | 1.0, 3.0, 5.0                 | Euclidean norm over 150k  | Subtle to noticeable  |
| Gaussian Noise      | sigma in {0.01, 0.02, 0.05}   | Pixel standard deviation  | Simulates PACS mottle |
| Contrast Scaling    | gamma in {0.7, 0.85, 1.15}    | Linear contrast stretch   | Under/over-exposure   |
+---------------------------------------------------------------------------------------------------------+
```

---

## 6. Staged B3 Experimental Protocol

We recommend structuring Stage B3 into three strictly gated phases:

```
+------------------+      Approval      +------------------+      Approval      +------------------+
|    Stage B3-A    |  --------------->  |    Stage B3-B    |  --------------->  |    Stage B3-C    |
|  Clean Baseline  |                    |   Adversarial    |                    |   Adversarial    |
|   Verification   |                    |    Evaluation    |                    | Training (Opt.)  |
+------------------+                    +------------------+                    +------------------+
```

### Stage B3-A: Clean Baseline Verification & Protocol Invariants
- **Objective:** Establish the deterministic clean baseline performance of the selected B2-B model (`b2_b_seed42_step23880`) on the uncorrupted internal validation cohort ($N = 28,872$ images).
- **Checks:**
  1. Verify cryptographic hash of model checkpoint and split files.
  2. Confirm that clean baseline ROC-AUC matches audited Stage B2 values ($0.6979$ logit AUC, $0.3956$ PR-AUC).
  3. Pre-freeze all evaluation parameters and random seeds.

### Stage B3-B: Multi-Strength Adversarial Evaluation
- **Objective:** Subject the frozen B2-B model to the full spectrum of attack strengths without updating model weights.
- **Experimental Arms in B3-B:**
  1. **Arm B3-B.1 (PGD-10 $L_\infty$ Curve):** Evaluate across $\epsilon \in \{1/255, 2/255, 4/255, 8/255\}$.
  2. **Arm B3-B.2 (FGSM $L_\infty$ Curve):** Single-step comparison to evaluate whether multi-step iterations are necessary.
  3. **Arm B3-B.3 (PGD $L_2$ Curve):** Evaluate across $\epsilon_2 \in \{1.0, 3.0, 5.0\}$.
  4. **Arm B3-B.4 (Common Corruptions Suite):** Evaluate Gaussian noise and contrast attenuation to establish natural degradation baselines.
  5. **Arm B3-B.5 (Feature-Space Probe):** Fast mathematical probe of head margin sensitivity ($L_\infty$ on $h$).

### Stage B3-C: Adversarial Training (Scientific Feasibility & Assessment)
- **Objective:** Evaluate whether retraining the linear head (or fine-tuning the backbone) under an adversarial objective (TRADES or PGD-BCE) provides genuine robustness without unacceptable degradation of clean diagnostic accuracy.
- **Scientific Justification Gate:** Adversarial training introduces a well-documented **robustness-accuracy trade-off** (Tsipras et al., 2018). In chest radiograph interpretation, clean accuracy degradation directly causes real-world false negatives on clinical patients. Therefore, adversarial training is scientifically justified if and only if:
  1. The clean model demonstrates severe vulnerability under imperceptible attacks ($\epsilon \le 2/255$).
  2. Adversarial retraining improves robust AUC by $\ge 3$ points while sacrificing $\le 1.0$ point in clean AUC (per `SPEC.md` Decision Rules).

---

## 7. Evaluation Metrics & Statistical Methodology

In multi-label clinical settings, adversarial evaluation metrics must be carefully distinguished:

### A. Primary & Secondary Metrics
1. **Robust Macro Logit ROC-AUC:** Primary threshold-independent metric. Continuous logits $z(x_{\text{adv}})$ avoid tie distortion.
2. **Robust Macro PR-AUC (Average Precision):** Evaluates precision-recall degradation under class imbalance.
3. **Relative Degradation ($\Delta_{\text{rob}}(\epsilon)$):**
   $$\Delta_{\text{rob}}(\epsilon) = \text{MacroAUC}_{\text{clean}} - \text{MacroAUC}_{\text{adv}}(\epsilon)$$
4. **Per-Pathology Vulnerability Profiles:** Measuring which clinical findings (e.g. subtle Pneumothorax vs. prominent Cardiomegaly) are most fragile to adversarial noise.

### B. Multi-Label Attack Success Metrics
Because multi-label outputs do not have a single class label, standard Attack Success Rate (ASR) must be broken down into:
- **Clinical False Negative Rate at Threshold 0.5 ($\text{FNR}_{\text{adv}}$):** Fraction of true positive disease findings flipped to negative.
- **Clinical False Positive Rate at Threshold 0.5 ($\text{FPR}_{\text{adv}}$):** Fraction of true negative findings flipped to positive.
- **Mean Hamming Distance Degradation:** Average number of label prediction flips per patient image.

### C. Demographic Subgroup Robustness & Disparity Tracking
Adversarial attacks may disproportionately impact specific demographic groups if minority groups have smaller margin distances to the decision boundary:
- Evaluate robust ROC-AUC and degradation $\Delta_{\text{rob}}(\epsilon)$ across:
  - Sex: Male ($N = 17,074$), Female ($N = 11,798$)
  - Age: 0–40 ($N = 4,280$), 41–60 ($N = 9,110$), 61–75 ($N = 8,966$), >75 ($N = 6,516$)
- Compute the **Robust Fairness Gap**:
  $$\text{Gap}_{\text{sex}}(\epsilon) = |\text{AUC}_M(\epsilon) - \text{AUC}_F(\epsilon)|$$
  $$\text{Gap}_{\text{age}}(\epsilon) = \max_{k} \text{AUC}_k(\epsilon) - \min_{k} \text{AUC}_k(\epsilon)$$

### D. Prevention of Data Leakage & Evaluation Isolation
1. **Zero Attack Tuning on Evaluation Set:** Attack hyperparameters ($K = 10$ steps, step size $\alpha = \epsilon / 4$) are pre-fixed according to standard mathematical literature and `SPEC.md`. They must never be adjusted based on validation cohort scores.
2. **Isolation of Validation Cohort:** The internal validation cohort ($N = 28,872$) is used strictly for evaluation. Adversarial examples generated during evaluation are never saved into training directories or fed into model parameter updates.

---

## 8. Computational Feasibility & Hardware Constraints (MacBook Air M1)

A realistic engineering assessment is vital to prevent multi-day freezes or out-of-memory (OOM) crashes on the target hardware.

```
+---------------------------------------------------------------------------------------------------------+
|                                  HARDWARE & WORKLOAD PROFILE                                            |
+---------------------------------------------------------------------------------------------------------+
| Parameter                   | Available System Resource / Specification                                 |
|-----------------------------+---------------------------------------------------------------------------|
| Architecture                | Apple M1 (8 cores: 4 performance + 4 efficiency)                          |
| Unified Memory (RAM)        | 8,192 MB (Unified CPU / GPU memory)                                       |
| OS Advisory Memory Ceiling  | ~5,500 MB (Exceeding causes aggressive compressed swap and paging)        |
| Target Acceleration Backend | Apple Metal Performance Shaders (MPS / TF-Metal)                          |
+---------------------------------------------------------------------------------------------------------+
```

### A. Detailed Computational Breakdown

#### 1. Image-Space PGD Evaluation
- Input shape: $(B, 224, 224, 3)$ float32 $\implies 602$ KB per image.
- DenseNet-121 forward pass: $\approx 7.0$ million parameters, $\approx 2.8$ GFLOPs per image.
- DenseNet-121 backward pass (gradient to input pixels): requires retaining all intermediate activations across 121 layers in memory. Memory footprint is $\approx 45$ MB per image during backpropagation.
- At batch size 16: peak activation memory during gradient computation is $\approx 720$ MB, which fits comfortably within the 8 GB unified memory.
- **Estimated Throughput on M1:**
  - Forward-only inference (measured in B2 feature extraction): $\approx 210$ images/second.
  - Forward + backward pass to input pixels: $\approx 40 - 50$ images/second.
  - PGD-10 (10 iterative steps per image): $\approx 4 - 5$ images/second.
- **Total Cohort Runtime Estimation ($N = 28,872$ images):**
  - Evaluating the entire validation cohort for 1 attack strength:
    $$T = \frac{28,872 \text{ images}}{4.5 \text{ images/sec}} \approx 6,416 \text{ seconds} \approx \mathbf{1.78 \text{ hours}}$$
  - Evaluating 4 attack strengths ($\epsilon \in \{1/255, 2/255, 4/255, 8/255\}$):
    $$4 \times 1.78 \text{ hours} \approx \mathbf{7.1 \text{ hours}}$$
  - *Risk:* Running 7 hours of continuous MPS GPU computation on an 8 GB MacBook Air will cause severe thermal throttling and risk memory fragmentation.

#### 2. Stratified Sub-Cohort Strategy (Recommended Solution)
To make image-space evaluation fast, deterministic, and safe on the M1, we propose a two-tiered evaluation protocol:
- **Core Stratified Benchmark Cohort ($N = 2,000$ images, 700+ patients):**
  - Fully patient-stratified random sample from the validation cohort preserving exact marginal disease prevalences and demographic distributions.
  - PGD-10 evaluation runtime per $\epsilon$:
    $$T = \frac{2,000 \text{ images}}{4.5 \text{ images/sec}} \approx 444 \text{ seconds} \approx \mathbf{7.4 \text{ minutes}}$$
  - Evaluating the full 4-point $\epsilon$ curve takes $\approx 30$ minutes!
- **Full Cohort Final Anchor ($N = 28,872$ images):**
  - Run once at the standardized `SPEC.md` benchmark point ($\epsilon = 4/255$) as an unattended background process.

#### 3. Feasibility of Adversarial Training on M1 (Stage B3-C)
- Training DenseNet-121 end-to-end with TRADES or PGD-10 across 162,155 images for 2.36 epochs:
  - Total samples: $162,155 \times 2.36 \approx 382,000$ training updates.
  - Each update requires 10 PGD steps $\implies 3.82 \times 10^6$ forward-backward passes.
  - Runtime on M1 at 40 passes/second: $\approx 95,500$ seconds $\approx \mathbf{26.5 \text{ hours}}$!
- *Verdict on Adversarial Training:* End-to-end image-space adversarial training is **not feasible** for rapid local iteration on an 8 GB M1 MacBook Air without external GPU acceleration (NVIDIA A100 / RTX 4090). However, **feature-space adversarial training** (perturbing frozen 1,024-d features) takes only ~45 seconds on M1 and is 100% feasible locally.

---

## 9. Research Integrity & Epistemic Boundaries

In accordance with standing AGENTS.md rules, this design incorporates strict scientific guardrails:

1. **No Robustness Over-Claiming:** A model surviving an $L_\infty$ attack at $\epsilon = 1/255$ is **not** "robust." Robustness is defined as a degradation function across a curve of perturbation budgets.
2. **Clinical Authenticity:** $L_\infty$ and $L_2$ pixel perturbations are mathematical constructs, not physical radiograph artifacts. We will explicitly document that surviving high-frequency pixel noise does not guarantee resilience against real-world clinical shifts (such as pleural fluid gravity layering, portable vs. standing X-ray machines, or chest tube insertions).
3. **Fairness Rigor:** A small difference in robust AUC between demographic groups (e.g. sex gap $< 0.01$) must never be reported as "proof of algorithmic fairness." If both groups suffer severe degradation, the model is uniformly broken, not fair.
4. **Honesty Rules:** All reported numbers in Stage B3 must originate from completed execution logs and JSON traces. No numbers will ever be projected, estimated, or extrapolated.

---

## 10. Recommended Experiment Sequence for Stage B3

We recommend executing Stage B3 in the following sequential order:

```
[Phase B3-A] Clean Baseline Verification (Model b2_b_seed42 on N=28,872 validation images)
    │
    ▼
[Phase B3-B.1] Feature-Space Analytical Probe (Linear Head Margin Diagnostic, N=28,872, <1 min)
    │
    ▼
[Phase B3-B.2] Image-Space Smoke Test (N=50 images, verify PGD-10 gradient tape & memory footprint)
    │
    ▼
[Phase B3-B.3] Multi-Strength PGD-10 Robustness Curve (N=2,000 Stratified Cohort, eps in {1,2,4,8}/255, ~30 min)
    │
    ▼
[Phase B3-B.4] Common Image Corruptions Baseline (Gaussian noise & contrast scaling, N=2,000)
    │
    ▼
[Phase B3-B.5] Full Cohort Anchor Verification (N=28,872 validation images, eps=4/255 PGD-10)
    │
    ▼
[Phase B3-B.6] Synthesis & Stage B3 Final Adversarial Audit Report
```

---

## 11. Exact Approval Decisions Required from Operator

Before executing any code or gradient calculations for Stage B3, the operator must review and explicitly decide upon the following four questions:

1. **Selection of Primary Model Checkpoint:**
   - *Option A (Recommended):* Use the completed Stage B2 Seed 42 BCE model (`b2_b_seed42_step23880.weights.h5`).
   - *Option B:* Evaluate all 5 BCE seed checkpoints (Seeds 42–46) to report inter-seed robustness confidence intervals.
2. **Evaluation Cohort Sizing for Multi-Epsilon Curves:**
   - *Option A (Recommended for M1):* Run the 4-point $\epsilon$ curve on a patient-stratified core cohort ($N = 2,000$ images, ~30 min runtime), followed by single-point full-cohort verification ($N = 28,872$, $\epsilon = 4/255$).
   - *Option B:* Run the full 4-point $\epsilon$ curve on all 28,872 images (~7.1 hours background runtime).
3. **Inclusion of Non-Adversarial Corruption Baseline:**
   - *Decision:* Confirm whether to include Gaussian sensor noise and contrast attenuation as separate corruption baselines to isolate adversarial vulnerability from ordinary radiograph sensor noise.
4. **Scope of Stage B3-C (Adversarial Training):**
   - *Decision:* Confirm that Stage B3 will focus strictly on **adversarial evaluation (B3-A and B3-B)**, deferring any computational decisions on adversarial retraining (B3-C) until baseline vulnerability is measured and reviewed.

---

### End of Design Document
*Status: Awaiting operator review and formal approval. Zero training, perturbation generation, or checkpoint modifications have been executed.*
