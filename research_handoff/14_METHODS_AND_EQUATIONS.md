# FARMUR-CXR: Mathematical Formulations, Algorithms & Methods
**Document Identifier:** `research_handoff/14_METHODS_AND_EQUATIONS.md`  
**Target Audience:** Theoretical Reviewers, Examiners & Lead Author (ChatGPT)  
**Prepared By:** Antigravity (Lead Research Engineer & Computational Auditor)  

---

## 1. Problem Formulation & Multi-Label Notation

In multi-label chest radiograph classification, each image $x \in \mathcal{X} \subset \mathbb{R}^{H \times W \times C}$ is associated with a binary label vector $y = [y_1, y_2, \dots, y_K]^T \in \{0, 1\}^K$, where $K = 5$ corresponds to the five CheXpert competition pathologies. Unlike multi-class classification, multiple pathologies may co-occur simultaneously in a single patient.

A deep neural network parameterized by $\theta$ maps the input image $x$ to an unconstrained logit vector:
$$z = f_\theta(x) \in \mathbb{R}^K$$
The posterior class probabilities are obtained via element-wise sigmoid activation:
$$p_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}}, \quad k \in \{1, \dots, K\}$$

---

## 2. Objective Functions & Loss Formulations

### 2.1 Standard Binary Cross-Entropy with Logits (BCE)
Standard BCE treats each pathology as an independent binary classification task:
$$\mathcal{L}_{\text{BCE}}(y, z) = -\frac{1}{K} \sum_{k=1}^K \left[ y_k \log \sigma(z_k) + (1 - y_k) \log(1 - \sigma(z_k)) \right]$$
For numerical stability against underflow and overflow, the loss is evaluated directly in logit space:
$$\mathcal{L}_{\text{BCE}}(y_k, z_k) = \max(z_k, 0) - z_k \cdot y_k + \log\left(1 + e^{-|z_k|}\right)$$
The gradient with respect to logit $z_k$ is well-conditioned and linear in the residual error:
$$\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial z_k} = \sigma(z_k) - y_k$$

### 2.2 Continuous Soft-F1 Loss Objective
Soft-F1 is a differentiable relaxation of the macro F1-score across a mini-batch of $N$ samples:
$$\mathcal{L}_{\text{Soft-F1}}(y, p) = 1 - \frac{1}{K} \sum_{k=1}^K \frac{2 \sum_{i=1}^N p_{ik} y_{ik} + \epsilon}{\sum_{i=1}^N p_{ik} + \sum_{i=1}^N y_{ik} + \epsilon}$$
where $\epsilon = 10^{-7}$ is a smoothing constant.

**The Vanishing Gradient Proof:**  
The gradient with respect to the logit $z_{jk}$ of a negative sample ($y_{jk} = 0$) is:
$$\frac{\partial \mathcal{L}_{\text{Soft-F1}}}{\partial z_{jk}} = \frac{2 \sum_{i=1}^N p_{ik} y_{ik} + \epsilon}{\left(\sum_{i=1}^N p_{ik} + \sum_{i=1}^N y_{ik} + \epsilon\right)^2} \cdot \sigma(z_{jk})(1 - \sigma(z_{jk}))$$
Under extreme class imbalance, the numerator is governed by the small intersection of true positives. When the model predicts low confidence on negatives ($p_{jk} \to 0$), the derivative $\sigma'(z_{jk})$ decays exponentially to zero, causing optimization to freeze in a sub-optimal regime where probabilities cluster near 0.50.

### 2.3 Class-Balanced Weighted Binary Cross-Entropy
To compensate for class imbalance (where positive prevalence ranges from $6\%$ for Consolidation to $38\%$ for Pleural Effusion), Weighted BCE introduces a class-specific weight $w_k$:
$$w_k = \frac{N - N_k}{N_k}$$
$$\mathcal{L}_{\text{WBCE}}(y, z) = -\frac{1}{K} \sum_{k=1}^K \left[ w_k y_k \log \sigma(z_k) + (1 - y_k) \log(1 - \sigma(z_k)) \right]$$

### 2.4 Focal Loss for Multi-Label Learning
Focal Loss (Lin et al., 2017) down-weights easy examples and focuses training on hard negative examples:
$$\mathcal{L}_{\text{Focal}}(y, p) = -\frac{1}{K} \sum_{k=1}^K \left[ y_k (1 - p_k)^\gamma \log p_k + (1 - y_k) p_k^\gamma \log(1 - p_k) \right]$$
where $\gamma = 2.0$ is the focusing parameter.

### 2.5 Asymmetric Loss (ASL)
Asymmetric Loss (Ridnik et al., 2021) decouples the focusing parameters for positive and negative samples and incorporates probability margin shifting $m \ge 0$:
$$\mathcal{L}_{\text{ASL}}(y, p) = -\frac{1}{K} \sum_{k=1}^K \left[ y_k (1 - p_k)^{\gamma_+} \log p_k + (1 - y_k) (p_{mk})^{\gamma_-} \log(1 - p_{mk}) \right]$$
where $p_{mk} = \max(p_k - m, 0)$, with $\gamma_+ = 1.0$, $\gamma_- = 4.0$, and margin $m = 0.05$.

---

## 3. Post-Hoc Probability Calibration & Decision Thresholds

### 3.1 Temperature Scaling
A single scalar parameter $T_k > 0$ scales the logits of pathology $k$:
$$\hat{p}_k = \sigma\left(\frac{z_k}{T_k}\right)$$
$T_k$ is optimized post-hoc on the held-out development set ($N = 26,870$) by minimizing Negative Log-Likelihood (NLL).

### 3.2 Platt Scaling (Affine Transformation)
An affine transformation parameterized by scale $a_k$ and bias $b_k$:
$$\hat{p}_k = \sigma(a_k z_k + b_k)$$
Parameters $(a_k, b_k)$ are fitted via unregularized logistic regression on the development set.

### 3.3 Out-of-Sample Dev-Optimal Decision Thresholds
Rather than assuming a naive threshold of $\tau = 0.50$, pathology-specific decision thresholds $\tau_k^*$ are determined by grid search over the development set:
$$\tau_k^* = \arg\max_{\tau \in [0.01, 0.99]} \text{F1}\left(y_{\text{dev}, k}, \mathbb{I}\left(\hat{p}_{\text{dev}, k} \ge \tau\right)\right)$$
These thresholds are frozen and evaluated on the independent Core Evaluation Cohort ($N = 2,002$).

---

## 4. Adversarial Attack & Robustness Formulations

### 4.1 Fast Gradient Sign Method (FGSM)
Given an input $x$ and loss $\mathcal{L}(f_\theta(x), y)$, a single-step adversarial perturbation is generated along the gradient direction:
$$x_{\text{adv}} = \text{clip}_{[0, 1]}\left( x + \epsilon \cdot \text{sign}\left(\nabla_x \mathcal{L}(f_\theta(x), y)\right) \right)$$
where $\epsilon \in \{1/255, 2/255, 4/255\}$.

### 4.2 Projected Gradient Descent (PGD-10)
PGD iteratively takes $T = 10$ steps of size $\alpha = \epsilon / 4$ with projection onto the $L_\infty$ $\epsilon$-ball $\mathcal{S}_\epsilon(x)$:
$$x^{(0)} = x + \text{Uniform}(-\epsilon, +\epsilon)$$
$$x^{(t+1)} = \Pi_{\mathcal{S}_\epsilon(x)}\left( x^{(t)} + \alpha \cdot \text{sign}\left(\nabla_x \mathcal{L}(f_\theta(x^{(t)}), y)\right) \right)$$
$$x_{\text{adv}} = \text{clip}_{[0, 1]}\left(x^{(T)}\right)$$

### 4.3 Feature-Space Fast Adversarial Training (Fast-AT / B4)
To perform adversarial training on commodity hardware, perturbations are injected into the 1,024-dimensional feature representation $h = \text{GAP}(\text{DenseNet}(x))$:
$$h_{\text{adv}} = h + \epsilon_h \cdot \text{sign}\left(\nabla_h \mathcal{L}(W h + b, y)\right)$$
The classification head is trained to minimize the combined objective:
$$\min_{W, b} \frac{1}{B} \sum_{i=1}^B \left[ \mathcal{L}_{\text{BCE}}(W h_i + b, y_i) + \lambda \mathcal{L}_{\text{BCE}}(W h_{\text{adv}, i} + b, y_i) \right]$$
with perturbation magnitude $\epsilon_h = 0.05$ and regularization weight $\lambda = 1.0$.

---

## 5. Algorithmic Fairness & Intersectional Reweighting

### 5.1 Demographic Disparity Metrics
1. **Sex Disparity Gap:**
   $$\Delta_{\text{Sex}} = |\text{AUC}_{\text{Male}} - \text{AUC}_{\text{Female}}|$$
2. **Age Disparity Gap:**
   $$\Delta_{\text{Age}} = \max_{a \in \mathcal{A}} \text{AUC}_a - \min_{a \in \mathcal{A}} \text{AUC}_a, \quad \mathcal{A} = \{ \le 40, 41-60, 61-75, >75 \}$$

### 5.2 Intersectional Inverse-Propensity Sample Reweighting (B8)
Let $g(i) \in \{1, \dots, G\}$ denote the intersectional demographic stratum of sample $i$ ($G = 2 \times 4 = 8$ subgroups). The loss for sample $i$ is reweighted inversely proportional to stratum frequency:
$$w_i = \frac{N}{G \cdot N_{g(i)}}$$
$$\mathcal{L}_{\text{Fair}}(y, z) = \frac{1}{\sum_{i=1}^B w_i} \sum_{i=1}^B w_i \mathcal{L}_{\text{BCE}}(y_i, z_i)$$
This objective equalizes the total gradient contribution of each demographic subpopulation, mitigating historical under-representation.

---

## 6. Patient-Clustered Bootstrap Hypothesis Testing

To evaluate statistical significance without violating independence assumptions (since patients contribute multiple radiographs), we implemented a **Patient-Clustered Non-Parametric Bootstrap**:
1. Let $\mathcal{P} = \{P_1, P_2, \dots, P_M\}$ be the set of $M = 660$ unique patients in the Core Evaluation Cohort.
2. In each bootstrap iteration $b \in \{1, \dots, 10000\}$:
   - Sample $M$ patient identifiers with replacement: $\mathcal{P}^{*(b)} \sim \text{Multinomial}(\mathcal{P}, M)$.
   - Extract all radiographs associated with sampled patients: $\mathcal{D}^{*(b)} = \bigcup_{P \in \mathcal{P}^{*(b)}} \text{Images}(P)$.
   - Evaluate model metrics $\theta^{*(b)}$ and paired differences $\Delta^{*(b)} = \theta_{\text{B4}}^{*(b)} - \theta_{\text{B3}}^{*(b)}$.
3. The $95\%$ two-sided confidence interval is derived directly from empirical percentiles:
   $$\text{CI}_{95\%} = \left[ \Delta_{2.5\%}^*, \, \Delta_{97.5\%}^* \right]$$
4. The two-tailed empirical $p$-value is computed as:
   $$p = 2 \cdot \min\left( \frac{1}{B} \sum_{b=1}^B \mathbb{I}(\Delta^{*(b)} \le 0), \, \frac{1}{B} \sum_{b=1}^B \mathbb{I}(\Delta^{*(b)} \ge 0) \right)$$
