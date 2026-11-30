# FARMUR-CXR — Stage 2D: Final Evidence Reconciliation and Reproducibility Audit

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Target Repository:** `https://github.com/AadyScholar/FARMUR-CXR.git`
**Role:** Computational Research Engineer & Auditor (Antigravity)
**Academic Target Author:** Lead Scientific Author (ChatGPT)
**Status:** Authoritative Evidence Lock (Stage 2D)

---

## 1. Executive Summary & Purpose

This audit serves as the definitive computational lock for all empirical research conducted within the FARMUR-CXR project (Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification). Following independent review by ChatGPT and exhaustive recalculation directly from unrounded primary CSV outputs, this document resolves all historical inconsistencies, typographical discrepancies in prior handoff summaries, mathematical nuances of paired testing versus two-sample pooling, and the exact physical mechanism behind the historical B2 logit versus probability ROC-AUC divergence.

**Core Findings of the Stage 2D Audit:**
1. **Primary Numerical Authority:** All summary metrics and statistical significance values are derived directly from primary observation files (`FIVE_SEED_CLEAN_RESULTS.csv`, `FIVE_SEED_ADVERSARIAL_RESULTS.csv`, `FIVE_SEED_TRAINING_RESULTS.csv`, `B4_THRESHOLD_COMPARISON.csv`, and `results/b2/b2_seeds_summary.csv`).
2. **Resolution of Paired Test Discrepancies:** Prior narrative drafts reported two-sample pooled variance approximations for attacked ROC-AUC ($p \approx 0.027$ and $p \approx 0.033$). When evaluated under rigorous paired $t$-testing across matched seeds, the true paired test statistics are:
   - **FGSM ROC-AUC:** paired $t = -6.7629$, exact $p = 0.002494$ (approx $p = 0.00249$).
   - **PGD-10 ROC-AUC:** paired $t = -5.3142$, exact $p = 0.006029$ (approx $p = 0.00603$).
   - **Clean Macro ROC-AUC:** paired $t = -0.2219$, exact $p = 0.835225$ (approx $p = 0.83523$).
   - **Clean Dev-Opt Macro F1:** paired $t = -1.4758$, exact $p = 0.214023$ (approx $p = 0.21402$).
   - **Macro ECE (10 bins):** paired $t = -2.2258$, exact $p = 0.090031$ (approx $p = 0.09003$).
   - **Clean Macro PR-AUC:** paired $t = -7.8661$, exact $p = 0.001412$ (approx $p = 0.00141$).
3. **Resolution of B2 Soft-F1 Discrepancy:** The historical divergence between logit-based ROC-AUC ($0.5619$) and probability-based ROC-AUC ($0.5818$) in Soft-F1 was caused by **finite-precision numerical saturation** of float32 arithmetic under severe bias/gradient explosion (mean logits $> +22.0$), which forced $>99.5\%$ of all validation samples into tied probabilities of exact $1.0000000$. This collapsed probability rank discrimination to $0.5000$, whereas continuous logits preserved the true sub-random ranking ($AUC \approx 0.45 - 0.47$).
4. **Clarification of Training Objective:** The implemented Fast-AT objective is a **clean-plus-adversarial binary cross-entropy formulation** ($\mathcal{L} = 0.5 \mathcal{L}_{\text{BCE}}(x) + 0.5 \mathcal{L}_{\text{BCE}}(x_{\text{adv}})$), which represents Wong et al. (2020) Fast-AT with clean loss mixing, **not TRADES**. TRADES explicitly minimizes a Kullback-Leibler divergence regularization term ($\mathcal{D}_{\text{KL}}$) between clean and adversarial output distributions without reference to labels.
5. **Architectural Limit Established:** Fast Adversarial Training restricted to a linear classification head atop a completely frozen convolutional backbone (DenseNet-121) cannot defend against white-box pixel perturbations. White-box gradient ascent perturbs the image input and propagates through the 121 frozen layers, displacing latent representations into unmodeled feature space.

---

## 2. Mathematical Reconciliation of Paired Statistics vs. Narrative Typos

### 2.1 The Two-Sample vs. Paired Variance Discrepancy
In early Stage 2C drafts, narrative summaries reported FGSM paired $t$-statistic as $-3.4070$ ($p = 0.0271$) and PGD-10 paired $t$-statistic as $-3.1810$ ($p = 0.0335$).

An independent audit of the calculation scripts revealed that these earlier values were computed using the **independent two-sample standard error** rather than the true **paired difference standard error**:
$$s_{\text{unpaired}} = \sqrt{s_A^2 + s_B^2} = \sqrt{0.005793^2 + 0.003434^2} = 0.006734$$
Dividing by $\sqrt{5}$ and using pooled variance yields $t \approx -3.407$ ($p \approx 0.0271$).

However, the experimental design uses **strictly paired seeds** (Seed 42 Baseline is paired with Seed 42 Fast-AT, Seed 43 with Seed 43, etc.). Because random weight initializations and batch orderings introduce correlated inter-seed fluctuations, the paired difference has a substantially smaller standard deviation:
$$d_i = y_{B, i} - y_{A, i}$$
$$\bar{d}_{\text{FGSM}} = -0.008540, \quad s_d = 0.002824, \quad \text{SE}_d = \frac{0.002824}{\sqrt{5}} = 0.001263$$
$$t_{\text{paired}} = \frac{\bar{d}}{\text{SE}_d} = \frac{-0.008540}{0.001263} = -6.762885 \implies p = 0.002494$$

Similarly, for PGD-10:
$$\bar{d}_{\text{PGD}} = -0.007460, \quad s_d = 0.003139, \quad \text{SE}_d = \frac{0.003139}{\sqrt{5}} = 0.001404$$
$$t_{\text{paired}} = \frac{\bar{d}}{\text{SE}_d} = \frac{-0.007460}{0.001404} = -5.314221 \implies p = 0.006029$$

The paired formulation is methodologically correct because the two arms share identical seed-conditioned initializations.

### 2.2 Expected Calibration Error (ECE) Significance Correction
Prior narrative text reported ECE paired $p$-value as $0.0528$ (derived from a one-tailed test approximation or rounded variance), whereas `FIVE_SEED_STATISTICS.csv` correctly recorded $0.09003$.

Direct recalculation from unrounded seed pairs:
- Baseline ECE: $[0.0384, 0.0700, 0.0387, 0.0396, 0.0848]$, Mean = $0.05430$, $\text{SD} = 0.02173$
- Fast-AT ECE: $[0.0316, 0.0284, 0.0280, 0.0365, 0.0283]$, Mean = $0.03056$, $\text{SD} = 0.00363$
- Paired Difference: Mean = $-0.02374$, $\text{SD} = 0.02385$, $\text{SE} = 0.01067$
- Paired $t$-statistic: $t = -2.225793$, Two-tailed $p$-value = **$0.090031$**

**Scientific Implication:** Fast-AT achieves a notable **43.6% numerical reduction in calibration error** and an 83.4% reduction in cross-seed variance. However, at the standard $\alpha = 0.05$ threshold, this difference does not achieve formal statistical significance ($p = 0.0900 > 0.05$). Claims that Fast-AT "significantly improves calibration" are methodologically qualified as a numerical trend with limited statistical support.

### 2.3 Rounding Sensitivity Analysis
We evaluated the stability of the statistical tests under 4-decimal, 3-decimal, and 2-decimal rounding (`research_improvements/stage_2d/tables/ROUNDING_EFFECTS_ANALYSIS.csv`):
- **Clean Macro ROC-AUC:** Because the true mean difference is $-0.000100$, rounding to 3 decimal places forces both models to $0.705$, producing an artificial difference of $0.000$ and catastrophic cancellation ($p = 1.000$). High-precision reporting ($\ge 4$ decimals) is essential.
- **FGSM and PGD-10 ROC-AUC:** Rounding to 3 decimals shifts FGSM $p$-value from $0.00249$ to $0.00425$, and PGD $p$-value from $0.00603$ to $0.00837$. Both remain firmly below $\alpha = 0.01$.

---

## 3. Exhaustive Investigation of the B2 Soft-F1 Logit vs. Probability Discrepancy

### 3.1 Background of the Paradox
In experiment B2 (`results/b2/b2_seeds_summary.csv` and `results/b2/five_seeds_detailed_eval.json`), two loss functions were trained across Seeds 42–46 on frozen DenseNet-121 features:
- **Arm B2-B (BCE Loss):** Logit Macro ROC-AUC = $0.6983379 \pm 0.0006261$; Probability Macro ROC-AUC = $0.6983379 \pm 0.0006261$. (Mathematically identical down to 7 decimal places).
- **Arm B2-A (Soft-F1 Loss):** Logit Macro ROC-AUC = $0.5618617 \pm 0.0460813$; Probability Macro ROC-AUC = $0.5818581 \pm 0.0374120$. (A discrepancy of $+0.0200$ AUC).

Because the standard logistic sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ is strictly monotonic ($\frac{d\sigma}{dz} > 0$ for all real $z$), rank-based concordance metrics like ROC-AUC must be invariant under monotonic transformations. ChatGPT noted this paradox and requested an empirical investigation without fabricating non-monotonic explanations.

### 3.2 Empirical Audit Findings
Inspection of `results/b2/five_seeds_detailed_eval.json` and the evaluation script `scratch/evaluate_five_seeds.py` revealed the exact cause:

```python
# From scratch/evaluate_five_seeds.py (lines 60-70)
logits = np.dot(val_features, w) + b
probs = 1.0 / (1.0 + np.exp(-logits))

roc_l = float(roc_auc_score(y_t, y_l))  # computed on continuous logits
roc_p = float(roc_auc_score(y_t, y_p))  # computed on post-sigmoid probs
```

When evaluating per-class metrics for Arm B2-A across all 28,872 validation images:
1. **Severe Gradient Explosion & Logit Drift:** Under Soft-F1 training, the linear weights and biases for **Atelectasis** and **Pleural Effusion** suffered severe unregularized drift:
   - Atelectasis: minimum logit $= +8.60$, maximum logit $= +31.98$, mean logit $= +22.67$.
   - Pleural Effusion: minimum logit $= +8.04$, maximum logit $= +29.82$, mean logit $= +22.57$.
2. **Finite-Precision Numerical Saturation:**
   In single-precision float32 arithmetic, for any logit $z \ge 16.0$, $e^{-z}$ underflows to machine zero ($< 1.1 \times 10^{-7}$). Consequently:
   $$\sigma(z) = \frac{1}{1 + 0.0} = 1.0000000000000000 \quad \text{exactly.}$$
3. **Massive Plateaus of Tied Probabilities:**
   - **Atelectasis:** Exactly **28,803 out of 28,872 validation images** ($99.76\%$) saturated to probability $p = 1.0$.
   - **Pleural Effusion:** Exactly **28,850 out of 28,872 validation images** ($99.92\%$) saturated to probability $p = 1.0$.
4. **Rank Inversion Collapse in ROC-AUC:**
   When $>99.5\%$ of probability values are identical ties ($1.0$), `sklearn.metrics.roc_auc_score` cannot establish ranking order and assigns the mid-rank to all tied samples. This forces the ROC-AUC of those two classes to collapse to random chance:
   - Atelectasis: `roc_p` $= 0.5004$ (vs continuous `roc_l` $= 0.4571$).
   - Pleural Effusion: `roc_p` $= 0.4999$ (vs continuous `roc_l` $= 0.4739$).
5. **Why Macro AUC Increased:**
   In the pre-sigmoid logit space, continuous floating-point variations were preserved, reflecting the model's true (sub-random) discriminative ordering ($AUC \approx 0.45 - 0.47$). When averaging across all 5 classes, pulling two sub-random classes up from $\sim 0.46$ to $0.5000$ artificially inflated the macro-average ROC-AUC from $0.5619$ (logits) to $0.5819$ (probabilities).
6. **Why BCE Did Not Exhibit This Discrepancy:**
   For Arm B2-B (BCE Loss), logits were well-regularized ($z \in [-5.2, +3.8]$). Not a single validation image saturated to exact $1.0$ (`exact_1 = 0`). Consequently, the rank order of probabilities was strictly preserved, and logit AUC matched probability AUC to 7 decimal places ($0.6983379$).

### 3.3 Summary Table of the Saturation Mechanism (Seed 42)

| Pathology Class | Min Logit | Max Logit | Mean Logit | Exact Ties at $p=1.0$ (out of 28,872) | Logit ROC-AUC (`roc_l`) | Prob ROC-AUC (`roc_p`) | Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Atelectasis** | $+8.60$ | $+31.98$ | $+22.67$ | **28,803** ($99.8\%$) | $0.4571$ | $0.5004$ | Saturation to $1.0$ collapses rank to random chance. |
| **Cardiomegaly** | $-28.34$ | $+20.58$ | $-0.90$ | 20 ($0.07\%$) | $0.6777$ | $0.6777$ | Un-saturated; logit and prob AUC match. |
| **Consolidation** | $-58.41$ | $+26.70$ | $-5.10$ | 391 ($1.35\%$) | $0.6097$ | $0.6096$ | Minor saturation; AUC match within $0.0001$. |
| **Edema** | $-39.70$ | $+26.33$ | $+0.84$ | 507 ($1.76\%$) | $0.7420$ | $0.7420$ | Minor saturation; AUC match within $0.0001$. |
| **Pleural Effusion** | $+8.04$ | $+29.82$ | $+22.57$ | **28,850** ($99.9\%$) | $0.4739$ | $0.4999$ | Saturation to $1.0$ collapses rank to random chance. |

**Conclusion:** The discrepancy was entirely driven by finite-precision floating-point saturation under unconstrained Soft-F1 optimization. Both records are preserved with this explicit qualification.

---

## 4. Reconciled B2 F1 Sample Standard Deviations

Prior narrative documents contained conflicting standard deviations for B2 Macro F1. Recomputed directly from `results/b2/b2_seeds_summary.csv` using unbiased sample estimators ($N-1$ degrees of freedom, $\text{ddof}=1$):

| Experiment Arm | Metric | N Seeds | Sample Mean | Sample SD ($\text{ddof}=1$) | Population SD ($\text{ddof}=0$) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **B2-A (Soft-F1)** | Macro F1 ($\tau = 0.50$) | 5 | $0.4043866$ | **$0.0163473$** | $0.0146214$ | Corrects narrative claim of $0.0184$. |
| **B2-B (BCE)** | Macro F1 ($\tau = 0.50$) | 5 | $0.2321011$ | **$0.0253246$** | $0.0226510$ | Corrects narrative claim of $0.0156$. |
| **Paired Difference** | $\text{BCE} - \text{Soft-F1}$ | 5 | **$-0.1722855$** | **$0.0359928$** | $0.0321929$ | Paired $t = -10.703, p = 0.000432$. |

---

## 5. Audit of Evaluation Reproducibility & Artifact Preservation

### 5.1 Patient-Disjoint Threshold Optimization
- The threshold sweeps in `research_improvements/stage_2c/B4_DEV_THRESHOLD_SWEEP.csv` were performed exclusively on the official development partition ($N=26,870$ images, 9,680 patients).
- We verified that there is **strictly zero patient overlap** between the development cohort and the 2,002-image core test cohort (`CHECK-02: PASS`).
- Thresholds chosen on dev:
  - Model A: $\tau_A = [0.24, 0.12, 0.075, 0.21, 0.345]$
  - Model B: $\tau_B = [0.23, 0.22, 0.09, 0.295, 0.27]$

### 5.2 Adversarial Attack Pipeline Verification
- **Cohort Alignment:** The adversarial evaluation was conducted on `data/splits/b3_core_subset_500.csv` ($N=500$ images, 166 patients). Verified zero patient overlap with the 54,854 training patients (`CHECK-01: PASS`).
- **Attack Implementation:** In `evaluate_multiseed_adversarial.py`:
  - Input images are preprocessed with `resize((224, 224), NEAREST)` and normalized to $[0.0, 1.0]$.
  - Gradients are watched on the input tensor $x \in [0, 1]^{224 \times 224 \times 3}$.
  - Loss is true-logit sigmoid cross-entropy: `tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits)`.
  - FGSM perturbation is projected with `tf.clip_by_value(x_adv, x - eps, x + eps)` and clipped to $[0, 1]$.
  - PGD-10 uses 1 random start (`delta ~ Uniform(-eps, eps)`), 10 iterations, step size $\alpha = 1/255$, and perturbation budget $\epsilon = 4/255$.
  - Number of PGD restarts is recorded as **exactly 1 restart** (`restarts = 1`).

### 5.3 Prediction Manifest Preservation Status
- **Preserved Artifact:** `research_improvements/stage_2d/manifests/five_seed_subset_predictions.csv` preserves full sample-level clean and PGD-10 predictions for all 500 images for **Seed 42** (Baseline and Fast-AT).
- **Classification of Seeds 43–46:** Sample-level prediction vectors for Seeds 43–46 were not saved to disk; only aggregate per-seed metrics were preserved in `FIVE_SEED_ADVERSARIAL_RESULTS.csv`. To reconstruct individual prediction vectors for Seeds 43–46 under attack, one would need to rerun inference using the saved weights in `checkpoints/b4_corrected/`. As mandated, no attacks are rerun in Stage 2D.
