# FARMUR-CXR — Stage 3A-P0: Root Cause Audit & Architecture Repair Verification

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Audit Date:** November 2026
**Scope:** Forensic audit of the invalidated historical Stage 3A experiment (`research_improvements/stage_3a/`) vs. the repaired Stage 3A-P0 implementation (`research_improvements/stage_3a_corrected/`).

---

## 1. Confirmed Primary Root Cause: Sigmoid-Output / Logits-Loss Mismatch (Double-Sigmoid Bug)

Inspection of the historical base model at `/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras` confirms that its final layer `dense` is **not** a linear-logit layer:

```python
Final layer name: dense
Final layer class: <class 'tf_keras.src.layers.core.dense.Dense'>
Final layer config: {
    'name': 'dense',
    'units': 5,
    'activation': 'sigmoid',
    ...
}
```

The invalidated Stage 3A scripts (`train_stage_3a.py`, `evaluate_clean_stage_3a.py`, `evaluate_adversarial_stage_3a.py`, and `preflight_stage_3a.py`) loaded `FARMUR_CXR_B0.keras` via `keras.models.load_model(..., compile=False)` and passed `model(x)` directly into:

1. **Loss:** `tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=model(x))`
2. **Inference:** `tf.nn.sigmoid(model(x))`

Because `model(x)` already emitted sigmoid probabilities $p = \sigma(z) \in (0, 1)$, Stage 3A computed **$\sigma(\sigma(z))$** at evaluation and treated probabilities $p \in (0, 1)$ as unbounded logits during optimization and gradient-based attacks.

### 1.1 Exact Domain Compression to $[0.5000, 0.7311]$

For any real pre-sigmoid logit $z \in (-\infty, +\infty)$, the first sigmoid maps $z \mapsto p = \sigma(z) \in (0, 1)$. Passing $p$ through a second sigmoid maps probabilities into:
$$\hat{p}_{\text{buggy}} = \sigma(\sigma(z)) \in (\sigma(0), \sigma(1)) = (0.500000, 0.7310586)$$

Sample-level comparison between Stage 2B (`research_improvements/stage_2b/manifests/clean_predictions.csv`) and invalidated Stage 3A (`research_improvements/stage_3a/manifests/clean_test_predictions_stage3a.csv`) on Internal Core Test ($N=2,002$) provides exact numerical proof:

| Model / Stage | Probability Range | Logit / Pre-Sigmoid Range | Sample 0 Atelectasis | Mathematical Relation |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 2B Model A (True Logits)** | $[0.000528, 0.942082]$ | $[-7.5463, +2.7891]$ | `0.19253126` | $p = \sigma(-1.4336458)$ |
| **Stage 3A Model A (Buggy)** | $[0.500132, 0.719520]$ | Sigmoid-compressed | `0.54798466` | $\sigma(0.19253126) = 0.54798468$ |
| **Stage 2B Model B (True Logits)** | $[0.000910, 0.875769]$ | $[-7.0016, +1.9530]$ | `0.16647187` | $p = \sigma(-1.6108409)$ |
| **Stage 3A Model B (Buggy)** | $[0.500227, 0.705945]$ | Sigmoid-compressed | `0.54152210` | $\sigma(0.16647187) = 0.54152212$ |
| **Stage 3A Model C (Buggy)** | $[0.500000, 0.704676]$ | Pre-sigmoid $z \in [-20.78, +0.70]$* | `0.50000316` | $z \ll 0 \implies \sigma(z) \approx 0 \implies \sigma(\sigma(z)) \approx 0.5$ |
| **Stage 3A Model D (Buggy)** | $[0.500000, 0.500000]$ | Pre-sigmoid $z \in [-39.93, -22.81]$* | `0.50000000` | $z \approx -30.1 \implies \sigma(z) \sim 10^{-13} \implies \sigma(\sigma(z)) = 0.5$ |

*\*Pre-sigmoid statistics verified on the first 16 Internal Core Test images using saved Stage 3A final checkpoints.*

### 1.2 Why Stage 3A Model D Saturated Instead of Experiencing Zero-Logit Collapse

Direct checkpoint inspection falsifies the earlier Stage 3A narrative that Model D converged to zero logits ($z \approx 0$) via representation flattening:

- **GAP Feature Variance Was NOT Zero:** Measuring the penultimate `global_average_pooling2d` layer of the saved Stage 3A Model D checkpoint on 16 test radiographs gives `mean = 0.6240`, `std = 1.5143`, `max = 16.7266` (for comparison, Stage 3A Model C had `mean = 0.4765`, `std = 0.8949`, `max = 9.2720`). Thus, convolutional features were **not** collapsed to a constant vector.
- **Boundary Saturation Under Misconfigured Loss:** Passing sigmoid probability $p = \sigma(z) \in (0, 1)$ into `sigmoid_cross_entropy_with_logits` yields:
  $$\ell(p, y) = \ln(1 + e^p) - y p$$
  Its derivative with respect to $p$ is $\frac{\partial \ell}{\partial p} = \sigma(p) - y$. Because $\sigma(p) \in [0.5, 0.731]$ for all $p \in [0, 1]$ while empirical positive pathology prevalence is $\bar{y} \approx 0.228 < 0.5$, the expected gradient $\mathbb{E}[\sigma(p) - y] \approx \sigma(p) - 0.228 > 0$ is strictly positive over the entire $[0, 1]$ domain! Gradient descent therefore drove $p \to 0^+$ by pushing pre-sigmoid logits deeply negative ($z \in [-39.93, -22.81]$, mean $-30.11$).
- **Exact Mechanism of $\ln(2)$ Loss and $0.500000$ Predictions:** At $z \approx -30.11$, $p = \sigma(z) \in [4.6 \times 10^{-18}, 1.2 \times 10^{-10}] \approx 0$. Evaluating `sigmoid_cross_entropy_with_logits(y, 0)` yields $\ln(1 + e^0) - 0 = \ln(2) = 0.693147$, and `tf.nn.sigmoid(0)` yields $0.500000$, while the gradient $\frac{\partial p}{\partial z} = p(1 - p) \approx 10^{-13}$ vanishes—causing underflow/saturation, **not** minimax feature collapse.
- Furthermore, in `evaluate_clean_stage_3a.py`, because all buggy Model A/B/C/D probabilities were shifted above `0.5000`, even the universal `0.50` threshold predicted positive for virtually every sample (yielding `sensitivity = 1.0`, `specificity = 0.0`, `macro_f1_univ05 = 0.356443` on Core Test for all 4 models—corrupting every thresholded metric, Brier score, ECE, and attack gradient).

---

## 2. Secondary Implementation Defects Identified in Stage 3A

1. **Deviation from Stage 2B Fast-AT Protocol:**
   - Stage 2B (`research_improvements/stage_2b/scripts/train_corrected_b4.py`) uses uniform random initialization $\delta_0 \sim \mathcal{U}(-\epsilon, +\epsilon)$ ($\epsilon = 4/255$), step size $\alpha = 5/255$, $L_\infty$ projection onto $[x - \epsilon, x + \epsilon]$, and pixel clipping to $[0, 1]$.
   - Invalidated Stage 3A (`train_stage_3a.py`) omitted random initialization and used plain FGSM ($\alpha = 4/255$).
2. **Superficial Preflight Verification:**
   - `preflight_stage_3a.py` printed `(Linear logits verified)` based solely on tensor shape `(16, 5)` without checking the `dense` layer's `activation` attribute (`'sigmoid'`) or verifying that logits spanned negative unbounded values (`min(logits) < -1.0`).

---

## 3. Verification of Stage 3A-P0 Repair

All defects have been fixed in `research_improvements/stage_3a_corrected/scripts/model_utils.py`:

1. **Verified Stage 2B Linear Head Replacement:** Replaces B0's `dense` layer by attaching a fresh `keras.layers.Dense(5, activation=None, name="linear_head")` directly to `global_average_pooling2d`, loading B2-B head weights into `linear_head`, unfreezing only `conv5_block15_1_conv`, `conv5_block15_2_conv`, `conv5_block16_1_conv`, `conv5_block16_2_conv`, and `linear_head` for Models C/D (`328,709` trainable parameters; `121` BatchNormalization layers strictly frozen).
2. **Mandatory Baseline Equivalence Gate (`BASELINE_EQUIVALENCE_TESTS.csv`):** Rebuilt Model A and Model B with the repaired architecture and verified **30/30** checks against Stage 2B and Stage 2E:
   - Core Test ($N=2,002$) max abs logit diff: Model A `2.36e-7`, Model B `2.33e-7`; max abs prob diff: Model A `2.98e-8`, Model B `2.97e-8`.
   - Core Test FGSM (`First64`) max abs prob diff: Model A `2.98e-8`, Model B `2.82e-8`.
   - Expert Validation ($N=202$) max abs prob diff: Model A `5.12e-6`, Model B `5.26e-6` (matching 5-decimal manifest rounding).
   - All clean metrics (Macro ROC-AUC, PR-AUC, F1@0.50, Specificity@0.50, F1@devopt, ECE, Brier) match Stage 2B/2C/2E within $\le 5 \times 10^{-5}$.
3. **Repaired Structural Preflight & Regression Suite (`ARCHITECTURE_AND_LOSS_TESTS.csv`):** Verified **10/10** checks, including a negative regression test confirming `assert_true_linear_logit_model` rejects raw `FARMUR_CXR_B0.keras` (where passing sigmoid outputs into BCE-with-logits produced `buggy_bce = 0.7219` vs. `true_bce = 0.3600`), exact NumPy reference BCE agreement (`diff = 9.17e-9`), trainable conv/head updates, BatchNorm/frozen layer invariance (`0.0`), checkpoint save/reload identity (`0.0`), Fast-AT $\alpha=5/255$ random-init budget compliance, and 20-batch throughput projections (< 30 minutes).
