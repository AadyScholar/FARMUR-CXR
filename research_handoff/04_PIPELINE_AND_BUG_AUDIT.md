# FARMUR-CXR: Pipeline & Computational Bug Audit
**Document Identifier:** `research_handoff/04_PIPELINE_AND_BUG_AUDIT.md`  
**Target Audience:** Technical Examiners, Computational Auditors & ChatGPT  
**Prepared By:** Antigravity (Lead Research Engineer & Computational Auditor)  

---

## 1. Executive Summary of Audited Issues

During the comprehensive audit of the historical FARMUR-CXR codebase, five major computational, mathematical, and pipeline bugs were uncovered. This document details their mathematical root causes, code locations, and empirical consequences.

---

## 2. Bug 1: The B0 16-Sample Validation Conflation

### 2.1 Code Inspection & Root Cause
Inspection of the original historical Jupyter notebook (`notebooke443e74d1d (1).ipynb`, Cells 25–29) revealed a critical evaluation flaw:
```python
# Cell 25: Generator configured with batch size 16
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    directory=None,
    x_col="Path",
    y_col=target_cols,
    batch_size=16,
    class_mode="raw",
)

# Cell 26: A single mini-batch is extracted
test_X, test_Y = next(test_generator)

# Cell 27: Model training validation passed ONLY the single batch
history = model.fit(
    train_generator,
    steps_per_epoch=len(train_generator),
    epochs=15,
    validation_data=(test_X, test_Y),  # <-- EXACTLY 16 IMAGES!
    callbacks=[early_stopping, reduce_lr],
)
```

### 2.2 Numerical Discrepancy & Documentation Conflation
- **Executed Cell Output (Cell 29):** The actual executed cell outputs saved inside the notebook show:
  $$\text{Validation Loss} = 0.5886, \quad \text{Validation Macro F1} = 0.3991 \quad (N = 16)$$
- **Historical Report Document & Screenshot:** The narrative document `FARMUR_CXR_B0_Baseline_Experiment_Report.docx` included a cropped screenshot displaying:
  $$\text{Validation Loss} \approx 0.45, \quad \text{Validation Macro F1} \approx 0.56$$
- **The ROC-AUC Conflation:** In earlier drafts of the Master Research Report, the author erroneously copied the number **0.56** into the **Validation ROC-AUC** column. In reality, **ROC-AUC was never evaluated or computed in B0.**

> [!CAUTION]
> **Reporting Directive:**
> Never claim B0 achieved an ROC-AUC of 0.56. Clearly document that B0's validation step evaluated only 16 randomly sampled images, that the notebook output records F1 = 0.3991, and that ROC-AUC was never computed.

---

## 3. Bug 2: B1 Output Probability Saturation

When the B0 checkpoint (`FARMUR_CXR_B0.keras`) was evaluated on the full 202-image official CheXpert validation partition in Phase B1 (`src/evaluate_b1.py`), severe probability saturation was detected:

### 3.1 Empirical Manifestation
- For **Atelectasis**, **Edema**, and **Pleural Effusion**, predicted probabilities collapsed almost entirely to binary extremes ($p \in \{0.0, 1.0\}$).
- At the standard threshold $\tau = 0.50$, **Specificity collapsed to 0.000** for Atelectasis, Edema, and Effusion (every single healthy patient was falsely diagnosed as diseased).
- Macro Sensitivity reached $75.27\%$, but Macro Specificity collapsed to $33.97\%$.
- The resulting Macro ROC-AUC was $0.6019$, driven entirely by Cardiomegaly (0.6966) and Consolidation (0.8127), while the other three saturated pathologies remained at chance ($0.5000$).

---

## 4. Bug 3: Mathematical Defect of the Soft-F1 Loss Objective

Phase B2 conducted a head-to-head comparison between **Soft-F1 Loss** (Arm B2-A) and **BCE-with-Logits** (Arm B2-B) across 5 random seeds. The audit established why Soft-F1 severely degrades discriminative ranking.

### 4.1 The Soft-F1 Loss Formulation
Soft-F1 is a continuous relaxation of the discrete F1-score:
$$\mathcal{L}_{\text{Soft-F1}} = 1 - \frac{2 \sum_{i=1}^N p_i y_i + \epsilon}{\sum_{i=1}^N p_i + \sum_{i=1}^N y_i + \epsilon}$$
where $p_i = \sigma(z_i)$ is the predicted probability and $y_i \in \{0, 1\}$ is the ground truth.

### 4.2 The Zero-Gradient Proof Under Class Imbalance
The derivative with respect to a negative sample's logit $z_j$ ($y_j = 0$) is:
$$\frac{\partial \mathcal{L}_{\text{Soft-F1}}}{\partial z_j} = \frac{2 \sum_i p_i y_i}{(\sum_i p_i + \sum_i y_i)^2} \cdot \sigma(z_j)(1 - \sigma(z_j))$$
When the network begins to predict low probabilities on negative samples ($p_j \to 0$), the term $\sigma(z_j)(1 - \sigma(z_j))$ approaches zero exponentially. 

Crucially, **the numerator depends on true positive overlaps $\sum p_i y_i$**. If positive prevalence is low, the gradient vanishes entirely:
$$\lim_{\sum p_i y_i \to 0} \nabla_z \mathcal{L}_{\text{Soft-F1}} = \mathbf{0}$$
Consequently, Soft-F1 produces collapsed logit distributions where predictions cluster tightly around $p \approx 0.50$. This yields an apparent F1 score of $\sim 0.40$ at $\tau = 0.50$, but destroys relative ranking:
- **Macro ROC-AUC:** Soft-F1 achieves only $0.5619 \pm 0.0461$, whereas BCE-with-logits achieves $0.6983 \pm 0.0006$ (paired difference: **+0.1365**, $p = 0.0027$).
- **Macro AP:** Soft-F1 achieves $0.2804 \pm 0.0205$, whereas BCE achieves $0.3961 \pm 0.0002$ (**+0.1157**, $p = 0.0012$).

---

## 5. Bug 4: The Phase P0 / B3 Double-Sigmoid Squeeze

### 5.1 Architecture & Pipeline Flaw
In Phase B3, adversarial robustness was evaluated using `src/evaluate_b3.py`. The model loaded was `FARMUR_CXR_B0.keras`, whose architecture included:
$$\text{model.add(Dense(5, activation='sigmoid'))}$$
Thus, `model.predict(x)` output probabilities $p = \sigma(z) \in [0, 1]$, not linear logits $z$.

However, the evaluation script evaluated adversarial attacks using:
$$\mathcal{L} = \text{tf.nn.sigmoid\_cross\_entropy\_with\_logits}(\text{labels}=y, \text{logits}=\text{model}(x))$$
And the predicted risk probabilities were computed as:
$$\hat{y} = \sigma(\text{logits}) = \sigma(p) = \sigma(\sigma(z))$$

### 5.2 Mathematical Consequences of $\sigma(\sigma(z))$
Because $\sigma(z)$ outputs values strictly in the range $(0, 1)$, applying a second sigmoid function compresses the dynamic range:
$$\sigma(\sigma(z)) \in (\sigma(0), \sigma(1)) = (0.5000, 0.7311)$$
**Every single predicted probability was mathematically constrained to exceed 0.5000!**

| Metric | Clean True Logits (Single $\sigma$) | Clean Distorted (Double $\sigma(\sigma(z))$) |
|:---|:---:|:---:|
| **Macro Specificity ($\tau=0.50$)** | **0.9304 ± 0.0215** | **0.0030 ± 0.0012** |
| **Macro Sensitivity ($\tau=0.50$)** | 0.1347 ± 0.0150 | 1.0000 ± 0.0000 |
| **Macro F1 ($\tau=0.50$)** | 0.2177 ± 0.0255 | 0.3705 ± 0.0021 |

### 5.3 Adversarial Gradient Distortion
During FGSM and PGD-10 attacks, gradients were computed with respect to the input pixels $x$:
$$\nabla_x \mathcal{L} = \nabla_x \text{BCE}(\sigma(p), y) = (\sigma(\sigma(z)) - y) \cdot \sigma'(\sigma(z)) \cdot \sigma'(z) \cdot \nabla_x z$$
The double activation injected an extraneous multiplicative factor:
$$\sigma'(\sigma(z)) \cdot \sigma'(z) = \sigma(\sigma(z))(1 - \sigma(\sigma(z))) \cdot \sigma(z)(1 - \sigma(z))$$
For confident predictions, this factor severely attenuated the backward gradient, causing artificial gradient masking.

---

## 6. Bug 5: B3 vs B7 PGD-10 Discrepancy Reconciliation

A notable numerical discrepancy exists between the PGD-10 robustness reported in Phase B3 and Phase B7:
- **Phase B3 (Double-Sigmoid Pipeline, $N = 2,002$):**  
  Standard BCE evaluated under PGD-10 ($\epsilon=4/255$) yielded **Macro ROC-AUC = 0.0156**.
- **Phase B7 (True Linear Logits Pipeline, $N = 128$ Stratified Core Cohort):**  
  Standard BCE evaluated under PGD-10 ($\epsilon=4/255$) yielded **Macro ROC-AUC = 0.0510**.

### 6.1 Computational Reconciliation
1. **Gradient Unmasking:** In B7, gradients were backpropagated directly through unconstrained linear logits $z$, eliminating the gradient-masking artifacts of $\sigma(\sigma(z))$.
2. **Consistent Clinical Conclusion:** Both evaluations unequivocally establish **catastrophic adversarial rank inversion** ($\text{AUC} \ll 0.50$). The model actively reverses risk ordering, scoring diseased images lower than healthy controls.
3. **Fast-AT Defense Verification:** In B7, Fast-AT (Arm B4) achieved **Macro ROC-AUC = 0.2283** under PGD-10 ($\epsilon=4/255$), representing a **+0.1773 absolute gain** over Standard BCE. However, because $0.2283 < 0.50$, it remains an inverted classifier.
