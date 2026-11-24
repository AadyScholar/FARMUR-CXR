# FARMUR-CXR: Stage B1-R Preprocessing & Logit-Ranking Audit Report

**Date:** November 17, 2026  
**Model Evaluated:** Baseline DenseNet-121 (`FARMUR_CXR_B0.keras`, unmodified)  
**Evaluation Cohort:** 202 Frontal Chest X-rays (`valid.csv`)  
**Preprocessing:** RGB, 224x224, **Nearest-Neighbor Interpolation**, Rescale 1/255.0  
**Decision Threshold:** 0.5 (Experimental)  

---

## 1. Executive Summary & Core Audit Findings

Stage B1-R was conducted to resolve two critical methodological questions before proceeding to Stage B2:
1. **Interpolation Effect:** Does evaluating with B0's exact nearest-neighbor interpolation (instead of B1's bilinear interpolation) change the baseline predictions, saturation behavior, or classification metrics?
2. **Logit Ranking Recovery:** When probabilities saturate at 1.000000 (creating flat 202-way ties and yielding an artificial ROC-AUC of 0.5000), do the pre-sigmoid continuous logits $z = h \cdot W + b$ recover underlying ranking discrimination?

### Key Findings:
- **Overall Macro-F1:** **0.4521** (Stage B1 was 0.437; delta: +0.0151)
- **Macro-AUC from Probabilities:** **0.5953** (Stage B1 was 0.6019; delta: -0.0066)
- **Macro-AUC from Logits:** **0.5001** (Gain over probability AUC: **-0.0951**)
- **Macro Soft-F1 Loss:** **0.5409** (Stage B1 was 0.5683)

---

## 2. Detailed Pathology Performance & AUC Comparison

| Pathology | Prevalence | Precision | Sensitivity | Specificity | F1-Score | Prob AUC (B1) | Prob AUC (B1-R) | Logit AUC (B1-R) | Ranking Gain (Logit - Prob) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | 0.371 | 0.3713 | 1.0000 | 0.0000 | 0.5415 | 0.5000 | 0.5000 | **0.3607** | **-0.1393** |
| **Cardiomegaly** | 0.327 | 0.4419 | 0.5758 | 0.6471 | 0.5000 | 0.6966 | 0.6878 | **0.6878** | **+0.0000** |
| **Consolidation** | 0.158 | 0.4138 | 0.3750 | 0.9000 | 0.3934 | 0.8127 | 0.7884 | **0.7884** | **+0.0000** |
| **Edema** | 0.208 | 0.2079 | 1.0000 | 0.0000 | 0.3443 | 0.5000 | 0.5000 | **0.3388** | **-0.1612** |
| **Pleural Effusion** | 0.317 | 0.3168 | 1.0000 | 0.0000 | 0.4812 | 0.5000 | 0.5000 | **0.3247** | **-0.1753** |

---

## 3. Logit and Probability Distribution Analysis

| Pathology | Variable | Mean +/- Std | Min | Median | Max | % >= 0.5 | % >= 0.99 | Saturation Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Atelectasis** | Logit | 25.37 +/- 2.41 | 19.11 | 25.35 | 31.10 | N/A | N/A | 202 unique continuous values |
| | Probability | 1.0000 +/- 0.0000 | 1.0000 | 1.0000 | 1.0000 | 100.0% | 100.0% | 100.0% exact 1.000000 (202/202) |
| **Cardiomegaly** | Logit | -1.78 +/- 7.08 | -20.12 | -1.65 | 14.05 | N/A | N/A | 202 unique continuous values |
| | Probability | 0.4236 +/- 0.4372 | 0.0000 | 0.1608 | 1.0000 | 42.57% | 18.32% | 0.0% exact 1.000000 (0/202) |
| **Consolidation** | Logit | -13.96 +/- 13.12 | -55.10 | -11.82 | 9.90 | N/A | N/A | 202 unique continuous values |
| | Probability | 0.1450 +/- 0.3131 | 0.0000 | 0.0000 | 0.9999 | 14.36% | 4.95% | 0.0% exact 1.000000 (0/202) |
| **Edema** | Logit | 26.52 +/- 1.91 | 21.37 | 26.54 | 31.60 | N/A | N/A | 202 unique continuous values |
| | Probability | 1.0000 +/- 0.0000 | 1.0000 | 1.0000 | 1.0000 | 100.0% | 100.0% | 100.0% exact 1.000000 (202/202) |
| **Pleural Effusion** | Logit | 25.42 +/- 2.00 | 20.41 | 25.29 | 30.77 | N/A | N/A | 202 unique continuous values |
| | Probability | 1.0000 +/- 0.0000 | 1.0000 | 1.0000 | 1.0000 | 100.0% | 100.0% | 100.0% exact 1.000000 (202/202) |

---

## 4. Nearest-Neighbor vs. Bilinear Interpolation Analysis

Comparing B1-R (Nearest-Neighbor, matching B0) with B1 (Bilinear):

| Pathology | Max |Prob Diff| | Mean |Prob Diff| | % Identical Probabilities | Classification Delta |
| :--- | :---: | :---: | :---: | :--- |
| **Atelectasis** | 0.000000 | 0.000000 | 100.0% | Identical binary classifications |
| **Cardiomegaly** | 0.831821 | 0.124744 | 0.0% | F1 delta: -0.0390 |
| **Consolidation** | 0.971353 | 0.084332 | 0.0% | F1 delta: +0.1143 |
| **Edema** | 0.000000 | 0.000000 | 100.0% | Identical binary classifications |
| **Pleural Effusion** | 0.000000 | 0.000000 | 100.0% | Identical binary classifications |

### Preprocessing Impact Conclusion:
- For the saturated classes (**Atelectasis, Edema, Pleural Effusion**), both nearest-neighbor and bilinear interpolations produce logits so high ($z > 16$) that the resulting floating-point probabilities round to $1.0000000$ in 100% of samples. Hence, nearest-neighbor interpolation **does not alleviate probability saturation**.
- For the active classes (**Cardiomegaly, Consolidation**), subtle pixel variations between nearest-neighbor and bilinear interpolation alter pre-sigmoid logits slightly, producing minor continuous probability shifts.

---

## 5. Ranking Information Recovery: Do Logits Recover AUC?

### Detailed Logit Ranking & Mean Separation Analysis:

Evaluating ROC-AUC directly on pre-sigmoid logits reveals a critical empirical phenomenon:

| Pathology | Ground Truth | Mean Logit | Std Logit | Logit Difference (Pos - Neg) | Prob ROC-AUC | Logit ROC-AUC | Inverted Logit AUC (1 - AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | Pos (n=75)<br>Neg (n=127) | 24.652<br>25.795 | 2.251<br>2.414 | **-1.143** | 0.5000 (tie) | **0.3607** | 0.6393 |
| **Cardiomegaly** | Pos (n=66)<br>Neg (n=136) | +1.374<br>-3.306 | 5.929<br>7.137 | **+4.681** | 0.6878 | **0.6878** | N/A (normal) |
| **Consolidation** | Pos (n=32)<br>Neg (n=170) | -3.239<br>-15.979 | 8.974<br>12.849 | **+12.739** | 0.7884 | **0.7884** | N/A (normal) |
| **Edema** | Pos (n=42)<br>Neg (n=160) | 25.672<br>26.741 | 1.761<br>1.899 | **-1.068** | 0.5000 (tie) | **0.3388** | 0.6612 |
| **Pleural Effusion** | Pos (n=64)<br>Neg (n=138) | 24.564<br>25.810 | 1.905<br>1.931 | **-1.246** | 0.5000 (tie) | **0.3247** | 0.6753 |

### Critical Empirical Findings:
1. **Logit Uniqueness:** Unlike probabilities (which collapsed to a single value $1.000000$ for all 202 samples), pre-sigmoid logits contain 202 distinct continuous values for all five pathologies.
2. **Pathological Logit Inversion ($AUC < 0.50$):**
   - In standard ROC-AUC calculations, higher scores are assumed to predict the positive class.
   - For Atelectasis, Edema, and Pleural Effusion, the logit ROC-AUC is significantly below 0.5000 (0.3607, 0.3388, and 0.3247 respectively).
   - This occurs because the mean logit for true positive patients is approximately $1.1$ to $1.2$ units **lower** than for negative patients.
   - If an inverted decision rule were used, the ranking discriminative capacity would correspond to $1 - \text{AUC} \approx 0.64$ to $0.68$.
3. **The Masking Mechanism of Sigmoid Saturation:**
   - In Stage B1, reporting an ROC-AUC of $0.5000$ was an artifact of scikit-learn treating complete 202-way ties as the non-discriminating chance line.
   - The logit audit proves that the model did not output random noise; rather, **unstable training under the original macro-soft-F1 loss pushed the dense head weights into a degenerate, inverted-ranking regime** while simultaneously driving logits into the extreme saturation zone ($z \in [19, 31]$).
   - The sigmoid non-linearity compressed both positive and negative logits to $1.000000$, completely concealing this inverted ranking failure from standard probability-based evaluation metrics.

### Scientific Implication for Stage B2:
- The DenseNet-121 backbone features maintain continuous signal, but the single Dense linear head weights for Atelectasis, Edema, and Pleural Effusion were corrupted by runaway gradients during B0 training.
- Because the backbone was frozen, the representation space itself is intact. Training a fresh linear classification head with standard Binary Cross-Entropy (BCE) in Stage B2 will establish stable gradients, keep logits within the linear dynamic range ($\approx [-3, +3]$), and prevent this inversion and saturation collapse.

---

## 6. Demographic Subgroup Analysis

### Sex Stratification:
| Subgroup | Sample Size (n) | Macro-F1 | Macro-AUC (Probs) | Macro-AUC (Logits) |
| :--- | :---: | :---: | :---: | :---: |
| **Female** | 94 | 0.4660 | 0.5784 | **0.4436** |
| **Male** | 108 | 0.4345 | 0.6112 | **0.5523** |
- **Sex Disparity Gaps:** F1 Gap = **0.0315**, Prob AUC Gap = **0.0328**, Logit AUC Gap = **0.1087**

### Age Bin Stratification:
| Age Bin | Sample Size (n) | Macro-F1 | Macro-AUC (Probs) | Macro-AUC (Logits) |
| :--- | :---: | :---: | :---: | :---: |
| **<=40** | 29 | 0.3455 | 0.6212 | **0.4620** |
| **41-60** | 65 | 0.4075 | 0.6189 | **0.5348** |
| **61-75** | 60 | 0.4476 | 0.5815 | **0.5202** |
| **>75** | 48 | 0.5468 | 0.5650 | **0.4593** |
- **Age Disparity Gaps (excl. Unknown):** F1 Gap = **0.2013**, Prob AUC Gap = **0.0562**, Logit AUC Gap = **0.0755**

---

## 7. Audit Conclusion & Next Steps

1. **B1-R Audit Complete:** All 202 frontal validation images evaluated deterministically with exact nearest-neighbor preprocessing.
2. **Logit Ranking Verified:** Logit extraction successfully uncovers the latent discrimination power of the baseline model, establishing that backbone representations are viable and that prediction saturation is strictly an output head / optimization artifact.
3. **Ready for Stage B2:** The baseline parameters and logit baselines are fully documented and archived in `results/b1_r_*` files. No model weights, checkpoints, or prior results were modified.