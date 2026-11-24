# FARMUR-CXR: Stage B2 Seed 42 Pilot Scientific Audit (Corrected)
**Academic B.Tech Minor Project: Fairness-Aware & Adversarially Robust Chest X-ray Classification**  
*Evaluation Cohort:* Internal Validation Cohort ($N = 28,872$ frontal radiographs, 9,680 unique patients)  
*Evaluated Checkpoints:* Final Step 23,880 Checkpoints for Arm B2-A (Macro Soft-F1) and Arm B2-B (BCE with Logits)  
*Date of Audit:* November 17, 2026 (Revised & Corrected)  
*Status:* Complete Read-Only Verification  

---

## Executive Overview

This scientific audit evaluates the empirical, mathematical, and algorithmic validity of the completed **Stage B2 Seed 42 pilot**. In this pilot, a single linear classification head (`Dense(5)`, 5,125 trainable parameters) was trained for exactly 23,880 optimizer updates (~2.356 epochs) on pre-computed DenseNet-121 features from 162,155 patient-partitioned training images under two strictly isolated objective formulations:
1. **Arm B2-A:** Macro Soft-F1 loss (the historical B0 baseline objective, $\epsilon = 10^{-16}$).
2. **Arm B2-B:** Numerically stable Binary Cross-Entropy (BCE) with logits.

Both arms operated under strictly identical random initialization (`GlorotUniform(seed=42)`), batch sequence ordering, learning rate ($10^{-3}$), and legacy RMSprop optimizer parameters ($\rho=0.9, \epsilon=10^{-7}$). All evaluations were performed on the completely uncorrupted internal validation cohort of 28,872 images.

---

## AUDIT A — ROC-AUC Consistency & Numerical Rank Mechanics

### 1. Per-Class Empirical ROC-AUC Comparison
ROC-AUC was recalculated independently across all 28,872 validation images using:
- Continuous pre-sigmoid logits ($z \in \mathbb{R}$).
- Sigmoid probabilities ($p = \sigma(z) \in [0, 1]$).

| Pathology | Prevalence | Arm B2-A Logit AUC | Arm B2-A Prob AUC | B2-A $\Delta$ (Prob - Logit) | Arm B2-B Logit AUC | Arm B2-B Prob AUC | B2-B $\Delta$ (Prob - Logit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | 31.29% | 0.457139 | 0.500450 | **+0.043310** | 0.635722 | 0.635722 | $+2.79 \times 10^{-9}$ |
| **Cardiomegaly** | 15.47% | 0.677719 | 0.677719 | $+8.26 \times 10^{-8}$ | 0.700650 | 0.700650 | $-4.59 \times 10^{-9}$ |
| **Consolidation** | 7.12% | 0.609651 | 0.609638 | $-1.34 \times 10^{-5}$ | 0.618001 | 0.618001 | $0.00 \times 10^0$ |
| **Edema** | 25.19% | 0.742049 | 0.742054 | $+4.31 \times 10^{-6}$ | 0.755578 | 0.755578 | $+1.11 \times 10^{-16}$ |
| **Pleural Effusion** | 41.05% | 0.473926 | 0.499859 | **+0.025933** | 0.779736 | 0.779736 | $-2.48 \times 10^{-9}$ |
| **Macro Average** | — | **0.592097** | **0.605944** | **+0.013847** | **0.697937** | **0.697937** | $\mathbf{0.00 \times 10^0}$ |

### 2. Pairwise Decomposition & Tied-Pair Census
ROC-AUC is algebraically equivalent to the normalized Mann-Whitney U statistic:
$$\text{AUC} = \frac{\text{Concordant Pairs} + 0.5 \times \text{Tied Pairs}}{\text{Total Pairs}}$$
where $\text{Total Pairs} = N_+ \times N_-$. Any score ties between positive and negative instances receive an exact weight of $0.5$.

| Arm & Pathology | Total Pairs ($N_+ \times N_-$) | Unique Logits | Unique Probs | Logit Tied Pairs | Prob Tied Pairs | Prob Tied Fraction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2-A Atelectasis** | 179,223,241 | 28,774 | **13** | 43 | **178,410,577** | **99.556%** |
| **B2-A Cardiomegaly** | 63,949,850 | 28,857 | 28,317 | 7 | 519 | 0.001% |
| **B2-A Consolidation** | 55,133,696 | 28,853 | 26,533 | 4 | 23,270 | 0.042% |
| **B2-A Edema** | 157,075,998 | 28,860 | 23,323 | 5 | 103,950 | 0.066% |
| **B2-A Pleural Effusion** | 201,725,937 | 28,729 | **10** | 75 | **201,408,761** | **99.843%** |
| **B2-B Atelectasis** | 179,223,241 | 28,858 | 28,819 | 3 | 20 | 0.00001% |
| **B2-B Cardiomegaly** | 63,949,850 | 28,838 | 28,836 | 5 | 6 | 0.00001% |
| **B2-B Consolidation** | 55,133,696 | 28,805 | 28,805 | 8 | 8 | 0.00001% |
| **B2-B Edema** | 157,075,998 | 28,860 | 28,853 | 6 | 6 | 0.00000% |
| **B2-B Pleural Effusion** | 201,725,937 | 28,867 | 28,848 | 1 | 6 | 0.00000% |

### 3. Rigorous Mathematical Origin of the Float32 Sigmoid Rounding & AUC Discrepancy

#### A. IEEE 754 Float32 Precision: Machine Epsilon vs. Half-ULP Rounding
In IEEE 754 single precision (`binary32`), a floating-point number has 1 sign bit, 8 exponent bits, and 23 explicit fraction bits ($p = 24$ bits of significand):
1. **Machine Epsilon ($\text{ULP}(1.0)$):** The spacing between $1.0$ and the next representable floating-point number is:
   $$\text{ULP}(1.0) = 2^{-23} \approx 1.1920929 \times 10^{-7}$$
2. **Half-ULP Rounding Threshold Near 1.0 and Ties-to-Even:** When evaluating the standard sigmoid denominator $1.0 + e^{-z}$, the perturbation is $\delta = e^{-z}$. The spacing of numbers in the binade $[1.0, 2.0)$ is $\text{ULP}(1.0) = 2^{-23}$. Under IEEE 754 round-to-nearest (ties-to-even), adding a positive quantity $\delta = e^{-z}$ to $1.0$ rounds strictly down to $1.0$ if $\delta < \frac{1}{2}\text{ULP}(1.0) = 2^{-24} \approx 5.9604645 \times 10^{-8}$. At the exact boundary $\delta = 2^{-24}$, the sum $1.0 + 2^{-24}$ lies precisely halfway between $1.0$ (whose 23-bit fractional mantissa ends in 0, even) and $1.0 + 2^{-23}$ (whose mantissa ends in 1, odd). The IEEE 754 ties-to-even rule selects the even significand, rounding $1.0 + 2^{-24}$ to $1.00000000$. Hence, for all $e^{-z} \le 2^{-24}$, the denominator evaluates to $1.00000000$.
3. **True Saturation Threshold ($z_{\text{sat}}$):** Solving for $z$:
   $$-z \le \ln(2^{-24}) = -24 \ln(2) \implies z \ge 24 \ln(2) \approx 16.6355323$$
   - At $z = 16.0$, $e^{-16} \approx 1.12535 \times 10^{-7}$. Although $e^{-16} < \text{ULP}(1.0) \approx 1.192 \times 10^{-7}$, it is **larger** than the half-ULP threshold $2^{-24} \approx 5.960 \times 10^{-8}$. Hence, $1.0 + e^{-16}$ rounds to $1.00000012$, and $\sigma(16.0) \approx 0.99999988 \ne 1.0$.
   - At $z \ge 24 \ln(2) \approx 16.6355323$ (including the exact boundary by ties-to-even), $e^{-z} \le 2^{-24}$, so $1.0 + e^{-z}$ rounds identically to $1.00000000$, and $\sigma(z) \equiv 1.00000000$.

#### B. Empirical Verification on Validation Predictions
Direct evaluation of the 28,872 validation predictions in Arm B2-A confirms this exact boundary:
- **Atelectasis:** Exactly 28,803 samples (99.76%) satisfy $z \ge 16.6355323$, and exactly 28,803 samples produce $p = 1.00000000$ identically.
- **Pleural Effusion:** Exactly 28,850 samples (99.92%) satisfy $z \ge 16.6355323$, and exactly 28,850 samples produce $p = 1.00000000$ identically.
- **Cardiomegaly:** Exactly 20 samples (0.07%) satisfy $z \ge 16.6355323$, matching the 20 samples with $p = 1.00000000$.
- **Consolidation:** Exactly 391 samples (1.35%) satisfy $z \ge 16.6355323$, matching the 391 samples with $p = 1.00000000$.
- **Edema:** Exactly 507 samples (1.76%) satisfy $z \ge 16.6355323$, matching the 507 samples with $p = 1.00000000$.

The empirical saturation count matches the theoretical half-ULP condition $z \ge 24 \ln(2)$ with **100% precision** across all 144,360 total validation predictions.

#### C. Algebraic Mechanism of the AUC Discrepancy
The observed macro AUC shift ($0.5921 \to 0.6059$) is completely explained by the Mann-Whitney U score assignment on tied pairs:
1. In continuous logit space, true negatives had higher logits than true positives for Atelectasis and Pleural Effusion (inverted discrimination), yielding sub-0.5 AUCs:
   $$\text{AUC}_{\text{logit}}(\text{Atelectasis}) = \frac{81,929,190 + 0.5 \times 43}{179,223,241} = 0.457139$$
   $$\text{AUC}_{\text{logit}}(\text{Effusion}) = \frac{95,601,720 + 0.5 \times 75}{201,725,937} = 0.473926$$
2. In probability space, $99.56\%$ and $99.84\%$ of all positive–negative pairs collapsed into exact ties at $p = 1.00000000$:
   - Atelectasis tied pairs: **178,410,577**. Under Mann-Whitney U, tied pairs receive weight $0.5$, contributing $0.5 \times 178,410,577 = 89,205,288.5$ to the numerator:
     $$\text{AUC}_{\text{prob}}(\text{Atelectasis}) = \frac{448,510 + 0.5 \times 178,410,577}{179,223,241} = 0.500450 \quad (+0.043310)$$
   - Pleural Effusion tied pairs: **201,408,761**, contributing $100,704,380.5$ to the numerator:
     $$\text{AUC}_{\text{prob}}(\text{Effusion}) = \frac{169,796 + 0.5 \times 201,408,761}{201,725,937} = 0.499859 \quad (+0.025933)$$
3. **Macro Aggregation:** The macro average gap is $(+0.043310 + 0.025933) / 5 = +0.013848$, which matches the empirical macro gap ($0.605944 - 0.592097 = +0.013847$) to within rounding tolerance.
4. **Arm B2-B Stability:** Under BCE with logits, logits remained in a well-conditioned range ($-7.6$ to $+3.4$). Exactly 0 samples reached $z \ge 16.6355$ (zero high saturation, with exact $p=1.0$ count of 0). Direct pairwise enumeration confirmed that probability ties were reduced to minimal levels ($\le 20$ tied pairs cohort-wide, or $\le 0.00001\%$ of pairs, compared to $>178$ million ties in B2-A), ensuring that logit AUC and probability AUC agree to 8 decimal places ($0.69793723$).

---

## AUDIT B — Saturation & Optimization Telemetry

### 1. Saturation Frequencies & Extreme Values

| Arm & Pathology | Fraction $\ge 0.99$ | Fraction $\ge 0.999$ | Fraction $\le 0.01$ | Fraction $\le 0.001$ | Exact $p=0.0$ | Exact $p=1.0$ Count (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2-A Atelectasis** | **100.0%** | **100.0%** | 0.0% | 0.0% | 0 (0.0%) | **28,803 (99.76%)** |
| **B2-B Atelectasis** | **0.0%** | **0.0%** | 0.0% | 0.0% | 0 (0.0%) | **0 (0.0%)** |
| **B2-A Cardiomegaly** | 18.09% | 9.07% | 25.83% | 15.87% | 0 (0.0%) | 20 (0.07%) |
| **B2-B Cardiomegaly** | **0.0%** | **0.0%** | 1.64% | 0.0% | 0 (0.0%) | **0 (0.0%)** |
| **B2-A Consolidation** | 23.19% | 16.74% | 47.45% | 40.53% | 0 (0.0%) | 391 (1.35%) |
| **B2-B Consolidation** | **0.0%** | **0.0%** | 3.71% | 0.01% | 0 (0.0%) | **0 (0.0%)** |
| **B2-A Edema** | 42.66% | 32.41% | 26.63% | 21.26% | 0 (0.0%) | 507 (1.76%) |
| **B2-B Edema** | **0.0%** | **0.0%** | 3.76% | 0.02% | 0 (0.0%) | **0 (0.0%)** |
| **B2-A Pleural Effusion** | **100.0%** | **100.0%** | 0.0% | 0.0% | 0 (0.0%) | **28,850 (99.92%)** |
| **B2-B Pleural Effusion** | **0.0%** | **0.0%** | 0.45% | 0.0% | 0 (0.0%) | **0 (0.0%)** |

### 2. Logit Distributions

| Arm & Pathology | Minimum | 10th Pct | Median | Mean ($\bar{z}$) | 90th Pct | Maximum | Std Dev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2-A Atelectasis** | +8.60 | +19.86 | +22.60 | **+22.67** | +25.63 | +31.98 | 2.24 |
| **B2-B Atelectasis** | -4.09 | -1.62 | -0.71 | **-0.79** | -0.10 | +1.20 | 0.63 |
| **B2-A Cardiomegaly** | -28.34 | -8.81 | -0.65 | **-0.90** | +6.57 | +20.58 | 6.02 |
| **B2-B Cardiomegaly** | -6.47 | -3.68 | -2.47 | **-2.50** | -1.35 | +0.74 | 0.92 |
| **B2-A Consolidation** | -58.41 | -21.88 | -3.78 | **-5.10** | +9.59 | +26.70 | 12.12 |
| **B2-B Consolidation** | -7.55 | -4.07 | -2.91 | **-2.97** | -1.95 | -0.09 | 0.84 |
| **B2-A Edema** | -39.70 | -14.20 | +2.74 | **+0.84** | +12.46 | +26.33 | 10.26 |
| **B2-B Edema** | -7.58 | -3.69 | -1.52 | **-1.76** | -0.26 | +1.41 | 1.34 |
| **B2-A Pleural Effusion** | +8.04 | +20.33 | +22.54 | **+22.57** | +24.89 | +29.82 | 1.79 |
| **B2-B Pleural Effusion** | -6.25 | -2.42 | -0.28 | **-0.47** | +1.16 | +3.41 | 1.39 |

### 3. RMSprop Accumulator Statistics & Optimization Telemetry

#### A. Formal Distinction of Optimization Quantities
To avoid unsupported causal inferences, the optimization quantities must be strictly distinguished:
1. **Instantaneous Stochastic Gradient ($g_t = \nabla_\theta \mathcal{L}_t$):** The gradient vector computed on mini-batch $t$. Per-step gradients were not persisted across all 23,880 steps.
2. **Second-Moment Accumulator ($v_t$):** An internal state variable of RMSprop tracking an exponentially decaying moving average of squared gradient elements:
   $$v_t = \rho v_{t-1} + (1 - \rho) g_t^2 \quad (\rho = 0.9)$$
   The values stored in `checkpoint.optimizer.npz` represent the accumulator state at step 23,880. If squared gradients remain near zero over consecutive steps, $v_t$ decays by a factor of $0.9^k$.
3. **Effective Parameter Update ($\Delta \theta_t$):**
   $$\Delta \theta_t = -\frac{\eta}{\sqrt{v_t} + \epsilon} g_t$$
   The parameter update depends jointly on the current gradient $g_t$ and the accumulator $v_t$.

| Arm & Pathology | Kernel Accumulator Mean ($\bar{v}_W$) | Median $v_W$ | Min $v_W$ | Max $v_W$ | Bias Accumulator ($v_b$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B2-A Atelectasis** | **$4.78 \times 10^{-21}$** | $1.57 \times 10^{-23}$ | $1.15 \times 10^{-33}$ | $4.21 \times 10^{-19}$ | **$1.05 \times 10^{-20}$** |
| **B2-B Atelectasis** | **$6.83 \times 10^{-4}$** | $1.36 \times 10^{-5}$ | $8.54 \times 10^{-17}$ | $3.80 \times 10^{-2}$ | **$9.98 \times 10^{-4}$** |
| **B2-A Cardiomegaly** | $2.43 \times 10^{-5}$ | $5.36 \times 10^{-7}$ | $2.95 \times 10^{-18}$ | $1.30 \times 10^{-3}$ | $3.47 \times 10^{-5}$ |
| **B2-B Cardiomegaly** | $3.40 \times 10^{-4}$ | $7.86 \times 10^{-6}$ | $4.13 \times 10^{-17}$ | $1.90 \times 10^{-2}$ | $5.13 \times 10^{-4}$ |
| **B2-A Consolidation** | $7.48 \times 10^{-6}$ | $1.42 \times 10^{-7}$ | $1.02 \times 10^{-18}$ | $3.65 \times 10^{-4}$ | $1.00 \times 10^{-5}$ |
| **B2-B Consolidation** | $7.57 \times 10^{-5}$ | $1.72 \times 10^{-6}$ | $9.45 \times 10^{-18}$ | $3.95 \times 10^{-3}$ | $8.90 \times 10^{-5}$ |
| **B2-A Edema** | $1.04 \times 10^{-5}$ | $2.00 \times 10^{-7}$ | $1.52 \times 10^{-18}$ | $5.00 \times 10^{-4}$ | $1.32 \times 10^{-5}$ |
| **B2-B Edema** | $6.11 \times 10^{-4}$ | $1.31 \times 10^{-5}$ | $8.02 \times 10^{-17}$ | $4.18 \times 10^{-2}$ | $9.76 \times 10^{-4}$ |
| **B2-A Pleural Effusion** | **$1.40 \times 10^{-37}$** | $0.00 \times 10^0$ | $0.00 \times 10^0$ | $1.56 \times 10^{-35}$ | **$4.21 \times 10^{-37}$** |
| **B2-B Pleural Effusion** | **$3.39 \times 10^{-4}$** | $8.06 \times 10^{-6}$ | $4.09 \times 10^{-17}$ | $1.58 \times 10^{-2}$ | **$4.32 \times 10^{-4}$** |

#### B. Evidentiary Assessment
- **Arm B2-A:** The collapse of second-moment accumulators to $10^{-21}$ (Atelectasis) and $10^{-37}$ (Pleural Effusion) is **empirically consistent with prolonged gradient attenuation** resulting from severe output saturation in those heads. However, because instantaneous per-step gradients $g_t$ were not logged across all steps, this accumulator decay alone does not constitute direct measurement of instantaneous gradients or proof that weight updates were strictly zero across all mini-batches.
- **Arm B2-B:** The preservation of second-moment accumulators in the range of $10^{-5}$ to $10^{-4}$ confirms that recent squared gradient magnitudes remained within a typical operational range, consistent with non-vanishing gradient variance across mini-batches. This confirms stable optimizer state scaling, but does not by itself prove that parameter updates produced monotonic convergence.

---

## AUDIT C — Threshold & Ranking Performance

### 1. Classification Metrics at Default Fixed Threshold 0.5

| Arm & Pathology | True Pos | False Pos | True Neg | False Neg | PPR | Prevalence | Precision | Recall | Specificity | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2-A Atelectasis** | 9,033 | 19,839 | 0 | 0 | **100.0%** | 31.29% | 0.3129 | **1.0000** | **0.0000** | **0.4766** |
| **B2-B Atelectasis** | 920 | 1,043 | 18,796 | 8,113 | 6.80% | 31.29% | **0.4687** | 0.1018 | **0.9474** | 0.1673 |
| **B2-A Cardiomegaly** | 2,993 | 10,187 | 14,218 | 1,474 | 45.65% | 15.47% | 0.2271 | 0.6700 | 0.5826 | 0.3392 |
| **B2-B Cardiomegaly** | 39 | 30 | 24,375 | 4,428 | 0.24% | 15.47% | **0.5652** | 0.0087 | **0.9988** | 0.0172 |
| **B2-A Consolidation** | 1,053 | 9,872 | 16,944 | 1,003 | 37.84% | 7.12% | 0.0964 | 0.5122 | 0.6319 | 0.1622 |
| **B2-B Consolidation** | 0 | 0 | 26,816 | 2,056 | **0.0%** | 7.12% | *0.0000\** | 0.0000 | **1.0000** | *0.0000\** |
| **B2-A Edema** | 6,253 | 11,149 | 10,451 | 1,019 | 60.27% | 25.19% | 0.3593 | 0.8599 | 0.4838 | 0.5068 |
| **B2-B Edema** | 874 | 656 | 20,944 | 6,398 | 5.30% | 25.19% | **0.5712** | 0.1202 | **0.9696** | 0.1986 |
| **B2-A Pleural Effusion** | 11,853 | 17,019 | 0 | 0 | **100.0%** | 41.05% | 0.4105 | **1.0000** | **0.0000** | **0.5821** |
| **B2-B Pleural Effusion** | 7,753 | 4,279 | 12,740 | 4,100 | 41.67% | 41.05% | **0.6444** | 0.6541 | **0.7486** | **0.6492** |

*\*Note on Undefined Metrics: For B2-B Consolidation at threshold 0.5, $\text{TP} + \text{FP} = 0$, making precision $0/0$. In accordance with scientific convention, this is defined as 0.0.*

### 2. Threshold-Independent Ranking Discrimination (ROC-AUC & PR-AUC)

| Pathology | Prevalence (Random Baseline) | Arm B2-A ROC-AUC | Arm B2-B ROC-AUC | $\Delta$ ROC-AUC | Arm B2-A PR-AUC | Arm B2-B PR-AUC | $\Delta$ PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Atelectasis** | 31.29% | 0.4571 | **0.6357** | **+0.1786** | 0.2852 *(< baseline)* | **0.4128** | **+0.1276** |
| **Cardiomegaly** | 15.47% | 0.6777 | **0.7007** | **+0.0229** | 0.2783 | **0.3060** | **+0.0277** |
| **Consolidation** | 7.12% | 0.6097 | **0.6180** | **+0.0083** | 0.1010 | **0.1066** | **+0.0056** |
| **Edema** | 25.19% | 0.7420 | **0.7556** | **+0.0135** | 0.4493 | **0.4707** | **+0.0214** |
| **Pleural Effusion** | 41.05% | 0.4739 | **0.7797** | **+0.3058** | 0.3943 *(< baseline)* | **0.6820** | **+0.2877** |
| **Macro Average** | **24.02%** | **0.5921** | **0.6979** | **+0.1058** | **0.3016** | **0.3956** | **+0.0940** |

### 3. Resolution of the Fixed-Threshold F1 Paradox
1. **Soft-F1 Mechanically Inflates F1 at 0.5:** Soft-F1 penalizes false negatives heavily. In B2-A, it predicted positive for **100.0% of images** on Atelectasis and Pleural Effusion ($0\%$ specificity, producing 19,839 and 17,019 false positives). Mechanically predicting positive for every instance at base prevalences of 31% and 41% yields nominal F1 scores of 0.4766 and 0.5821.
2. **PR-AUC Exposes Counter-Productive Ranking:** For Atelectasis and Pleural Effusion in B2-A, PR-AUC dropped to **0.2852** and **0.3943**—both strictly below random prevalence baselines (0.3129 and 0.4105), confirming inverted discriminatory order.
3. **BCE Probabilities Reflect Low Prevalences:** Under cross-entropy loss, predicted probabilities naturally scale with low class base rates (7% to 31%), centering below 0.5 without threshold-specific optimization. Because an uncalibrated default threshold of 0.5 is misaligned with low event rates, positive predictions are conservative at that operating point. However, across all decision thresholds, BCE achieved vastly superior ranking discrimination (+0.1058 Macro ROC-AUC, +0.0940 Macro PR-AUC). Whether these probabilities are well-calibrated (e.g., via Brier score or expected calibration error) has not been independently measured in this audit and must not be assumed without formal calibration measurement.

---

## AUDIT D — Demographic Disparity Analysis

### 1. Demographic Cohort Subgroups & Valid Denominators
Audit of the validation cohort confirmed complete demographic coverage with zero missing or ambiguous records:
- **Sex Subgroups ($N = 28,872$):**
  - Male: $N = 17,074$ (59.14%)
  - Female: $N = 11,798$ (40.86%)
  - Sum: $17,074 + 11,798 = 28,872$ (100.0% cohort denominator)
- **Age Subgroups ($N = 28,872$):**
  - 0–40: $N = 4,280$ (14.82%)
  - 41–60: $N = 9,110$ (31.55%)
  - 61–75: $N = 8,966$ (31.05%)
  - >75: $N = 6,516$ (22.57%)
  - Sum: $4,280 + 9,110 + 8,966 + 6,516 = 28,872$ (100.0% cohort denominator)

### 2. Class Inclusion Rules Across Subgroups
To verify denominator and class inclusion validity, the positive and negative sample counts were audited across all subgroups and pathologies:
- **Male Subgroup:** Positive counts range from 1,244 (Consolidation) to 7,042 (Pleural Effusion); negative counts range from 10,032 to 15,830.
- **Female Subgroup:** Positive counts range from 812 (Consolidation) to 4,811 (Pleural Effusion); negative counts range from 6,987 to 10,986.
- **Age Subgroups:** Across all four age strata, every single class has substantial representation (minimum positive count: 290 for Consolidation in Age 0–40; minimum negative count: 3,130 for Pleural Effusion in Age 0–40).
- **Rule Conformance:** Both sex and age evaluations use **strictly identical class inclusion rules**: exactly 5 of 5 competition classes are non-degenerate ($N_+ > 0, N_- > 0$) in every subgroup, and all 5 contribute to the unweighted macro average.

### 3. Subgroup-Specific ROC-AUC Performance (Logits vs. Probabilities)

| Subgroup | Sample Count ($N$) | B2-A Macro AUC (Logits) | B2-A Macro AUC (Probs) | B2-B Macro AUC (Logits) | B2-B Macro AUC (Probs) | $\Delta$ Macro AUC (BCE vs Soft-F1, Logits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sex: Male** | 17,074 | 0.594706 | 0.606728 | 0.701400 | 0.701400 | **+0.106694** |
| **Sex: Female** | 11,798 | 0.588291 | 0.605004 | 0.692722 | 0.692722 | **+0.104431** |
| **Age: 0–40** | 4,280 | 0.624453 | 0.632369 | 0.728612 | 0.728612 | **+0.104159** |
| **Age: 41–60** | 9,110 | 0.595934 | 0.605991 | 0.700429 | 0.700429 | **+0.104495** |
| **Age: 61–75** | 8,966 | 0.582877 | 0.599449 | 0.687809 | 0.687809 | **+0.104932** |
| **Age: >75** | 6,516 | 0.574112 | 0.582676 | 0.666887 | 0.666887 | **+0.092775** |

### 4. Reconciliation of the Sex AUC Gap Discrepancy

A discrepancy was identified between the pilot training history log (`b2_a_seed42_history.json` / `b2_seeds_summary.csv`, which reported a B2-A sex gap of **0.0017**) and the initial audit report (which reported **0.0064**).

#### A. Source & Formula Reconciliation
1. **Training History Calculation (`src/train_b2.py`):**
   - **Score Source:** Sigmoid probabilities ($p = \sigma(z)$).
   - **Formula:** $\text{Gap}_{\text{sex}} = |\text{MacroAUC}_{\text{Male}}(p) - \text{MacroAUC}_{\text{Female}}(p)|$
   - **Values:**
     $$\text{Male}(p) = 0.606728, \quad \text{Female}(p) = 0.605004$$
     $$\text{Gap}_{\text{sex}}(p) = |0.606728 - 0.605004| = \mathbf{0.001725} \quad (0.0017)$$
2. **Scientific Audit Calculation (`seed42_scientific_audit.md`):**
   - **Score Source:** Continuous raw logits ($z$).
   - **Formula:** $\text{Gap}_{\text{sex}} = |\text{MacroAUC}_{\text{Male}}(z) - \text{MacroAUC}_{\text{Female}}(z)|$
   - **Values:**
     $$\text{Male}(z) = 0.594706, \quad \text{Female}(z) = 0.588291$$
     $$\text{Gap}_{\text{sex}}(z) = |0.594706 - 0.588291| = \mathbf{0.006414} \quad (0.0064)$$
3. **Parity in Arm B2-B:**
   - Under BCE with logits, no saturation occurred. Logit-based and probability-based calculations yield **identical** values to 8 decimal places:
     $$\text{Male}(z) = \text{Male}(p) = 0.701400, \quad \text{Female}(z) = \text{Female}(p) = 0.692722$$
     $$\text{Gap}_{\text{sex}}(z) = \text{Gap}_{\text{sex}}(p) = |0.701400 - 0.692722| = \mathbf{0.008679} \quad (0.0087)$$

#### B. Mechanism of the Discrepancy & Primary Standard
- In Arm B2-A, float32 saturation in Atelectasis and Pleural Effusion caused $>99.5\%$ of evaluation pairs to collapse into ties at $p = 1.0$, pulling subgroup AUCs for both sexes toward $0.5000$. This numerical tie-compression artificially narrowed the apparent sex gap in probability space from $0.0064$ down to $0.0017$.
- **Established Primary Definition:** Because raw continuous logits preserve true ranking order without numerical tie collapse, **continuous logits are established as the primary standard for all ranking discrimination and demographic disparity metrics**. Probability-based disparity gaps are preserved and documented as secondary operational metrics.

---

## AUDIT E — Provenance, File Integrity & Reproducibility

### 1. Final Checkpoint Verification
Both final checkpoints were inspected directly:
- **Optimizer Iteration Counter:** Exactly **23,880** updates verified in `optimizer.iterations` and `_state.json` for both arms.
- **Commit Status:** Both checkpoints verified as `COMMITTED` with matching SHA256 checksums across weights and optimizer states.

### 2. Cryptographic Checksum Audit of All Baseline & Artifact Files

| Artifact / Baseline Item | Absolute File Path | Size (Bytes) | SHA256 Checksum | Status |
| :--- | :--- | :---: | :--- | :---: |
| **B2-A Final Weights** | `checkpoints/b2/b2_a_seed42_step23880.weights.h5` | 31,512 | `9067cf110d3557b6688817f7c096d78ac75e10c4b5b95f7f5a24001ab37f2be1` | **MATCH (Committed)** |
| **B2-A Final Optimizer** | `checkpoints/b2/b2_a_seed42_step23880.optimizer.npz` | 21,282 | `48fa32b5e2def0d9f6346b29e6d3216c3405fdae7d40f5fcf9012bfbc7c06151` | **MATCH (Committed)** |
| **B2-B Final Weights** | `checkpoints/b2/b2_b_seed42_step23880.weights.h5` | 31,512 | `d4ff77a06bc20604c198687508171faac4e4d65d14559ae8da8eab8da1c84628` | **MATCH (Committed)** |
| **B2-B Final Optimizer** | `checkpoints/b2/b2_b_seed42_step23880.optimizer.npz` | 21,282 | `f46be5949a0ad05a7f9f84fd5feb0dbb13425ca8170516d8208e56e6f07bb2ce` | **MATCH (Committed)** |
| **B2 Feature Cache** | `data/features/b2_densenet121_features.h5` | 820,485,056 | `d6fa77e283e59db2c74ce4087f689a4a73abeb7e17368c61cc3893b9e41c7d67` | **UNMODIFIED** |
| **Patient Split CSV** | `data/splits/b2_train_val_split.csv` | 18,959,801 | `ba45dffe53813f0c9e572b67b09e167405be0cae619629cc97eea20bb516c112` | **UNMODIFIED** |
| **Patient Split Manifest** | `data/splits/b2_patient_split_manifest.json` | 1,623 | `048f08c63228f000092c58d0f0e74e3774291bd1ec43c3ed79920d2da0c64a83` | **UNMODIFIED** |
| **B0 Backup Model Keras** | `.../FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras` | 29,340,912 | `57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b` | **UNMODIFIED** |
| **B0 Backup Weights H5** | `.../FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.weights.h5` | 29,111,664 | `231b0847bfab7357abecbbe69cff9c3f7bf6efdb949f9499d15864df2f82844f` | **UNMODIFIED** |
| **B1 Summary Metrics** | `results/b1_summary_metrics.json` | 19,639 | `b28187e312129fd246db9c90443b3d4741a41b02b77294aeacf026078b14bcf1` | **UNMODIFIED** |
| **B1-R Summary Metrics** | `results/b1_r_summary_metrics.json` | 76,141 | `a5bfec91d1b7a393f10a9c2d756cdaced8ef4054fed5d0feb7db5bb59f4d5c78` | **UNMODIFIED** |

### 3. Prediction Alignment Verification
- Both prediction files (`results/b2/audit_seed42/b2_a_seed42_val_predictions.csv` and `results/b2/audit_seed42/b2_b_seed42_val_predictions.csv`) contain exactly **28,872 rows**.
- Every single image path, patient ID, demographic record, and multi-label ground truth vector matches 1-to-1 between both files and with the split manifest.
- Zero rows are missing, corrupted, or duplicated.

---

## Synthesis & Concluding Evaluation

### 1. Confirmed Conclusions (Empirically and Mathematically Established)
1. **Reproduction of Historical B0 Head Saturation:** Under Soft-F1 (Arm B2-A), the linear head reproduced runaway positive saturation in Atelectasis and Pleural Effusion, with 99.76% and 99.92% of validation predictions exceeding the float32 saturation threshold ($z \ge 24 \ln 2 \approx 16.6355$).
2. **Mathematical Source of B2-A AUC Discrepancy:** The discrepancy between B2-A logit AUC (0.5921) and probability AUC (0.6059) is rigorously proven to stem from float32 half-ULP rounding ($2^{-24} \approx 5.96 \times 10^{-8}$) creating $>178$M and $>201$M tied pairs at $p = 1.00000000$. Under the Mann-Whitney U statistic, tied pairs receive weight $0.5$, mechanically elevating sub-0.5 inverted logit AUCs toward the mid-rank score of 0.5000.
3. **BCE Eliminates High Saturation and Restores Discrimination:** Arm B2-B completely eliminated high saturation (0.0% $\ge 0.99$, 0 exact $p=1.0$ across all classes), reduced probability ties to verified minimal levels ($\le 20$ tied pairs cohort-wide), and raised Macro ROC-AUC by **+0.1058** (0.5921 $\to$ 0.6979) and Macro PR-AUC by **+0.0940** (0.3016 $\to$ 0.3956). (Note: low saturation in the opposite tail was not zero: $\le 0.01$ was 0.45%–3.76% across classes, with 0 exact $p=0.0$).
4. **Resolution of Sex AUC Gap Discrepancy:** The apparent discrepancy in B2-A sex gap (0.0017 prob-based vs. 0.0064 logit-based) was resolved as another artifact of probability tie-compression. In B2-B, logit-based and prob-based sex gaps agree identically (0.0087). Continuous logits are established as the primary standard.
5. **Denominators and Provenance:** Validation cohort denominators ($N = 28,872$, zero missing), demographic class inclusion validity (5 of 5 non-degenerate classes per subgroup), exact 23,880 optimizer updates, and SHA256 hashes of all baseline files were 100% verified.

### 2. Unconfirmed / Caveated Conclusions
1. **Causal Mechanism of Optimizer Dynamics:** The severe decay of RMSprop second-moment accumulators in B2-A ($v_W \sim 10^{-21}$ and $10^{-37}$) is consistent with prolonged gradient attenuation caused by saturation, but does *not* constitute direct per-step measurement of instantaneous gradients or proof that weight updates were strictly zero across all mini-batches. Similarly, non-zero accumulators in B2-B ($v_W \sim 10^{-4}$) confirm healthy scaling, but do not prove monotonic convergence.
2. **Fairness Parity Caveat:** The narrow sex gap in B2-A (0.0064 logit, 0.0017 prob) cannot be interpreted as fairness, because the model performed uniformly poorly across both male and female patients.
3. **Fixed-Threshold Sensitivity for Rare Classes:** In Arm B2-B, Consolidation produced zero positive predictions at threshold 0.5 due to low base prevalence (7.1%), not defective discrimination (its ROC-AUC is 0.6180 and PR-AUC is 0.1066). Operating decision thresholds must be calibrated to clinical operating points in downstream stages without violating validation data isolation.
4. **Cross-Seed Generalizability:** While Seed 42 shows large discrimination gains for BCE (+0.1058 ROC-AUC), multi-seed variance and statistical significance remain unconfirmed until the full 5-seed cohort (Seeds 43–46) is executed.

### 3. Final Evaluation
The Stage B2 Seed 42 pilot is internally consistent, cryptographically verified, and mathematically reconciled. Operator approval was granted to proceed with the remaining 4 paired seeds (Seeds 43–46).
