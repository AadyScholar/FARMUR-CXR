# FARMUR-CXR — Stage 3A-P0: Invalidated Historical Stage 3A vs. Corrected Stage 3A-P0 Comparison

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Note on Data Provenance:** The original invalidated Stage 3A files (`research_improvements/stage_3a/`) remain preserved untouched as a documented historical audit trail. This document quantifies how repairing the double-sigmoid architecture defect and restoring the Stage 2B Fast-AT protocol changed every experimental outcome.

---

## 1. Architectural & Algorithmic Differences

| Component | Invalidated Stage 3A (`stage_3a/`) | Corrected Stage 3A-P0 (`stage_3a_corrected/`) |
| :--- | :--- | :--- |
| **Output Layer** | Retained `FARMUR_CXR_B0.keras` `dense` layer (`activation='sigmoid'`) | Replaced with `keras.layers.Dense(5, activation=None, name='linear_head')` on `global_average_pooling2d` |
| **Loss Input** | Passed sigmoid probabilities $p \in (0, 1)$ into `sigmoid_cross_entropy_with_logits` | Passed true unbounded logits $z \in (-\infty, +\infty)$ into `sigmoid_cross_entropy_with_logits` |
| **Evaluation Sigmoid** | Computed $\sigma(\sigma(z)) \in [0.5000, 0.7311]$ | Computed single $\sigma(z) \in (0, 1)$ matching Stage 2B & 2E (`max diff <= 5.26e-6`) |
| **Model D Fast-AT Protocol** | Omitted random init; used plain FGSM ($\alpha = 4/255$) | Stage 2B Fast-AT: uniform init $[-\epsilon, +\epsilon]$, $\alpha = 5/255$, $L_\infty$ proj, $[0, 1]$ clip |
| **Preflight Validation** | Printed `(Linear logits verified)` from tensor shape only | Structural layer-activation assertion + negative regression test rejecting raw B0 |

---

## 2. Clean Evaluation Impact: Core Test ($N=2,002$) & Expert Validation ($N=202$)

### 2.1 Internal Core Test ($N=2,002$, 660 Patients)

| Model | Stage | Macro ROC-AUC | Macro PR-AUC | Macro F1 (@0.50) | Macro Spec (@0.50) | Macro F1 (Dev-Opt) | Macro ECE | Macro Brier | Prob Range |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | Stage 3A (Buggy) | `0.706149` | `0.388206` | `0.356443` | `0.000000` | `0.356443` | `0.326294` | `0.267344` | `[0.5001, 0.7195]` |
| **Model A** | **Stage 3A-P0 (Fixed)** | **`0.706149`** | **`0.388206`** | **`0.193012`** | **`0.938051`** | **`0.441396`** | **`0.038443`** | **`0.145075`** | `[0.0005, 0.9421]` |
| **Model B** | Stage 3A (Buggy) | `0.705514` | `0.383944` | `0.356443` | `0.000000` | `0.356443` | `0.329722` | `0.271762` | `[0.5002, 0.7059]` |
| **Model B** | **Stage 3A-P0 (Fixed)** | **`0.705514`** | **`0.383944`** | **`0.186454`** | **`0.952150`** | **`0.440979`** | **`0.031642`** | **`0.144388`** | `[0.0009, 0.8758]` |
| **Model C** | Stage 3A (Buggy) | `0.666255` | `0.356368` | `0.356443` | `0.000000` | `0.374069` | `0.286301` | `0.249627` | `[0.5000, 0.7047]` |
| **Model C** | **Stage 3A-P0 (Fixed)** | **`0.705858`** | **`0.387767`** | **`0.222379`** | **`0.932206`** | **`0.437739`** | **`0.024253`** | **`0.143456`** | `[0.0004, 0.9487]` |
| **Model D** | Stage 3A (Buggy) | `0.500000` | `0.227872` | `0.356443` | `0.000000` | `0.356443` | `0.272128` | `0.250000` | `[0.5000, 0.5000]` |
| **Model D** | **Stage 3A-P0 (Fixed)** | **`0.702323`** | **`0.380260`** | **`0.154261`** | **`0.962414`** | **`0.431161`** | **`0.030160`** | **`0.144879`** | `[0.0014, 0.8710]` |

### 2.2 CheXpert Expert Validation ($N=202$, 200 Patients)

| Model | Invalidated Stage 3A ROC-AUC | Corrected Stage 3A-P0 ROC-AUC | Invalidated F1 (Dev-Opt) | Corrected F1 (Dev-Opt) | Invalidated ECE | Corrected ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | `0.770621` | `0.770633` | `0.426605` | `0.563269` | `0.272683` | `0.106030` |
| **Model B** | `0.777638` | `0.777638` | `0.426605` | `0.577431` | `0.284678` | `0.096359` |
| **Model C** | `0.777855` | `0.779341` | `0.458075` | `0.505465` | `0.239584` | `0.097364` |
| **Model D** | `0.500000` | **`0.774024`** | `0.426605` | `0.463559` | `0.223762` | `0.104423` |

---

## 3. Adversarial Evaluation Impact ($N=500$ Subset)

| Model | Stage | Clean ROC-AUC | FGSM ROC-AUC | PGD-10 ROC-AUC | Clean Loss | PGD-10 Loss | $\Delta$ Loss (PGD-10) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | Stage 3A (Buggy) | `0.704055` | `0.096550` | `0.015916` | `0.730479` | `1.133454` | `+0.402975` |
| **Model A** | **Stage 3A-P0 (Fixed)** | `0.704055` | **`0.059910`** | **`0.046135`** | **`0.454748`** | **`5.755184`** | `+5.300436` |
| **Model B** | Stage 3A (Buggy) | `0.700511` | `0.080364` | `0.006833` | `0.738242` | `1.141539` | `+0.403297` |
| **Model B** | **Stage 3A-P0 (Fixed)** | `0.700511` | **`0.053127`** | **`0.045081`** | **`0.445598`** | **`5.352942`** | `+4.907343` |
| **Model C** | Stage 3A (Buggy) | `0.676111` | `0.412410` | `0.236184` | `0.691828` | `0.847510` | `+0.155682` |
| **Model C** | **Stage 3A-P0 (Fixed)** | **`0.702675`** | **`0.062822`** | **`0.047591`** | **`0.444897`** | **`5.847499`** | `+5.402602` |
| **Model D** | Stage 3A (Buggy) | `0.500000` | `0.384297` | `0.244037` | `0.693147` | `0.697795` | `+0.004648` |
| **Model D** | **Stage 3A-P0 (Fixed)** | **`0.698983`** | **`0.041444`** | **`0.029597`** | **`0.449192`** | **`4.887787`** | `+4.438596` |

### Key Conclusions From Historical vs. Corrected Comparison

1. **The "0.5000 Representation Collapse" Was Entirely an Implementation Artifact:** Once true linear logits replaced B0's sigmoid output, Model D's Core Test ROC-AUC jumped from `0.500000` to `0.702323` and Expert Validation ROC-AUC jumped from `0.500000` to `0.774024`.
2. **The Apparent `0.4124` FGSM / `0.2362–0.2440` PGD-10 ROC-AUC Was Also an Artifact of Sigmoid Gradient Attenuation:** Because `evaluate_adversarial_stage_3a.py` backpropagated attack loss through B0's sigmoid output $\sigma(z)$, attack gradients were attenuated by the Jacobian factor $\sigma(z)(1-\sigma(z))$ (which vanished completely for deeply negative logits $z \approx -30$ in buggy Model D and $z \approx -11.6$ in buggy Model C). Under true linear-logit gradients, Model C drops to `0.0628` (FGSM) and `0.0476` (PGD-10), and Model D drops to `0.0414` (FGSM) and `0.0296` (PGD-10)—matching Models A and B cleanly.
3. **Why Earlier Stage 3A Should Be Preserved as Invalidated:** Keeping `stage_3a/` intact alongside `stage_3a_corrected/` provides transparent scientific accountability demonstrating how ChatGPT's independent audit caught the double-sigmoid bug and how Stage 3A-P0 resolved it.
