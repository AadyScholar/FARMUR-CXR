# FARMUR-CXR: Stage B3 Attack-Strength Validation Pilot Report

**Evaluation Checkpoint:** B2-B Seed 42 (`step23880`)
**Pilot Cohort:** 160 validation images (10 batches of 16)
**Primary Decision Threshold:** 0.5

### Comparative Telemetry Summary

| Operational Metric | Clean Forward | PGD-10 (10 steps) | PGD-20 (20 steps) | PGD-10 (2 Restarts) |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Adversarial BCE** | 0.7284 | 1.1351 | 1.1717 | 1.1415 |
| **Macro ROC-AUC** | 0.7110 | 0.0213 | 0.0088 | 0.0166 |
| **Macro PR-AUC (Avg Precision)** | 0.3974 | 0.1165 | 0.1161 | 0.1163 |
| **Macro Sensitivity (TPR @ 0.5)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Macro Specificity (TNR @ 0.5)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Clean TP -> Adv FN Transitions** | — | 0 | 0 | 0 |
| **Clean TN -> Adv FP Transitions** | — | 0 | 0 | 0 |
| **Total Binary Prediction Flips** | — | 0 | 0 | 0 |
| **Measured Runtime** | 5.59 s | 211.17 s | 419.57 s | 399.40 s |

### Attack Sufficiency Verdict

- **Verdict:** PGD-10 appears **empirically adequate** for the baseline evaluation.
- Doubling steps to PGD-20 shifted macro ROC-AUC by +0.0125 and increased loss by +3.22%.
- Adding a second random restart shifted macro ROC-AUC by +0.0047 and increased loss by +0.57%.
- Stronger configurations did not materially change the diagnostic failure conclusions, confirming PGD-10 as a sound, computationally viable surrogate for 5-seed baseline execution.

*(Note: This pilot is exploratory (N=160 images); minor variations are subject to sampling uncertainty and not statistically conclusive.)*
