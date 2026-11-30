# Table 2: Verified Research Performance Summary

| Stage | Condition | Sample Size | Macro ROC-AUC | Macro PR-AUC | Macro F1 | Demographic Disparity | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | Clean Baseline | N=202 | 0.6019 | N/A | 0.4370 | N/A | Verified |
| B2 | BCE 5-Seed Baseline | 5 seeds | 0.6983 +/- 0.0006 | 0.3962 | 0.2065 | Sex Gap: 0.0083 +/- 0.0015 | Verified |
| B2 | Soft-F1 Loss | 5 seeds | 0.5619 +/- 0.0461 | N/A | 0.4134 | Sex Gap: 0.0072 +/- 0.0024 | Verified |
| B4 | Fast-AT Clean | N=2,002 | 0.6541 | 0.3335 | 0.3564 | Sex Gap: 0.0406 | Qualified (Defective AT) |
| B4 | Fast-AT PGD-10 | N=2,002 | 0.2595 | 0.1480 | 0.3564 | Sex Gap: 0.0168 | Qualified (Defective AT) |
| B5 | Class-Specific Thresholds | N=2,002 | 0.7054 | 0.3860 | 0.4414 | N/A | Verified (Zero Leakage) |
| B6 | Weighted BCE Loss | 5 seeds | 0.7048 +/- 0.0005 | 0.3847 | 0.4412 | Sex Gap: 0.0426 | Verified (p=0.0189) |
| B7 | Clean Linear Logit | N=244 | 0.7066 | 0.4190 | 0.3560 | Sex Gap: 0.0818 | Verified Linear Model |
| B7 | FGSM (eps=4/255) | N=244 | 0.0641 | 0.1377 | 0.0376 | Sex Gap: 0.0335 | Verified Linear Attack |
| B7 | PGD-10 (eps=4/255) | N=128 | 0.0510 | 0.1373 | 0.0093 | Sex Gap: 0.0193 | Verified Linear Attack |
| B8 | Intersectional Weighting | 5 seeds | 0.7039 +/- 0.0019 | 0.3844 | 0.4420 | Sex Gap: 0.0396 (p=0.0054) | Verified |
