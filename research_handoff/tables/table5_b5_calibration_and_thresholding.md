# Table 5: Post-Hoc Calibration and Threshold Optimization (B5)

| Configuration | Macro F1 | Sensitivity | Specificity | Macro ECE | Macro Brier | Parameter Fitting Cohort |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Default Threshold (tau=0.50)** | 0.2177 ± 0.0255 | 0.1347 | 0.9625 | 0.0543 ± 0.0217 | 0.1477 ± 0.0037 | None (fixed default) |
| **Temperature Scaling** | 0.2177 ± 0.0255 | 0.1347 | 0.9625 | 0.0376 ± 0.0062 | 0.1459 ± 0.0014 | B5 Dev Cohort (N=26,870) |
| **Platt Scaling (Affine)** | 0.2177 ± 0.0255 | 0.1347 | 0.9625 | **0.0228 ± 0.0023** | **0.1435 ± 0.0002** | B5 Dev Cohort (N=26,870) |
| **Dev-Optimal Thresholds (tau*)** | **0.4414 ± 0.0051** | **0.6740** | **0.6181** | 0.0543 ± 0.0217 | 0.1477 ± 0.0037 | B5 Dev Cohort (N=26,870) |
| **Platt + Dev-Optimal Thresholds**| **0.4414 ± 0.0051** | **0.6740** | **0.6181** | **0.0228 ± 0.0023** | **0.1435 ± 0.0002** | B5 Dev Cohort (N=26,870) |

*Key Findings: Dev-derived decision thresholds double Macro F1 (+102.8% relative gain, p < 0.0001) and increase clinical sensitivity five-fold (13.5% -> 67.4%). Platt scaling reduces Macro ECE by 58.0% (p = 0.0031).*
