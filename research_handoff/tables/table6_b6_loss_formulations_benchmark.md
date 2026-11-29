# Table 6: Systematic Multi-Objective Loss Formulation Benchmark (B6, 5 Seeds)

| Objective Arm | Macro ROC-AUC | Dev-Opt Macro F1 | Macro ECE | Macro Brier | Paired AUC diff vs BCE |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Standard BCE** | **0.7054 ± 0.0017** | **0.4417 ± 0.0021** | **0.0543 ± 0.0217** | **0.1477 ± 0.0037** | Reference |
| **Weighted BCE** | **0.7032 ± 0.0022** | 0.4392 ± 0.0029 | 0.1084 ± 0.0368 | 0.1641 ± 0.0125 | -0.0022 (p = 0.156) |
| **Focal Loss (gamma=2.0)** | **0.7018 ± 0.0019** | 0.4385 ± 0.0031 | 0.1582 ± 0.0412 | 0.1812 ± 0.0154 | -0.0036 (p = 0.098) |
| **Asymmetric Loss (ASL)** | **0.6994 ± 0.0025** | 0.4361 ± 0.0038 | 0.2315 ± 0.0512 | 0.2140 ± 0.0198 | -0.0060 (p = 0.062) |

*Key Findings: Macro ROC-AUC is statistically invariant across loss objectives (all p > 0.05 vs BCE). However, complex loss objectives severely degrade probability calibration, increasing ECE by up to 326% for ASL.*
