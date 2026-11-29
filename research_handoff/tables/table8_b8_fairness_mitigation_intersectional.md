# Table 8: Demographic Disparity Mitigation Across 5 Seeds (B8)

| Mitigation Arm | Macro ROC-AUC | Sex AUC Gap | Paired Sex Gap diff | Age AUC Gap | Macro ECE |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Baseline ERM** | 0.7054 ± 0.0017 | 0.0431 ± 0.0028 | Reference | 0.0588 ± 0.0016 | 0.0543 ± 0.0217 |
| **Group-Balanced Sex** | 0.7056 ± 0.0018 | 0.0418 ± 0.0025 | -0.0013 (p = 0.0063) | 0.0592 ± 0.0021 | 0.0551 ± 0.0224 |
| **Group-Balanced Age** | 0.7041 ± 0.0016 | 0.0411 ± 0.0039 | -0.0020 (p = 0.0612) | 0.0579 ± 0.0028 | 0.0582 ± 0.0241 |
| **Intersectional Reweight**| 0.7039 ± 0.0019 | **0.0396 ± 0.0033**| **-0.0035 (p = 0.0009)**| 0.0600 ± 0.0025 | 0.0594 ± 0.0238 |
| **Combined Arm** | 0.7051 ± 0.0017 | 0.0412 ± 0.0026 | -0.0019 (p = 0.0124) | 0.0581 ± 0.0019 | 0.1112 ± 0.0312 |

*Key Findings: Intersectional sample reweighting achieves an 8.1% relative reduction in Sex AUC disparity (p = 0.0009) while preserving global Macro ROC-AUC within 0.0015 (p = 0.513). Age disparities remain unmitigated due to clinical multimorbidity in geriatric patients (>75 years).*
