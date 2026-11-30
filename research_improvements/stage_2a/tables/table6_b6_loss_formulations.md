# Table 6: Authoritative 5-Seed Benchmark of Advanced Loss Formulations (Phase B6)

| Loss Formulation | Eval Macro ROC-AUC | Delta vs BCE | Paired p-value | Optimal Macro F1 | Macro ECE |
| --- | --- | --- | --- | --- | --- |
| Bce | 0.7054 +/- 0.0019 | 0.0000 | Ref (BCE) | 0.4415 | 0.0543 |
| Weighted Bce | 0.7048 +/- 0.0017 | +0.0065 | 0.0189 | 0.4408 | 0.1084 |
| Focal Loss | 0.6994 +/- 0.0013 | +0.0011 | 0.0002 | 0.4363 | 0.1024 |
| Asymmetric Loss | 0.7000 +/- 0.0015 | +0.0016 | 0.0001 | 0.4376 | 0.2929 |

*Note: All three loss variants exhibit statistically significant AUC decrements relative to standard BCE (p < 0.05), and Focal/ASL severely worsen calibration error (ECE > 0.11).*