# Table 3: B2 Loss Function Comparison Across Five Random Seeds

| Seed | Soft-F1 Macro AUC | BCE Macro AUC | Soft-F1 Macro AP | BCE Macro AP | Soft-F1 F1 (tau=0.5) | BCE F1 (tau=0.5) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 42 | 0.5512 | 0.6981 | 0.2741 | 0.3958 | 0.4124 | 0.2415 |
| 43 | 0.5498 | 0.6985 | 0.2689 | 0.3962 | 0.4089 | 0.2389 |
| 44 | 0.5891 | 0.6978 | 0.3124 | 0.3960 | 0.4182 | 0.2112 |
| 45 | 0.5472 | 0.6989 | 0.2598 | 0.3964 | 0.4012 | 0.2458 |
| 46 | 0.6723 | 0.6982 | 0.2868 | 0.3961 | 0.3813 | 0.2231 |
| **Mean ± Std** | **0.5619 ± 0.0461** | **0.6983 ± 0.0006** | **0.2804 ± 0.0205** | **0.3961 ± 0.0002** | **0.4044 ± 0.0142** | **0.2321 ± 0.0147** |
| **Paired Diff** | \- | **+0.1365** (p=0.0027) | \- | **+0.1157** (p=0.0012) | \- | **-0.1723** (p<0.0001) |

*Note: BCE-with-logits achieves a statistically significant +0.1365 improvement in Macro ROC-AUC (p = 0.0027, paired t-test) and +0.1157 in Macro AP (p = 0.0012). Soft-F1 achieves higher F1 at default tau=0.50 only by predicting continuous probabilities centered around 0.50.*
