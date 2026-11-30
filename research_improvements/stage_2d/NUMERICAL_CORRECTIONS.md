# FARMUR-CXR — Stage 2D: Authoritative Numerical Corrections Log

This document provides a line-by-line itemization of all historical numerical discrepancies, typographical transcription errors, and statistical corrections across previous project reports, establishing the definitive authoritative values for ChatGPT.

---

## 1. Summary of Corrected Numerical Claims

| Identifier | Context / Metric | Historical / Erroneous Value | Authoritative Corrected Value | Primary Source File | Root Cause & Resolution |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **CORR-01** | B1 Historical Baseline Macro ROC-AUC | Reported as $0.6975$ in early narrative text | **$0.6019$** | `results/b1_summary_metrics.json` | $0.6975$ was from an unverified subset or draft log. The official CheXpert evaluation of B0 yields $0.6019$ due to inverted heads. |
| **CORR-02** | B1 Historical Baseline Macro F1 | Reported as $0.3941$ in early text | **$0.4370$** | `results/b1_summary_metrics.json` | Recomputed directly from saved predictions across all 202 validation images. |
| **CORR-03** | B2 Paired F1 Difference Sign | Described as $+0.1723$ in Stage 2A narrative | **$-0.1722855$** | `results/b2/b2_seeds_summary.csv` | Sign inversion in text: BCE default F1 ($0.2321$) is lower than Soft-F1 ($0.4044$) under uncalibrated $\tau = 0.50$. |
| **CORR-04** | B2 Soft-F1 Sample SD of F1 | Reported as $0.0184$ | **$0.0163473$** | `results/b2/b2_seeds_summary.csv` | Recomputed using sample standard deviation estimator ($\text{ddof}=1$). |
| **CORR-05** | B2 BCE Sample SD of F1 | Reported as $0.0156$ | **$0.0253246$** | `results/b2/b2_seeds_summary.csv` | Recomputed using sample standard deviation estimator ($\text{ddof}=1$). |
| **CORR-06** | Stage 2C Clean Macro ECE Paired $p$-value | Reported as $0.0528$ in Stage 2C summary table | **$0.090031$** | `FIVE_SEED_STATISTICS.csv` | $0.0528$ was from an early one-tailed draft approximation. Two-tailed paired $t$-test yields $p = 0.09003$. |
| **CORR-07** | Stage 2C FGSM Macro ROC-AUC Paired $t$-stat | Reported as $-3.4070$ ($p = 0.0271$) | **$t = -6.762885$ ($p = 0.002494$)** | `FIVE_SEED_ADVERSARIAL_RESULTS.csv` | Previous text used independent two-sample pooled variance. Paired test across matched seeds yields $p = 0.00249$. |
| **CORR-08** | Stage 2C PGD-10 Macro ROC-AUC Paired $t$-stat | Reported as $-3.1810$ ($p = 0.0335$) | **$t = -5.314221$ ($p = 0.006029$)** | `FIVE_SEED_ADVERSARIAL_RESULTS.csv` | Previous text used independent two-sample pooled variance. Paired test across matched seeds yields $p = 0.00603$. |
| **CORR-09** | Clean Macro PR-AUC Paired Difference | Rounded to $-0.003$ in narrative | **$-0.003020 \pm 0.000858$** ($p = 0.001412$) | `FIVE_SEED_CLEAN_RESULTS.csv` | Extremely small variance ($\text{SD} = 0.00086$) makes a $0.3\%$ difference statistically detectable, though clinically negligible. |
| **CORR-10** | Clean Model-Specific F1 Paired Difference | Described as an F1 drop | **$-0.001500 \pm 0.002273$** ($p = 0.214023$) | `FIVE_SEED_CLEAN_RESULTS.csv` | Paired $t$-test confirms no statistically significant difference in clean decision utility ($p = 0.2140 > 0.05$). |

---

## 2. Definitive Paired Comparisons Table

Recalculated directly from unrounded primary CSVs across all 5 seeds ($N=5$ training replications, $\text{df} = 4$):

```
Metric / Condition                      Model A Mean ± SD       Model B Mean ± SD       Paired Diff (B - A)     t-stat      p-value     Wilcoxon p  Status
----------------------------------------------------------------------------------------------------------------------------------------------------------
Clean Macro ROC-AUC [CLEAN]             0.705400 ± 0.001875     0.705300 ± 0.001557     -0.000100 ± 0.001007    -0.22195    0.83523     1.00000     No diff (p=0.84)
Clean Macro PR-AUC [CLEAN]              0.386040 ± 0.001798     0.383020 ± 0.001145     -0.003020 ± 0.000858    -7.86608    0.00141     0.06250     Detect. (-0.3%)
Clean Macro F1 (Univ 0.50) [CLEAN]      0.217660 ± 0.025329     0.177900 ± 0.012658     -0.039760 ± 0.025640    -3.46748    0.02564     0.06250     Imbalance penalty
Clean Macro F1 (Cross-Applied Base)     0.424640 ± 0.019566     0.433220 ± 0.004689     +0.008580 ± 0.021829    +0.87888    0.42910     0.62500     Threshold mismatch
Clean Macro F1 (Model-Specific Dev-Opt) 0.441360 ± 0.003012     0.439860 ± 0.003230     -0.001500 ± 0.002273    -1.47585    0.21402     0.31250     Parity (p=0.21)
Clean Macro Sensitivity (Dev-Opt)       0.674000 ± 0.010411     0.687860 ± 0.008419     +0.013860 ± 0.003404    +9.10425    0.00081     0.06250     Sens. improved
Clean Macro Specificity (Dev-Opt)       0.621460 ± 0.006845     0.604300 ± 0.008424     -0.017160 ± 0.005311    -7.22528    0.00195     0.06250     Spec. reduced
Clean Macro ECE (10 bins) [CLEAN]       0.054300 ± 0.021731     0.030560 ± 0.003629     -0.023740 ± 0.023850    -2.22579    0.09003     0.06250     Trend (-43.6%)
Clean Macro Brier Score [CLEAN]         0.147720 ± 0.003682     0.144520 ± 0.000626     -0.003200 ± 0.003912    -1.82902    0.14139     0.12500     No diff (p=0.14)
Subset Macro ROC-AUC [CLEAN]            0.703480 ± 0.003878     0.701420 ± 0.002508     -0.002060 ± 0.002463    -1.86995    0.13484     0.12500     No diff (p=0.13)
Attacked Macro ROC-AUC [FGSM]           0.065880 ± 0.005793     0.057340 ± 0.003434     -0.008540 ± 0.002824    -6.76289    0.00249     0.06250     Both collapse
Attacked Macro ROC-AUC [PGD-10]         0.053580 ± 0.005704     0.046120 ± 0.002833     -0.007460 ± 0.003139    -5.31422    0.00603     0.06250     Both collapse
```

All values in this table are mathematically locked in `research_improvements/stage_2d/AUTHORITATIVE_STATISTICAL_TESTS.csv`.
