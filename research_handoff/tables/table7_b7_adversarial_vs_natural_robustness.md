# Table 7: Multi-Budget Adversarial Robustness vs Natural Imaging Corruptions (B7)

### (A) Adversarial Perturbation Response (True Linear Logits, N=128 Stratified Core Cohort)
| Perturbation Budget | Standard BCE FGSM | Standard BCE PGD-10 | Fast-AT B4 FGSM | Fast-AT B4 PGD-10 |
|:---|:---:|:---:|:---:|:---:|
| **Clean (eps = 0)** | 0.7066 | 0.7066 | 0.6667 | 0.6667 |
| **eps = 1/255** | 0.0725 | 0.0723 | 0.2190 | 0.0816 |
| **eps = 2/255** | 0.0596 | 0.0643 | 0.1972 | 0.1256 |
| **eps = 4/255** | 0.0641 | 0.0510 | 0.1958 | 0.2283 |

### (B) Natural Radiographic Corruptions Response (Standard BCE, N=128 Stratified Core Cohort)
| Corruption Type | Parameter Severity | Macro ROC-AUC | Retention vs Clean |
|:---|:---:|:---:|:---:|
| **Clean Baseline** | None | 0.7066 | 100.0% |
| **Brightness Increase** | Delta = +0.15 | 0.7042 | 99.7% |
| **Contrast Compression** | Factor = 0.75 | 0.7051 | 99.8% |
| **Contrast Compression** | Factor = 0.50 | 0.7031 | 99.5% |
| **Gaussian Blur (Mild)** | Sigma = 1.0 px | 0.6874 | 97.3% |
| **Gaussian Noise (Mild)** | Sigma = 0.05 | 0.6698 | 94.8% |
| **Gaussian Blur (Severe)**| Sigma = 1.6 px | 0.6542 | 92.6% |
| **Gaussian Noise (Severe)**| Sigma = 0.10 | 0.6371 | 90.2% |

*Key Findings: DenseNet-121 retains over 90% of its discriminative capacity under substantial natural radiographic noise, contrast reduction, and blurring. In contrast, adversarial perturbations of even eps=1/255 cause catastrophic performance collapse to < 0.10 AUC.*
