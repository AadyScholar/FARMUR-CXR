# FARMUR-CXR: Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: Academic Research](https://img.shields.io/badge/license-Academic%20Research-green.svg)](LICENSE)
[![Hardware: Apple Silicon M1](https://img.shields.io/badge/hardware-Apple%20Silicon%20M1-orange.svg)](#hardware--computational-environment)

A scientifically rigorous empirical investigation into **objective formulations, adversarial vulnerabilities, Fast Adversarial Training (Fast-AT), and demographic performance disparities** in deep chest radiograph classification (DenseNet-121 on CheXpert Small).

---

## Executive Summary & Research Trajectory

FARMUR-CXR evaluates multi-label classification across the five consensus competition pathologies from the Stanford CheXpert dataset: **Atelectasis**, **Cardiomegaly**, **Consolidation**, **Edema**, and **Pleural Effusion**. 

The research progressed across five systematic empirical phases (Stages B0 through B4) and concluded with a 10,000-repetition patient-clustered nonparametric bootstrap analysis:

1. **Stage B0 / B1 — Baseline Audit & Probability Saturation:**
   - Evaluated the historical baseline model trained with a batch-wise macro Soft-F1 objective.
   - Identified that for three of five pathologies (Atelectasis, Edema, Pleural Effusion), predictions completely saturated at $\hat{y} = 1.000000$ (100% positive prediction rate, 0.0000 specificity), collapsing probability-based ROC-AUC to 0.5000 due strictly to tied ranks.
   - Verified that patient overlap between official CheXpert `train.csv` and `valid.csv` was zero ($0$); B0 lacked an internal patient-level split within its training partition, but there was no data leakage across official partitions.
2. **Stage B1.1 / B1.2 / B1-R — Loss Dynamics & Logit Inversion:**
   - Mathematically proved the **zero-gradient property**: for any mini-batch where class $c$ is absent ($y_{ic} = 0\ \forall i$), the gradient of Macro Soft-F1 with respect to predicted probabilities is identically zero ($\nabla_{\hat{y}} \mathcal{L} = 0$), exerting zero penalty on false-positive drift.
   - Direct extraction of pre-sigmoid logits revealed that continuous logits exhibited an **inverse ranking association** on the evaluated cohort (Logit ROC-AUCs of $0.3247$ to $0.3607$).
   - Re-evaluation using exact nearest-neighbor interpolation (B1-R) confirmed that probability saturation was intrinsic to model weights, not an interpolation artifact (verified macro specificity: **0.3094**).
3. **Stage B2 — Controlled 5-Seed Objective Comparison ($N = 28,872$ internal validation images):**
   - Controlled paired comparison of Macro Soft-F1 (Arm B2-A) against numerically stable Binary Cross-Entropy (BCE) with logits (Arm B2-B) across five random seeds (Seeds 42–46) on frozen DenseNet-121 features.
   - BCE achieved a repeatable, statistically significant improvement in continuous ranking: Macro Logit ROC-AUC increased from $0.5619 \pm 0.0461$ to $0.6983 \pm 0.0006$ (paired difference: $+0.1365$, paired t-test $p=0.0027$; exact two-sided Wilcoxon $p=0.0625$, the theoretical minimum possible for $N=5$). Macro AP rose from $0.2804 \pm 0.0319$ to $0.3961 \pm 0.0004$ ($+0.1157$).
   - Explained the critical divergence between threshold-free ranking metrics (ROC-AUC / AP) and fixed-threshold metrics (F1 at $\tau=0.50$), where uncalibrated raw scores at $\tau=0.50$ prioritize specificity ($0.9610$) over recall on imbalanced labels.
4. **Stage B3 — White-Box Adversarial Robustness Baseline ($N = 2,002$ core cohort, 660 patients):**
   - Evaluated frozen B2-B models under bounded pixel-space perturbations ($L_\infty \le 4/255$, FGSM and 10-step PGD).
   - Unprotected DenseNet-121 classifiers suffered catastrophic vulnerability: Macro ROC-AUC collapsed from $0.7054 \pm 0.0019$ (clean) down to $0.0156 \pm 0.0085$ under PGD-10 ($0.0166$ for Seed 42), representing near-complete rank inversion on the evaluated cohort.
   - **Clean Baseline Threshold Behavior:** Under clean evaluation, B3 Seed 42 outputs continuous probabilities strictly within $[0.5001, 0.7195]$; at default $\tau=0.50$, it yields a 100% positive prediction rate and 0.0000 specificity. Continuous ranking (ROC-AUC 0.7061) is preserved because positive patients receive higher risk scores within this band, demonstrating how continuous discrimination completely decouples from uncalibrated default-threshold utility.
5. **Stage B4 — Fast Adversarial Training (Fast-AT) Pilot ($N = 2,002$):**
   - Implemented single-step Fast-AT (Wong et al., 2020) on the classification head (5,125 trainable parameters) while keeping the DenseNet-121 backbone frozen in inference mode.
   - Fast-AT lifted PGD-10 Macro ROC-AUC to $0.2595$ ($\Delta = +0.2428$ over B2-B Seed 42, 95% CI: $[+0.2270, +0.2596]$).
   - However, clean discrimination degraded (Clean Macro ROC-AUC dropped to $0.6541$, $\Delta = -0.0520$, 95% CI: $[-0.0647, -0.0394]$), and all evaluation predictions collapsed into a narrow band $\ge 0.50$.
   - **Crucially, an adversarial AUC of 0.2595 remains far below 0.5000, representing persistent rank inversion under attack.** The tested single-seed head-only pilot did not establish a successful adversarial defense.
6. **Patient-Clustered Nonparametric Bootstrap Analysis (10,000 Replications):**
   - Quantified patient-cluster sampling uncertainty conditional on fixed checkpoints across 660 patient clusters.
   - Under PGD-10 attack, Atelectasis ($+0.1847$), Cardiomegaly ($+0.3100$), Consolidation ($+0.4069$), and Edema ($+0.3077$) all showed positive shifts with 95% CIs strictly excluding zero. Only Pleural Effusion spanned zero ($[-0.0025, +0.0128]$).
   - Proven that the apparent narrowing of demographic performance gaps under attack (e.g. sex gap shrinking to $0.0040$) is a mathematical artifact of performance floor collapse, not algorithmic equity.

---

## Consolidated Performance Matrix

| Stage | Model / Arm | Objective | Eval Cohort | Clean Macro ROC-AUC | PGD-10 Macro ROC-AUC | Clean F1 ($\tau=0.5$) | Specificity ($\tau=0.5$) | Key Status / Calibration State |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0** | Historical Baseline | Macro Soft-F1 | $N=16$ (batch) | N/A* | N/A | 0.56* (rep.) | Unknown | Single-batch training artifact |
| **B1** | B0 Audit (Bilinear) | Macro Soft-F1 | $N=202$ | 0.6019 | N/A | 0.4370 | 0.3397 | 3/5 classes 100% saturated ($\hat{y}=1.0$) |
| **B1-R**| B0 Audit (Nearest) | Macro Soft-F1 | $N=202$ | 0.5953 | N/A | 0.4521 | 0.3094 | Logit AUC inverts (0.32–0.36) |
| **B2-A**| 5-Seed Soft-F1 | Macro Soft-F1 | $N=28,872$ | $0.5619 \pm 0.046$| N/A | $0.4044 \pm 0.016$| $0.3412 \pm 0.014$| Severe logit drift; high loss |
| **B2-B**| 5-Seed BCE-logits | BCE with logits | $N=28,872$ | **$0.6983 \pm 0.001$**| N/A | $0.2321 \pm 0.025$| **$0.9610 \pm 0.008$**| Uncalibrated at 0.5; clean ranking |
| **B3** | Frozen B2-B Baseline | BCE with logits | $N=2,002$ | **$0.7054 \pm 0.002$**| **$0.0156 \pm 0.009$**| $0.3564 \pm 0.000$| $0.0000 \pm 0.000$| Catastrophic PGD vulnerability; clean spec=0 |
| **B4** | Fast-AT Head Pilot | 0.5 Clean+0.5 Adv | $N=2,002$ | 0.6541 | 0.2595 | 0.3564 | 0.0000 | Logits compress to $\sim 0$ ($p \ge 0.5$) |
| **Boot**| 10k Rep. Paired Diff| $B4 - B2\_B$ (S42) | $N=2,002$ | **-0.0520** | **+0.2428** | $\pm 0.0000$ | $\pm 0.0000$ | Clean loss & adv shift verified |

*\*Note: Historical B0 validation metrics reflect an unresolved discrepancy between screenshot documentation (Macro F1 $\approx 0.56$, loss $\approx 0.45$), saved notebook cell outputs (Macro F1 $\approx 0.3991$, loss $\approx 0.5547\text{--}0.5886$), and a single 16-image augmented mini-batch validation generator. Historical B0 records never compiled, evaluated, or reported ROC-AUC.*

---

## Primary Documentation & Traceability

- **Master Research Report (21 Sections):** [`docs/FARMUR_CXR_MASTER_RESEARCH_REPORT.md`](docs/FARMUR_CXR_MASTER_RESEARCH_REPORT.md)
- **Definitive Submission Copy:** [`docs/FARMUR_CXR_MASTER_RESEARCH_REPORT_DEFINITIVE.md`](docs/FARMUR_CXR_MASTER_RESEARCH_REPORT_DEFINITIVE.md)
- **Scientific Audit & Correction Log:** [`docs/MASTER_REPORT_CORRECTION_LOG.md`](docs/MASTER_REPORT_CORRECTION_LOG.md)
- **Adversarial Robustness Design Document:** [`docs/B3_adversarial_robustness_design.md`](docs/B3_adversarial_robustness_design.md)
- **Feature Extraction Pipeline Spec:** [`docs/b2_feature_extraction_pipeline.md`](docs/b2_feature_extraction_pipeline.md)

---

## Repository Structure

```text
.
├── checkpoints/              # Model weights and head parameters
│   ├── b2/                   # Frozen B2-A and B2-B checkpoints (Seeds 42–46)
│   └── b4/                   # Fast-AT trained head weights (Seed 42)
├── dashboard/                # Interactive Streamlit results dashboard
├── data/
│   ├── features/             # Feature cache metadata & extraction manifests
│   └── splits/               # Patient-clustered split manifests & CSVs
├── docs/                     # Academic reports, logs, and technical specs
├── logs/                     # Runtime execution and verification logs
├── results/                  # Structured evaluation outputs, JSONs, and CSVs
│   ├── b2/                   # B2 five-seed summary and detailed evaluations
│   ├── b3/                   # B3 adversarial robustness baseline results
│   ├── b4/                   # B4 Fast-AT pilot results and independent audits
│   └── statistical_analysis/ # 10,000-repetition bootstrap distribution artifacts
└── src/                      # Source code (evaluation, training, audit, bootstrap)
```

---

## Hardware & Computational Environment

All experiments and audits were conducted locally on Apple Silicon:
- **Processor:** Apple M1 (8 cores: 4 performance + 4 efficiency)
- **Memory:** 8 GB unified memory
- **Environment:** macOS, Python 3.11, TensorFlow 2.16+, PyTorch 2.2+ (CPU deterministic execution)
- **Design Constraint:** Batch size 16, memory-efficient streaming, zero in-memory dataset replication.

---

## Ethical Considerations & Clinical Disclaimer

> [!CAUTION]
> **NOT FOR CLINICAL DIAGNOSIS OR MEDICAL DECISION-SUPPORT**  
> The models, checkpoints, weights, and scripts in this repository are experimental academic research prototypes developed exclusively for a B.Tech minor project. They exhibit complete positive prediction saturation at standard thresholds, total vulnerability to adversarial perturbations, and uncalibrated risk scores.  
> **These models must never be deployed, tested, or relied upon for clinical diagnosis, patient triage, treatment planning, or any medical purpose.**
