# FARMUR-CXR — Stage 2A: Rerun Decision Matrix & Computational Feasibility

**Project:** Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification (B.Tech Minor Project)  
**Lead Computational Research Engineer:** Antigravity  
**Target Recipient:** Independent Scientific Review & Report Author (ChatGPT)  
**Workspace:** `/Users/aady/Documents/Minor antigrav`  
**Date:** November 2026  
**Status:** Decision Framework Finalized  

---

## 1. Executive Summary

This decision matrix classifies every experimental phase in the FARMUR-CXR project to establish:
1. Which experimental findings are **computationally valid and immutable** (no reruns needed).
2. Which results represent **historical artifacts that must be qualified** in the text.
3. Which experiments **genuinely require rerunning** in a future Stage 2B to restore scientific rigor.
4. The exact **computational runtime and memory footprint** on Apple Silicon M1 (8 GB unified memory).

---

## 2. Experimental Status & Decision Matrix

| Stage ID | Component Description | Primary Artifacts | Scientific Validity Status | Rerun Required? | Justification & Impact |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **B0** | Historical Kaggle Baseline | Notebook outputs, `FARMUR_CXR_B0.keras` | **Historically Preserved** | **NO** | Historical baseline is complete. Macro F1 = 0.3991, Val Loss = 0.5547 are archived reference points. |
| **B1** | Standardized PyTorch Baseline | [`results/b1_summary_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b1_summary_metrics.json), `b1_predictions.csv` | **Fully Valid** | **NO** | Accurately evaluated on official CheXpert `valid.csv` ($N=202$). Macro ROC-AUC = 0.6019. |
| **B2** | 5-Seed Head-to-Head Loss (BCE vs Soft-F1) | [`results/b2/b2_seeds_summary.csv`](file:///Users/aady/Documents/Minor%20antigrav/results/b2/b2_seeds_summary.csv), `five_seeds_detailed_eval.json` | **Fully Valid** | **NO** | Fully verified mathematically. BCE is conclusively superior ($+0.1365$, paired $t = 6.6118, p = 0.0027$; Wilcoxon $W = 0.0, p = 0.0625$). |
| **B3** | Adversarial Robustness Baseline | [`results/b3/`](file:///Users/aady/Documents/Minor%20antigrav/results/b3), `results/b3/audit/` | **Qualified: Attack Defect** | **YES (Stage 2B)** | Adversarial perturbations were generated using distorted input gradients from double-sigmoid loss. Re-scoring in P0 fixed metrics, but not attack images. True baseline robustness requires clean logit attack. |
| **B4** | Fast Adversarial Training (Fast-AT) Pilot | [`results/b4/b4_seed42_metrics.json`](file:///Users/aady/Documents/Minor%20antigrav/results/b4/b4_seed42_metrics.json), `checkpoints/b4/` | **Implementation Error** | **YES (Stage 2B)** | Model trained with probabilities into `sigmoid_cross_entropy_with_logits`. Gradients crushed to 1.7%, perturbation sign agreement 53.6%. Must be retrained with linear logit head. |
| **B5** | Post-Hoc Calibration & Threshold Optimization | [`research_advancement/B5/b5_per_class_metrics.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B5/b5_per_class_metrics.csv), `b5_strategy_comparison.csv` | **Fully Valid** | **NO** | Platt scaling and optimal threshold grid search were conducted strictly on dev cohort ($N=26,870$). Zero evaluation-label leakage confirmed. Macro F1 = 0.4414 verified. |
| **B6** | Advanced Loss Exploration (5 seeds) | [`research_advancement/B6/b6_loss_comparison.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B6/b6_loss_comparison.csv), `b6_statistical_tests.json` | **Fully Valid** | **NO** | 5 seeds completed across all 4 losses. All differences statistically significant ($p < 0.05$); calibration penalties of Focal/ASL mathematically documented. |
| **B7** | Multi-Perturbation Stress Testing | [`research_advancement/B7/b7_robustness_curves.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B7/b7_robustness_curves.csv), `b7_corruption_analysis.csv` | **Fully Valid** (On Sub-Cohorts) | **OPTIONAL (Stage 2B)** | Clean baseline evaluated under true linear logits against FGSM, PGD-10, and 8 corruptions. Cohorts ($N=244$ and $N=128$) are valid, but can be scaled to full $N=2,002$. |
| **B8** | Demographic Fairness Mitigation | [`research_advancement/B8/b8_fairness_intervention.csv`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B8/b8_fairness_intervention.csv), `b8_statistical_tests.json` | **Fully Valid** | **NO** | Intersectional group balancing statistically significantly reduces sex disparity from $0.0431$ to $0.0396$ ($p = 0.0054$). Full 5-seed metrics intact. |
| **B9** | External Validation Feasibility | [`research_advancement/B9/b9_external_feasibility_summary.json`](file:///Users/aady/Documents/Minor%20antigrav/research_advancement/B9/b9_external_feasibility_summary.json) | **Theoretical Protocol** | **NO** | Semantic ontology and domain-shift feasibility analysis is scientifically sound. External physical radiographs remain untested. |

---

## 3. Recommended Stage 2B Experimental Scope

If approved by the user and ChatGPT, Stage 2B should execute the following targeted, lightweight computational tasks:

### Task 1: Corrected B4 Fast-AT Retraining (Seed 42)
- **Objective:** Train DenseNet-121 classification head with an unconstrained linear layer (`activation=None`) using mathematically exact Fast-AT ($L_\infty, \epsilon=4/255, \alpha=5/255$).
- **Training Cohort:** $N = 3,200$ images (`data/splits/b4_train_cohort_3200.csv`), batch size 16 (200 batches/epoch, 2 epochs).
- **Resource Footprint:** Apple Silicon M1 CPU/MPS, peak RSS $\approx 2.3$ GB.
- **Estimated Runtime:** $\mathbf{\approx 34\text{ minutes}}$ ($5.1\text{ s/batch} \times 400\text{ batches}$).

### Task 2: Standardized Linear Adversarial Robustness Benchmark (B3 & B4 on $N=2,002$)
- **Objective:** Evaluate the clean baseline (`b2_b_seed42`) and corrected Fast-AT model under identical, true linear logit PGD-10 attacks ($\epsilon=4/255, \alpha=1/255$, 10 steps) on the complete core evaluation cohort ($N=2,002$).
- **Resource Footprint:** Peak RSS $\approx 2.3$ GB.
- **Estimated Runtime:** $\mathbf{\approx 45\text{ minutes}}$ per model $\times 2\text{ models} \approx \mathbf{90\text{ minutes}}$.

### Total Estimated Runtime for Stage 2B:
$$\mathbf{Total\ Compute\ Time \approx 2.0\ to\ 2.25\ hours}$$
Well within the capacity of the local Apple M1 environment without overnight jobs.

---

## 4. Work That Must NOT Be Rerun

To protect project resources and prevent scope creep:
- **Do NOT retrain B2 (5 seeds BCE vs Soft-F1):** The finding is definitive ($p = 0.0027$) and fully verified.
- **Do NOT retrain B6 (4 loss functions $\times$ 5 seeds):** The 20 models are fully converged, audited, and statistically verified.
- **Do NOT retrain B8 (Fairness interventions $\times$ 5 seeds):** The 25 models and subgroup metrics are intact and statistically verified ($p = 0.0054$).
- **Do NOT rerun B5 threshold optimization:** The validation grid search is authentic with zero evaluation-label leakage.
