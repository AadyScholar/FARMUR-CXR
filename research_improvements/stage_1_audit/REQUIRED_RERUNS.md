# FARMUR-CXR Audit: Required Reruns & Computational Feasibility Assessment
**Document Identifier:** `research_improvements/stage_1_audit/REQUIRED_RERUNS.md`  
**Purpose:** Formal Appraisal of Proposed Computational Reruns vs. Analytical Reconciliations  
**Auditor:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 2026  

---

## 1. Guiding Scientific Principles for Reruns

Under the standing honesty and resource rules of this project:
1. **Never rerun models when discrepancies stem from documentation or aggregation errors.** If the underlying predictions and checkpoints are intact, re-extracting the true values is preferred over wasteful recomputation.
2. **Never initiate long jobs (>30 minutes) without explicit user approval.**
3. **Strict Stage 1 Boundary:** In Stage 1, **no models are retrained and no new adversarial attacks are launched.**

---

## 2. Appraisal of Potential Reruns

| Proposed Experiment / Rerun | Material Scientific Need | Existing Artifact Status | Rerun Required in Stage 1? | Feasibility & Runtime on Apple M1 | Recommendation for Stage 2 |
|:---|:---:|:---:|:---:|:---:|:---|
| **B2 Head-to-Head Soft-F1 vs. BCE** | Low | Checkpoints, logs, and `b2_seeds_summary.csv` 100% intact | **NO (Resolved analytically)** | $\sim 25$ min across 5 seeds | **Do not rerun.** The true numbers exist in `b2_seeds_summary.csv`. Simply correct Table 3. |
| **B5 Calibration & Dev Thresholds** | Low | Feature caches, dev models, and per-class CSVs 100% intact | **NO (Resolved analytically)** | $\sim 3.5$ min | **Do not rerun.** The true numbers exist in `b5_per_class_metrics.csv`. Simply correct `07_PER_CLASS_RESULTS.csv`. |
| **B6 Multi-Loss Formulation Benchmark** | Low | 20 model checkpoints and predictions 100% intact | **NO (Resolved analytically)** | $\sim 8.5$ min | **Do not rerun.** The true numbers exist in `b6_loss_comparison.csv`. Simply correct Table 6. |
| **B8 Fairness Mitigation Benchmark** | Low | 25 model checkpoints and subgroup CSVs 100% intact | **NO (Resolved analytically)** | $\sim 22.5$ min | **Do not rerun.** Fully verified against `b8_fairness_intervention.csv`. |
| **B7 PGD-10 on Full 2,002 Cohort (Linear Logits)** | **Medium-High** | B3 evaluated 2,002 under double-sigmoid; B7 evaluated 128 under linear logits | **NO (Deferred to Stage 2)** | $\sim 75$ min per model ($\sim 7.5$ hours for 6 models) | **Candidate for Stage 2.** Would eliminate the cohort size disparity between B3 and B7 permanently. |
| **Multi-Seed B4 Fast-AT Training (Seeds 43–46)** | Low-Medium | Seed 42 Fast-AT checkpoint verified by 10,000 bootstrap resamples | **NO (Deferred to Stage 2)** | $\sim 34.5$ min per seed ($\sim 2.3$ hours for 4 seeds) | **Optional.** 10,000 patient-clustered bootstrap resamples already establish statistical significance ($p < 0.0001$). |
| **Figure 1, 2, 3, 4 Dynamic Re-rendering** | **High** | Requires updating plotting script without synthetic formulas | **NO (Stage 2 task)** | $< 30$ seconds (Python script) | **Execute immediately upon Stage 2 authorization.** |

---

## 3. Summary of Rerun Decisions

### 3.1 What is CANCELLED / UNNECESSARY:
- **No model retraining is required** for Stages B0, B1, B2, B5, B6, or B8. All underlying checkpoints and predictions are verified bit-for-bit identical to their SHA-256 fingerprints. The apparent contradictions were entirely caused by manual data transcription errors during table drafting.

### 3.2 What is READY for Execution in Stage 2 (Pending User Approval):
1. **Regeneration of Figures 1, 2, 3, 4:**  
   Update `generate_all_evidence.py` to read dynamically from verified CSVs/JSONs and eliminate synthetic formulas (runtime: $\approx 15$ seconds).
2. **Optional Full-Cohort Adversarial Evaluation ($N = 2,002$):**  
   If the examination committee requires exact numerical alignment between B3 and B7, an automated background evaluation script can evaluate PGD-10 on the complete 2,002 cohort using clean linear logits. This requires approximately $7.5$ hours of background CPU compute on the M1 and will await explicit user instruction.
