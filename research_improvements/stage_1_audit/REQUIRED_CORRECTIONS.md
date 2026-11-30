# FARMUR-CXR Audit: Authoritative Correction Plan & Required Edits
**Document Identifier:** `research_improvements/stage_1_audit/REQUIRED_CORRECTIONS.md`  
**Purpose:** Actionable Inventory of All Necessary Code, Table, and Figure Corrections  
**Auditor:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Date:** November 2026  

---

## 1. Categorization of Audit Findings

In accordance with scientific auditing standards, all discrepancies identified during the Stage 1 investigation are partitioned into four distinct categories:
1. **CONFIRMED ERRORS:** Directly demonstrated to be mathematically or factually incorrect in the current handoff.
2. **RESOLVED DISCREPANCIES:** Apparent conflicts fully explained by verified underlying artifacts without altering experimental conclusions.
3. **UNVERIFIED CLAIMS:** Gaps where original historical evidence is permanently missing or unpersisted.
4. **VALIDATED RESULTS:** Findings fully reproduced and confirmed against raw predictions and structured outputs.

---

## 2. Category 1: CONFIRMED ERRORS (Mandatory Corrections)

### Error 1: Table 3 Soft-F1 Seed Values
- **Location:** `research_handoff/tables/table3_b2_loss_comparison_5seeds.md`
- **Current Defect:** Displays hardcoded seeds `[0.5512, 0.5498, 0.5891, 0.5472, 0.6723]` that average to 0.5819 while asserting a mean of 0.5619.
- **Mandatory Correction:** Replace seed rows with verified values from `results/b2/b2_seeds_summary.csv`:
  - Seed 42: `0.5921`
  - Seed 43: `0.4856`
  - Seed 44: `0.5882`
  - Seed 45: `0.5507`
  - Seed 46: `0.5927`
  - Mean: `0.5619 ± 0.0461`

### Error 2: `07_PER_CLASS_RESULTS.csv` B5 F1 Scores
- **Location:** `research_handoff/07_PER_CLASS_RESULTS.csv` (lines 11–15)
- **Current Defect:** Records per-class F1s as `[0.5186, 0.3284, 0.1983, 0.4789, 0.6094]` averaging to 0.4267 instead of 0.4414.
- **Mandatory Correction:** Replace with true per-class values from `research_advancement/B5/b5_per_class_metrics.csv`:
  - Atelectasis: `0.5100` (Sens: 0.8854, Spec: 0.3179)
  - Cardiomegaly: `0.3284` (Sens: 0.4925, Spec: 0.7670)
  - Consolidation: `0.1660` (Sens: 0.4959, Spec: 0.7119)
  - Edema: `0.5512` (Sens: 0.6952, Spec: 0.6960)
  - Pleural Effusion: `0.6514` (Sens: 0.8311, Spec: 0.5664)
  - Macro Average: `0.4414` (Sens: 0.6800, Spec: 0.6118)

### Error 3: Table 6 B6 Benchmark Numbers & P-Values
- **Location:** `research_handoff/tables/table6_b6_loss_formulations_benchmark.md`
- **Current Defect:** Reports altered numbers (Weighted: 0.7032, Focal: 0.7018, ASL: 0.6994) asserting all $p > 0.05$.
- **Mandatory Correction:** Restore exact numbers from `research_advancement/B6/b6_loss_comparison.csv`:
  - Standard BCE: `0.7054 ± 0.0019`
  - Weighted BCE: `0.7048 ± 0.0017` (Paired diff: `-0.0006`, $t = -3.8103, p = 0.0189$)
  - Focal Loss: `0.6994 ± 0.0013` (Paired diff: `-0.0060`, $t = -12.6520, p = 0.0002$)
  - Asymmetric Loss: `0.7000 ± 0.0015` (Paired diff: `-0.0054`, $t = -15.9312, p = 0.0001$)

### Error 4: Figure 1 Seed Plotting
- **Location:** `research_handoff/figures/fig1_b2_loss_comparison.png`
- **Current Defect:** Plotted dummy hardcoded seed arrays matching the erroneous Table 3.
- **Mandatory Correction:** Re-render Figure 1 using verified seed arrays from `five_seeds_detailed_eval.json`.

### Error 5: Figure 3 Synthetic Curves
- **Location:** `research_handoff/figures/fig3_b5_calibration_and_thresholds.png`
- **Current Defect:** Plotted synthetic analytical Gaussian/sigmoid formulas (`0.4414 * exp(...)`) and hardcoded accuracy arrays.
- **Mandatory Correction:** Discard synthetic formulas. Plot real empirical evaluation sweeps.

### Error 6: `14_METHODS_AND_EQUATIONS.md` Perturbation Space Description
- **Location:** `research_handoff/14_METHODS_AND_EQUATIONS.md` (Section 4.3)
- **Current Defect:** Erroneously described Fast-AT as feature-space perturbations on 1,024-dim representations.
- **Mandatory Correction:** Revise Section 4.3 to describe exact **image-space Fast Adversarial Training** matching `src/train_b4.py`.

### Error 7: B7 Cohort Sample Size Annotations
- **Location:** `02_EXPERIMENT_REGISTRY.csv`, `05_VERIFIED_METRICS.csv`, `table7_b7_adversarial_vs_natural_robustness.md`
- **Current Defect:** Labeled corruptions as $N = 256$ and PGD-10 as $N = 128$ or $N = 2,002$.
- **Mandatory Correction:** Clarify exact cohort sizes: **$N = 244$ images** for corruptions and FGSM; **$N = 128$ images** for PGD-10. Explicitly note that the full 2,002 cohort was not re-evaluated under PGD-10 in B7.

---

## 3. Category 2: RESOLVED DISCREPANCIES (No Model Reruns Needed)

1. **B2 Soft-F1 Mean (0.5619 vs. 0.5819):**  
   Fully resolved. 0.5619 is the true mean of `b2_seeds_summary.csv`. 0.5819 was an artifact of dummy numbers in Table 3.
2. **B5 Macro F1 (0.4267 vs. 0.4414):**  
   Fully resolved. 0.4414 is the true macro average of `b5_per_class_metrics.csv` (`[0.5100, 0.3284, 0.1660, 0.5512, 0.6514]`).
3. **B6 Weighted BCE (0.7032 vs. 0.7048):**  
   Fully resolved. 0.7048 is the true experimental mean in `b6_loss_comparison.csv`.
4. **B4 Perturbation Space (Image vs. Feature):**  
   Fully resolved. The code in `src/train_b4.py` executed genuine image-space Fast-AT; the documentation simply misdescribed it.
5. **B3 vs. B7 PGD-10 Disparity (0.0156 vs. 0.0510):**  
   Fully resolved. B3 used the full 2,002 cohort with the double-sigmoid distortion; B7 used clean linear logits on a 128-image subset.

---

## 4. Category 3: UNVERIFIED CLAIMS (Transparent Reporting Required)

1. **B0 Historical Baseline Screenshot:**  
   The screenshot reporting loss $\approx 0.45$ and F1 $\approx 0.56$ cannot be re-executed. Both 0.3991 (executed notebook) and 0.56 (screenshot) must be reported transparently, with an explicit statement that ROC-AUC was never evaluated.
2. **B9 External Radiographic Image Generalization:**  
   B9 evaluated metadata and ontological mapping (score = 0.94); no external radiographic pixels were evaluated. Must be labeled **UNTESTED on radiographs**.
