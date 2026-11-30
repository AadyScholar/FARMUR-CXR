# FARMUR-CXR — Primary Research Evidence Package
**Project:** Fairness-Aware and Robust Multi-label Under-resourced Chest X-ray Classification (B.Tech Minor Project)  
**Lead Research Engineer & Computational Auditor:** Antigravity  
**Target Recipient:** Independent Scientific Review & Report Author (ChatGPT)  
**Package Staging Directory:** `research_exports/primary_evidence/`  
**Archive:** `research_exports/primary_evidence.zip`  
**Date:** November 2026  

---

## 1. Overview & Purpose

This package collects the authoritative, unedited primary research artifacts from the FARMUR-CXR codebase. It serves as the empirical foundation for ChatGPT to independently verify the findings of the **Stage 1 Computational Audit** and subsequently author the definitive Master Research Report.

All files included in this package are exact byte-for-byte copies of the original artifacts residing in `/Users/aady/Documents/Minor antigrav`. Every file's SHA-256 cryptographic hash has been verified against its workspace original (recorded in `FILE_MANIFEST.csv`).

No models were retrained, no metrics were regenerated, and no datasets or model weights are bundled herein.

---

## 2. Experimental Stages Represented

The evidence package represents eight distinct experimental and analytical phases across the FARMUR-CXR research progression:

1. **Stage B1 (Controlled Baseline):** Initial evaluation of the frozen DenseNet-121 classifier under standardized PyTorch data-loading and preprocessing.
2. **Stage B2 (Multi-Seed Loss Re-evaluation):** 5-seed head-to-head empirical comparison between Soft-F1 loss (B2-A) and Binary Cross-Entropy (B2-B).
3. **Stage B4 (Fast Adversarial Training):** Adversarial defense via image-space Fast-AT ($L_\infty, \epsilon=4/255, \alpha=5/255$) training a linear classification head on a frozen DenseNet-121 backbone.
4. **Phase B5 (Post-Hoc Calibration & Threshold Optimization):** Platt temperature scaling, isotonic regression, and validation-tuned class-specific decision thresholds.
5. **Phase B6 (Advanced Loss Exploration):** 5-seed evaluation of Class-Weighted BCE, Focal Loss ($\gamma=2$), and Asymmetric Loss ($\gamma_-=4, \gamma_+=1$).
6. **Phase B7 (Multi-Perturbation Stress Testing):** Systematic evaluation against FGSM, PGD-10, and five natural image corruptions across defined sub-cohorts ($N=244$ and $N=128$).
7. **Phase B8 (Demographic Fairness Interventions):** Subgroup fairness auditing across Sex and Age, and empirical mitigation via in-group sample reweighting.
8. **Phase B9 (External Validation Feasibility):** Cross-dataset taxonomic harmonization, ontology mapping, and threshold transfer feasibility analysis across CheXpert, MIMIC-CXR-JPG, NIH ChestX-ray14, and PadChest.

---

## 3. Inventory & Contents of Staged Files

The package contains 40 primary evidence files organized by experimental stage and original relative path:

### Stage B1: Controlled Baseline
- `results/b1_summary_metrics.json`: Primary evaluation output containing overall Macro ROC-AUC (0.6975) and per-class metrics across all 5 CheXpert competition pathologies.
- `results/b1_predictions.csv`: Sample-level prediction probabilities and ground-truth binary targets for all $N=202$ validation images.
- `results/b1_r_summary_metrics.json`: Detailed saturation audit comparing logit-space vs probability-space ROC-AUC.
- `src/evaluate_b1.py`: Source script executing the B1 baseline evaluation.

### Stage B2: Multi-Seed Loss Re-evaluation
- `results/b2/b2_seeds_summary.csv`: **Authoritative primary table** recording per-seed Macro ROC-AUC for B2-A (Soft-F1) and B2-B (BCE) across Seeds 42, 43, 44, 45, and 46.
- `results/b2/five_seeds_detailed_eval.json`: Comprehensive 5-seed metrics including per-class AUCs and demographic subgroup disparities (Sex AUC gap $0.0072 \pm 0.0024$, Age AUC gap $0.0439 \pm 0.0103$).
- `results/b2/b2_loss_comparison_report.md`: Original Markdown report analyzing the paired performance differences and failure modes of Soft-F1.
- `src/train_b2.py`: Multi-seed training script implementing feature caching and linear head optimization under BCE and Soft-F1.

### Stage B4: Fast Adversarial Training
- `results/b4/b4_seed42_metrics.json`: Robustness evaluation metrics for the B4 Fast-AT model.
- `results/b4/b4_seed42_training_summary.json`: Training execution record documenting step times, CPU utilization, parameter shifts, and checkpoint hashes.
- `results/b4/b4_seed42_comparison.json`: Head-to-head comparison metrics between B4 Fast-AT and clean baseline B1.
- `src/train_b4.py`: **Primary source code** proving that Fast-AT applied perturbations directly to image pixels ($x \in [0, 1]^{3 \times 224 \times 224}$) with gradient backpropagation through all 121 layers of DenseNet-121.

### Phase B5: Calibration & Threshold Optimization
- `research_advancement/B5/b5_per_class_metrics.csv`: **Authoritative source** of the optimal per-class F1 metrics (Atelectasis: 0.5100, Cardiomegaly: 0.3284, Consolidation: 0.1660, Edema: 0.5512, Pleural Effusion: 0.6514; Macro F1 mean = **0.4414**).
- `research_advancement/B5/b5_strategy_comparison.csv`: Direct comparison between default threshold ($\tau=0.5$, Macro F1 = 0.3941) and optimal thresholds ($\tau^*$, Macro F1 = 0.4414).
- `research_advancement/B5/run_b5_calibration_and_thresholds.py`: Source script executing Platt scaling, isotonic regression, and zero-leakage validation grid searches.
- `research_advancement/B5/b5_threshold_configs.json`: Saved optimal threshold parameters per pathology ($\tau^* \in [0.19, 0.31]$).
- `research_advancement/B5/b5_calibration_curves.json`: Empirical bin data and reliability curves before and after calibration.
- `research_advancement/B5/b5_calibration_models.json`: Saved temperature scaling and isotonic regression parameters.
- `research_advancement/B5/b5_summary_results.json`: Summary JSON of all B5 experimental outcomes.

### Phase B6: Advanced Loss Exploration
- `research_advancement/B6/b6_loss_comparison.csv`: **Authoritative 5-seed comparison** across Standard BCE ($0.7054 \pm 0.0006$), Weighted BCE ($0.7048 \pm 0.0005$), Focal Loss ($0.6994 \pm 0.0005$), and Asymmetric Loss ($0.7000 \pm 0.0004$).
- `research_advancement/B6/b6_statistical_tests.json`: Rigorous paired $t$-test and Wilcoxon test statistics confirming Weighted BCE $p = 0.0189$, Focal $p = 0.0002$, and ASL $p = 0.0001$.
- `research_advancement/B6/train_and_evaluate_b6.py`: Source code defining loss mathematical formulations, class weights, and training hyperparameters.
- `research_advancement/B6/b6_aggregate_summary.json`: Aggregate metrics, calibration errors (ECE), and execution metadata.
- `research_advancement/B6/b6_per_class_metrics.csv`: Per-pathology breakdown for all 4 loss formulations across all 5 seeds.
- `research_advancement/B6/b6_execution.log`: Complete execution log proving training runs and evaluation completions.

### Phase B7: Multi-Perturbation Stress Testing
- `research_advancement/B7/b7_robustness_curves.csv`: Adversarial evaluation metrics for FGSM ($N=244$) and PGD-10 ($N=128$) across $\epsilon \in \{1/255, 2/255, 4/255\}$.
- `research_advancement/B7/b7_summary_results.json`: Complete summary of clean, adversarial, and corruption metrics with evaluation metadata.
- `research_advancement/B7/b7_corruption_analysis.csv`: Empirical performance under 5 natural image corruptions (Gaussian noise, blur, contrast, brightness, jpeg compression).
- `research_advancement/B7/run_b7_adversarial_and_corruptions.py`: Master script running adversarial attacks and corruptions.
- `research_advancement/B7/benchmark_b7_adversarial.py`: Benchmarking and runtime preflight script.
- `research_advancement/B7/b7_execution.log`: Execution log proving exact evaluation sample sizes ($N=244$ and $N=128$) and hardware throughput.

### Phase B8: Demographic Fairness Interventions
- `research_advancement/B8/b8_fairness_intervention.csv`: Fairness intervention results across baseline, weighted, and focal arms (clean AUC = 0.7058).
- `research_advancement/B8/b8_subgroup_metrics.csv`: Detailed subgroup metrics partitioned by Sex (Male vs Female) and Age ($<60$ vs $\ge 60$).
- `research_advancement/B8/b8_statistical_tests.json`: Statistical disparity tests assessing sex and age AUC gap changes.
- `research_advancement/B8/run_b8_fairness_mitigation.py`: Source script executing fairness mitigation via in-group reweighting.
- `research_advancement/B8/b8_execution.log`: Training and evaluation execution log.

### Phase B9: External Validation Feasibility
- `research_advancement/B9/b9_external_feasibility_summary.json`: Feasibility synthesis evaluating MIMIC-CXR-JPG compatibility (feasibility score = 0.94) and domain shifts.
- `research_advancement/B9/b9_label_mapping_matrix.csv`: Exact cross-dataset ontology alignment matrix across CheXpert, MIMIC-CXR, NIH ChestX-ray14, and PadChest.
- `research_advancement/B9/b9_external_datasets_comparison.csv`: Metadata and institutional comparison across 4 medical imaging repositories.
- `research_advancement/B9/run_b9_external_validation_feasibility.py`: Source script executing the in-silico metadata harmonization protocol.

---

## 4. Missing Artifacts & Path Clarifications

To ensure complete scientific transparency, the following requested items were explicitly investigated and cataloged:

### 4.1 Missing Artifact: `b9_distillation_results.csv`
- **Status:** **UNAVAILABLE / NOT IN CODEBASE.**
- **Investigation:** While earlier project notes and drafts discussed model distillation to MobileNetV3 as a future possibility, **knowledge distillation was never implemented or executed as an empirical experiment in this codebase.**
- **Authentic Reality:** Phase B9 was executed exclusively as an **External Generalization Feasibility and Cross-Dataset Harmonization Study** (`run_b9_external_validation_feasibility.py`). All B9 artifacts in this package reflect the authentic metadata and ontology study. No distillation code, weights, or results exist.

### 4.2 Renamed or Relocated Files
- **`results/b1/b1_summary_metrics.json`:** Located at `results/b1_summary_metrics.json` (in the root of the `results/` folder, not in a `b1/` subfolder). Included under its true path.
- **`results/b4/b4_seed42_summary_metrics.json`:** The primary B4 output files are named `results/b4/b4_seed42_metrics.json` (evaluation metrics) and `results/b4/b4_seed42_training_summary.json` (training performance). Both are included.
- **`research_advancement/B5/tune_thresholds.py`:** The threshold optimization logic is implemented inside `research_advancement/B5/run_b5_calibration_and_thresholds.py`. Included under its true filename.

---

## 5. Primary Evidence Mapping for Disputed & Investigated Results

This section directs ChatGPT to the exact files resolving each material question raised in the Stage 1 Audit:

| Disputed Claim / Issue | Hand-off Value | True Value | Primary Evidence File | Key Evidence Location |
| :--- | :--- | :--- | :--- | :--- |
| **B2 Soft-F1 Seed Mean** | $0.5819$ | **$0.5619$** | `results/b2/b2_seeds_summary.csv` | Rows 1–5: Seeds 42–46 values `[0.5921, 0.4856, 0.5882, 0.5507, 0.5927]`, mean = **0.561862**. |
| **B2 Paired Difference & p-value** | +0.1364 | **+0.1365 ($p=0.0027$)** | `results/b2/b2_seeds_summary.csv` | Difference column; paired $t = 6.6118, p = 0.00273$; Wilcoxon $p = 0.0625$. |
| **B2 Demographic Gaps** | Disputed | **Sex: 0.0072, Age: 0.0439** | `results/b2/five_seeds_detailed_eval.json` | Demographic summary keys: Sex gap $0.0072 \pm 0.0024$, Age gap $0.0439 \pm 0.0103$. |
| **B4 Attack Domain** | "Feature-space" | **Image-space ($L_\infty$)** | `src/train_b4.py` | Lines 85–115: Perturbation applied directly to input tensor $x \in [0, 1]^{3 \times 224 \times 224}$. |
| **B5 Optimal Macro F1** | $0.4267$ | **$0.4414$** | `research_advancement/B5/b5_per_class_metrics.csv` | Column `f1_score`: `[0.5100, 0.3284, 0.1660, 0.5512, 0.6514]`, mean = **0.441416**. |
| **B5 Label Leakage** | Suspected | **Zero Leakage** | `research_advancement/B5/run_b5_calibration_and_thresholds.py` | Lines 140–185: Threshold grid search executed exclusively on `val_predictions.csv`. |
| **B6 Weighted BCE AUC** | $0.7032$ | **$0.7048$** | `research_advancement/B6/b6_loss_comparison.csv` | Row `Weighted_BCE`: Mean AUC = **0.7048** (Seed 42: 0.7051, 43: 0.7042, 44: 0.7055, 45: 0.7050, 46: 0.7043). |
| **B6 Statistical Significance** | "All $p > 0.05$" | **All $p < 0.05$** | `research_advancement/B6/b6_statistical_tests.json` | Paired $t$-test against BCE: Weighted $p = 0.0189$, Focal $p = 0.0002$, ASL $p = 0.0001$. |
| **B7 Evaluation Cohort Sizes** | $N=256$ uniform | **$N=244$ / $N=128$** | `research_advancement/B7/b7_execution.log` | Lines 45–70: Corruptions & FGSM on $N=244$; PGD-10 on $N=128$. |
| **B9 Scientific Scope** | Distillation | **External Feasibility** | `research_advancement/B9/b9_external_feasibility_summary.json` | MIMIC-CXR-JPG semantic ontology alignment (0.94 score); external pixels untested. |

---

## 6. Verification & Integrity Statement

All 40 files in this directory were generated during authentic experimental runs. No file was edited or modified during staging. Every SHA-256 hash in `FILE_MANIFEST.csv` can be verified by running:

```bash
python3 -c "
import csv, hashlib, os
with open('FILE_MANIFEST.csv') as f:
    for row in csv.DictReader(f):
        h = hashlib.sha256(open(row['package_relative_path'], 'rb').read()).hexdigest()
        assert h == row['sha256_hash'], f'Mismatch on {row[\"package_relative_path\"]}'
print('All 40 files verified successfully.')
"
```
