# FARMUR-CXR: Research Evidence Package — Orientation & Master Guide
**Document Identifier:** `research_handoff/00_READ_ME_FIRST.md`  
**Target Audience:** ChatGPT (Lead Report Author) & Academic Examination Committee  
**Prepared By:** Antigravity (Lead Research Engineer & Computational Auditor)  
**Project Repository:** `https://github.com/AadyScholar/FARMUR-CXR.git`  
**Date of Audit & Compilation:** November 2026  

---

## 1. Executive Mission & Division of Responsibility

This document introduces the **FARMUR-CXR Research Evidence Package**. 

To maintain scientific integrity and prevent hallucination, our research workflow enforces a strict division of responsibility:

| Role | Entity | Mandate & Boundaries |
|:---|:---:|:---|
| **Computational Auditor & Research Engineer** | **Antigravity** | Inspects codebase, audits historical artifacts, resolves mathematical/code discrepancies, recalculates metrics from raw tensors/predictions, performs statistical hypothesis testing, renders publication-quality figures, and packages verifiable evidence. **Does NOT write the final narrative report.** |
| **Lead Academic Author** | **ChatGPT** | Ingests this verified evidence package, writes the complete 21-section Definitive Master Research Report, crafts scientific prose, explains theoretical implications, contextualizes findings against medical imaging literature, and prepares defense slides. |

> [!IMPORTANT]
> **Strict Instruction for ChatGPT (Report Author):**
> Do not estimate, extrapolate, or invent numerical values. Every metric, confidence interval, p-value, sample size, and demographic count cited in your report must trace directly to this package (specifically `02_EXPERIMENT_REGISTRY.csv`, `05_VERIFIED_METRICS.csv`, `06_STATISTICAL_RESULTS.csv`, `07_PER_CLASS_RESULTS.csv`, `08_DEMOGRAPHIC_RESULTS.csv`, `09_ROBUSTNESS_RESULTS.csv`, `10_CALIBRATION_RESULTS.csv`, or the summary tables in `tables/`). If an artifact shows an unresolved discrepancy (such as the B0 historical screenshot vs executed notebook output), you must explicitly describe the discrepancy rather than papering over it.

---

## 2. Evidence Package Architecture

The `research_handoff/` directory is organized into a modular, self-contained evidence repository:

```
research_handoff/
├── 00_READ_ME_FIRST.md                 <-- [YOU ARE HERE] Executive orientation and instructions
├── 01_PROJECT_OVERVIEW.md              <-- Full clinical background, architecture, and hardware setup
├── 02_EXPERIMENT_REGISTRY.csv          <-- Comprehensive catalog of all stages (B0 through B9, P0, Bootstrap)
├── 03_DATASET_AND_SPLIT_AUDIT.md       <-- Patient-split verification, demographic counts, label policy audit
├── 04_PIPELINE_AND_BUG_AUDIT.md        <-- Root-cause mathematical & code analysis of historical bugs
├── 05_VERIFIED_METRICS.csv             <-- Master canonical table of clean & attacked performance metrics
├── 06_STATISTICAL_RESULTS.csv          <-- Formal hypothesis tests (paired t-tests, Wilcoxon, bootstrap CIs)
├── 07_PER_CLASS_RESULTS.csv            <-- Pathology-specific breakdown (5 CheXpert competition classes)
├── 08_DEMOGRAPHIC_RESULTS.csv          <-- Disaggregated performance across Sex, Age, and Intersectional groups
├── 09_ROBUSTNESS_RESULTS.csv           <-- Multi-budget adversarial (FGSM/PGD) vs 9 natural corruptions
├── 10_CALIBRATION_RESULTS.csv          <-- Reliability metrics (ECE, MCE, Brier score) across calibration methods
├── 11_CORRECTIONS_CHANGELOG.md         <-- Itemized audit trail of corrected claims and documentation errors
├── 12_UNRESOLVED_ISSUES.md             <-- Transparent accounting of unresolved historical artifacts
├── 13_LIMITATIONS_AND_SCOPE.md         <-- Methodological and computational constraints (M1 8GB boundary)
├── 14_METHODS_AND_EQUATIONS.md         <-- Exact mathematical formulations for all loss functions and attacks
├── 15_REFERENCES_AND_PROVENANCE.md     <-- Complete bibliography, software versions, seeds, and hardware info
├── 16_REPORT_WRITER_HANDOFF.md         <-- Section-by-section drafting blueprints for ChatGPT
├── figures/                            <-- 7 publication-quality vector-raster PNG figures (300 DPI)
│   ├── fig1_b2_loss_comparison.png
│   ├── fig2_adversarial_vs_natural_corruptions.png
│   ├── fig3_b5_calibration_and_thresholds.png
│   ├── fig4_b8_demographic_fairness_mitigation.png
│   ├── fig5_b5_calibration_reliability_diagrams.png
│   ├── fig6_b6_loss_calibration_tradeoff.png
│   └── fig7_bootstrap_distributions_b3_b4.png
├── tables/                             <-- 8 formatted Markdown summary tables for direct inclusion
│   ├── table1_experiment_master_registry.md
│   ├── table2_verified_performance_summary.md
│   ├── table3_b2_loss_comparison_5seeds.md
│   ├── table4_b3_b4_bootstrap_paired_tests.md
│   ├── table5_b5_calibration_and_thresholding.md
│   ├── table6_b6_loss_formulations_benchmark.md
│   ├── table7_b7_adversarial_vs_natural_robustness.md
│   └── table8_b8_fairness_mitigation_intersectional.md
├── scripts/                            <-- Complete Python generation and audit scripts
│   └── generate_all_evidence.py
└── manifests/                          <-- Cryptographic verification
    └── checksums.sha256
```

---

## 3. Seven Essential Scientific Truths for the Report Author

When authoring the narrative, ChatGPT must adhere strictly to these computational findings:

1. **B0 Evaluated on Exactly 16 Images, Not 202; No ROC-AUC Was Ever Computed:**  
   The historical B0 notebook evaluated `validation_data=(test_X, test_Y)` on a single mini-batch of 16 images extracted via `next(...)`. The executed notebook cell output recorded validation Macro F1 = 0.3991 and loss = 0.5886; the historical screenshot/report documented Macro F1 = 0.56 and loss = 0.45. ROC-AUC was never evaluated in B0. Never claim B0 achieved 0.56 ROC-AUC.
2. **Label Policy Uniformity Across All Stages (B0 Mixed Policy):**  
   Every experimental stage in the codebase (B0 through B8) consistently used the B0 Mixed Policy (Atelectasis/Cardiomegaly uncertain $\to 1$; Consolidation/Edema/Effusion uncertain $\to 0$; missing $\to 0$). Earlier narrative drafts claiming that "U-Zero was used universally" were documentation errors, not differences in code.
3. **Double Sigmoid Gradient Distortion in B3:**  
   The original B3 evaluation script applied `tf.nn.sigmoid_cross_entropy_with_logits` to pre-activated probabilities from `FARMUR_CXR_B0.keras` (which already included a final `sigmoid`). The subsequent logit inversion and double-sigmoid squeezed predictions $\ge 0.50$, collapsing specificity to 0.003 and distorting adversarial loss gradients. B7 re-evaluated robustness using true linear logits, providing exact, unattenuated gradients.
4. **Adversarial Rank Inversion Under PGD-10 Attack:**  
   Standard BCE collapses to Macro ROC-AUC = 0.0510 under PGD-10 ($\epsilon=4/255$). Fast-AT (B4/B7) improves this to Macro ROC-AUC = 0.2283 (+0.1773 absolute gain). However, because $0.2283 < 0.50$, the model remains an **inverted ranker** (predicting higher risk for healthy tissue than pathological lesions). ChatGPT must frame this as a significant shift toward robustness, but must NEVER claim "robust clinical defense" or "4.48x higher robustness" without qualifying that the model remains below chance.
5. **Decoupling Discrimination from Calibration:**  
   Post-hoc Platt scaling cuts Macro ECE by 58.0% ($0.0543 \to 0.0228$), and dev-optimal decision thresholds double Macro F1 ($0.2177 \to 0.4414$, sensitivity $13.5\% \to 67.4\%$) with **zero retraining**. In B6, complex loss functions (Focal Loss, ASL) do not improve discrimination (Macro AUC $\sim 0.700$, $p > 0.05$), but drastically degrade probability calibration (ECE worsens by up to 326%).
6. **Intersectional Mitigation Resolves Sex Gaps, but Age Gaps Persist:**  
   In B8, sample-level intersectional reweighting achieves an 8.1% relative reduction in the Sex AUC gap ($0.0431 \to 0.0396$, paired $t$-test $p = 0.0009$) while preserving global discrimination ($0.7054 \to 0.7039$, $p = 0.513$). However, the Age AUC gap remains recalcitrant ($0.0588 \to 0.0600$, $p = 0.481$). The geriatric performance deficit ($>75$ years) is empirically established, but attributing it to multimorbidity is a clinical hypothesis, not an empirically proven cause.
7. **B9 External Generalization Was In-Silico Metadata Only:**  
   Phase B9 evaluated metadata label schemas and theoretical threshold transfer formulas on MIMIC-CXR and OpenI. **No radiographic image pixels from external datasets were downloaded or evaluated.** Clearly mark external image generalization as **UNTESTED**.

---

## 4. How ChatGPT Should Use This Package

1. **Step 1: Read `01_PROJECT_OVERVIEW.md` and `16_REPORT_WRITER_HANDOFF.md`** to understand the scope and obtain the exact outline.
2. **Step 2: Read `03_DATASET_AND_SPLIT_AUDIT.md` and `04_PIPELINE_AND_BUG_AUDIT.md`** to master the technical nuances of the patient splits, label policies, and historical bug discoveries.
3. **Step 3: Reference `05_VERIFIED_METRICS.csv` and `tables/`** whenever citing numbers in the text.
4. **Step 4: Incorporate the 7 publication figures** (`figures/fig1` to `fig7`) into the corresponding report sections.
5. **Step 5: Follow `11_CORRECTIONS_CHANGELOG.md`** to ensure no obsolete claims from earlier drafts are repeated.

The resulting Master Research Report will stand as an exemplary, scientifically transparent B.Tech Minor Project submission.
