# FARMUR-CXR — Stage 3B: Academic Author Handoff to ChatGPT

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3B (Multi-Step PGD-Based Adversarial Training Pilot — Model E, Seed 42)
**Computational Engineer & Auditor:** Antigravity
**Academic Report Author:** ChatGPT
**Export Archive:** `research_exports/stage_3b_pgd_training.zip`

---

## 1. Key Experimental Storyline for the Master Research Report

Stage 3B forms a clean, rigorous progression building directly on Stage 2C and Stage 3A-P0:
- **Stage 2C:** Head-only Fast-AT with frozen DenseNet-121 preserved clean AUC (`~0.705`) but failed against PGD-10 (`~0.045` on Seed 42 / `~0.007` earlier B3 metric).
- **Stage 3A-P0:** Unfreezing 4 DenseBlock 4 Conv2D layers (`328,709` params, `121` BN layers frozen) with repaired linear-logit architecture avoided the double-sigmoid bug and preserved clean AUC (`0.7023–0.7059`), yet 1-step Fast-AT (Model D) still collapsed under PGD-10 (`0.0296`).
- **Stage 3B (This Experiment):** Held the exact same repaired architecture, B2-B Seed 42 initialization, two-rate RMSprop (`1e-4 / 1e-5`), 50/50 mixed BCE objective, and 2-epoch (`400`-step) budget fixed, changing **only** the adversary from 1-step Fast-AT ($\alpha=5/255$) to **5-step iterative PGD** ($\epsilon=4/255, \alpha=2/255$, uniform random init).

### Bottom-Line Outcome (Honest Negative Result)
1. **Training Completed Without Technical Failure:** `70.66 min` training steps (`78.52 min` wall time), finite gradients, invariant frozen/BN layers (`0.0`), healthy GAP variance (`0.1529` at step 100), and predeclared dev-only selection of **Step 100** (`dev_clean_roc_auc = 0.7023`, `dev_pgd10_roc_auc = 0.0194`).
2. **No Robustness Gain From Multi-Step PGD-5:** Under matched full-precision evaluations on $N=500$, **Model E** yielded **FGSM ROC-AUC = `0.043714`** and **PGD-10 ROC-AUC = `0.023296`** (`PGD-10 F1_devopt = 0.000000`, BCE loss `0.4561 -> 4.8918`), statistically worse under PGD-10 than both **Model D** (`-0.006262`, 95% CI `[-0.0104, -0.0027]`, Phipson-Smyth `p < 0.0020`, `0/1,000` crossed 0) and **Model C** (`-0.024101`, 95% CI `[-0.0295, -0.0188]`, `p < 0.0020`).
3. **Clean Generalization:** Model E retained Core Test clean ROC-AUC (`0.702854`, indistinguishable from Model D `0.702323`, `p = 0.7952`), while CheXpert Expert Validation ROC-AUC dropped modestly to `0.764160` (vs. Model C `0.779341`, `p = 0.0100`; Model D `0.774024`, `p = 0.0220`).
4. **Why This Negative Result Is Scientifically Valuable:** Even replacing single-step Fast-AT with a 5-step PGD adversary fails when 95.3% of the convolutional backbone (`conv1..conv5_block14`) and all 121 BatchNorm layers remain frozen under a short (`400`-step, `1e-5` backbone LR) 50/50 mixed-loss fine-tuning schedule. Notice also that Model E is a mixed-loss PGD experiment rather than canonical 100%-adversarial Madry PGD-AT or TRADES.
5. **Statistical Caveats & Replication Decision:** All p-values use Phipson-Smyth `+1` correction (`min(1, 2*(k+1)/1001)`, never `p = 0.000`). Patient-clustered bootstrap intervals reflect patient sampling variability on Seed 42, not training-seed variance. Five-seed replication of this unviable configuration (`~79 min/seed`) is **not justified**.

---

## 2. Deliverable Inventory (`research_improvements/stage_3b/`)

| Deliverable | Description |
| :--- | :--- |
| `STAGE_3B_SUMMARY.md` | Concise executive summary of design, selection, 5-model results, and decision |
| `EXPERIMENT_PROTOCOL.md` | Predeclared Seed 42 protocol, PGD-5 hyperparameters, and dev selection rule |
| `ARCHITECTURE_VALIDATION.csv` | 7/7 preflight checks + 20-batch PGD-5 throughput benchmark (`9.672 s/batch`) |
| `TRAINING_RESULTS.csv` | Matched training comparison for Models C, D, and E |
| `DEVELOPMENT_DIAGNOSTICS.csv` | Step `0..400` dev clean/PGD-10 AUC, loss, grad norms, GAP var, saturation |
| `CLEAN_EVALUATION.csv` | Full-precision Core Test ($N=2,002$) & Expert Val ($N=202$) metrics + 95% CIs |
| `ADVERSARIAL_EVALUATION.csv` | Full-precision Subset ($N=500$) Clean, FGSM, PGD-10 loss, AUC, F1, flips |
| `PER_CLASS_RESULTS.csv` | Full-precision per-pathology metrics across Core Test, Expert Val, Subset A–E |
| `SUBGROUP_RESULTS.csv` | Full-precision Sex (`Male`/`Female`) & Age (`<40..>75`) subgroup AUCs |
| `PAIRED_STATISTICAL_RESULTS.csv` | 1,000-resample patient bootstrap CIs + Phipson-Smyth p-values (all 7 pairs) |
| `TRAINING_STABILITY_ANALYSIS.md` | Step-by-step gradient, GAP variance, logit scale & checkpoint selection analysis |
| `COMPARISON_AND_INTERPRETATION.md` | Scientific analysis of `E vs D`, `E vs C`, subgroups, and architectural failure |
| `CHATGPT_HANDOFF.md` | This academic briefing |
| `figures/` | 4 300-DPI PNGs (`fig1`–`fig4`) |
| `manifests/` | Training logs, dev thresholds JSON, and **unrounded full-precision** prediction manifests (`clean_test_predictions_stage3b.csv`, `clean_expert_predictions_stage3b.csv`, `adversarial_subset_predictions_stage3b.csv`) |
| `scripts/` | `preflight_stage_3b.py`, `train_model_e.py`, `evaluate_clean_stage_3b.py`, `evaluate_adversarial_stage_3b.py`, `generate_stage_3b_figures.py` |
