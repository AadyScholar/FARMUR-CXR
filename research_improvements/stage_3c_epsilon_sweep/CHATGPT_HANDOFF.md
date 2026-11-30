# FARMUR-CXR Stage 3C — ChatGPT Authoritative Handoff Manifest

> **Mandatory Scope Disclaimer (Include Verbatim in Report):**
> *"Stage 3A-P0, Stage 3B and Stage 3C were conducted using Seed 42 only. Their results are exploratory fixed-checkpoint comparisons, not multi-seed evidence. Earlier five-seed frozen-backbone experiments are separate."*

---

## 1. Verification Status & Provenance

- **No Retraining / Immutable Historical Archive:** Stage 3C reused existing verified Seed 42 checkpoints (`ModelA`–`ModelE`) without modification. All Stage 2B, 2C, 2E, 3A, 3A-P0, and 3B files remain untouched.
- **Non-Bypassable Validation Gate (`MODEL_CONTRACT_AUDIT.csv`):** `11 / 11 PASS` (`NEG-01` through `NEG-06` rejected all defective sigmoid/logits/layer-freezing configurations; `POS-ModelA` through `POS-ModelE` passed all structural, gradient, 121-frozen-BN `delta = 0.0`, reload identity `0.0`, and Stage 2B/2E manifest parity checks).
- **Preflight Gate (`STAGE3C_PREFLIGHT_CHECKS.csv`):** `10 / 10 PASS` (16-image Stage 3B parity `max_diff = 0.0`, bounds/ascent across $\epsilon \in \{1/255, 2/255, 4/255\}$, 5-batch M1 timing benchmark projecting `126.14 min`).
- **Full-500 Stage 3B Parity Audit (`manifests/stage3b_parity_audit.json`):** `all_passed = true` (`max_logit_diff = 0.0` and `max_prob_diff = 0.0` across all 500 images, all 5 models, for $\epsilon = 0$ CLEAN and $\epsilon = 4/255$ FGSM & PGD-10).
- **Conditional PGD-20 Gate (`manifests/confirmatory_pgd20_gate.json`):** `NOT_TRIGGERED` (`ModelE - ModelC` PGD-10 ROC-AUC was `-0.031049` at $\epsilon = 1/255$ and `-0.027650` at $\epsilon = 2/255$, both `< +0.01`).

---

## 2. Statistical Methodology Notes

1. All Stage 3C metrics and inference arrays use unrounded `float64` precision stored in `manifests/epsilon_sweep_predictions_stage3c.csv` (`500` images, `166` patient clusters, `362` columns).
2. **Patient-Clustered Paired Bootstrap (`B = 1,000`):** Exact percentile 95% confidence intervals (`boot_ci_95_lower`, `boot_ci_95_upper`) and standard deviations (`boot_sd`) computed across `1,000/1,000` valid patient-cluster resamples.
3. **Paired Patient-Cluster Randomization / Permutation Test (`B_perm = 1,999`):** Independent within-cluster swap of Model 1 and Model 0 predictions (`p = 0.5` per patient across `166` clusters), preserving intra-patient correlation and reporting exact two-sided Monte Carlo randomization $p$-values `(1 + perm_n_extreme) / 2000` (minimum possible value `0.0005`). Bootstrap sign proportions are explicitly NOT used or labeled as Phipson–Smyth permutation $p$-values.

---

## 3. Authoritative File & SHA-256 Inventory (`research_improvements/stage_3c_epsilon_sweep/`)

| File Path | Bytes | SHA-256 | Role |
| :--- | ---: | :--- | :--- |
| `EXPERIMENT_PROTOCOL.md` | 6533 | `003a9b7152f0fc757f7e63a756beea3e5a7c19eaac7cdc332cd17035935d3f1b` | Predeclared Stage 3C protocol |
| `MODEL_VALIDATION_INTEGRATION_AUDIT.md` | 6389 | `3fc43a44bd7ba1846dc6bfc262a8d9076d7224aee28720e1f7aa28cf4f24aab5` | Validation integration audit & M1 benchmark |
| `MODEL_CONTRACT_AUDIT.csv` | 5508 | `ea2d25eb7d70df3966bf0a0f66d09560c3fbc1f144879b8ab34d15b76ca0ed69` | 11/11 negative & positive contract tests |
| `STAGE3C_PREFLIGHT_CHECKS.csv` | 1848 | `192a1f69eed3c6570598afacb74e099fab6e8c7d4f42f040b1b0556cbfa154d4` | 10/10 preflight checks & throughput |
| `EPSILON_SWEEP_RESULTS.csv` | 17169 | `23b3f8184532a0f99972badac178badce957253b2e0c1968b7f6fe8051b0bcb2` | 35-row primary macro sweep table (5 models x 7 conds) |
| `EPSILON_SWEEP_PER_CLASS.csv` | 50382 | `b36a5f3c8352fcb4c704c244e97a3c6ce1249f1e1549cfaea8f09d60ffa4f313` | 175-row per-pathology breakdown |
| `EPSILON_SWEEP_SUBGROUPS.csv` | 15566 | `3546618d12f8e5c5f693e7d6b681f7bbafa57df4c454142af5ef60860fe58cfb` | Sex & Age subgroup ROC-AUC table |
| `EPSILON_SWEEP_STATISTICS.csv` | 72482 | `87b5529b9390c781b51d5a8fa9ee7d3894dbb09b4c46370098a47b76afde1eef` | 210-row paired bootstrap CIs & patient permutation tests |
| `CONFIRMATORY_PGD20_RESULTS.csv` | 422 | `45fba60dfc08c5fef3c06ffa45177dafa307ce826d06d24bc49a8c18782bf482` | Conditional PGD-20 gate outcome (`NOT_TRIGGERED`) |
| `manifests/epsilon_sweep_predictions_stage3c.csv` | 3510063 | `c4639c9c86cf40b05eaf80a632dc0b773ec8e66cf1deb30eb184c480f14f293a` | Full-precision unrounded predictions (500 x 362) |
| `manifests/stage3b_parity_audit.json` | 1797 | `384d18dc6bf9320f4139dbb3a4d864020ee206f0da460a5860d0c2dbef0e9135` | Exact 500-image parity proof vs Stage 3B |
| `manifests/confirmatory_pgd20_gate.json` | 817 | `6245fb242ca0415f441449e78919cf958f3b744084336ff5f24a3d758bc02d3a` | PGD-20 trigger deltas & status |
| `manifests/stage3c_statistics_summary.json` | 45561 | `8c3886231d2a5a97c975e67deb2d680e1551b4b159ad2aa663d86f9395dcaee3` | Single-model bootstrap 95% CIs across conditions |
| `manifests/model_contract_audit_details.json` | 15771 | `8ca551ef585d707cddcf5e4221022490611bdd133fb587332de1e7e0977394b` | Detailed contract audit payload + checkpoint SHA-256 |
| `manifests/preflight_benchmark_stage3c.json` | 1860 | `3f79733a99ba602ac68dbeb39d1ae4fa2b9d68c81c1b218c070b6ea78cbdc503` | M1 preflight resource & batch timing log |
| `figures/fig1_epsilon_robustness_curves.png` | 391563 | `eda46c07f12a7fab11d472624096b7b66ca2a794ecde1a5d7a7b220015caf534` | Macro ROC-AUC decay curves + 95% CIs |
| `figures/fig2_bce_loss_escalation.png` | 460594 | `18afa15a8f3b4c309643f2db54a8be3a6ec886a5a752fa0cba2cb8299d25fc1e` | FGSM & PGD-10 BCE loss vs $\epsilon$ |
| `figures/fig3_paired_differences_forest.png` | 599919 | `1b7665c9653abb7349e77447f8cad95f194e10d545076df66610ca5e6383ea1b` | Paired Macro ROC-AUC differences & permutation $p$ |
| `figures/fig4_per_pathology_epsilon_heatmap.png` | 380207 | `8f662c4dfc7915090b71fb62091bc230ec4fabbde29108d4acf0c9be1575016e` | Per-pathology PGD-10 ROC-AUC heatmap |

---

## 4. Authoritative Key Findings for Report Integration

1. **Structural Integrity Permanently Enforced:** Every active FARMUR-CXR training and evaluation pipeline now enforces `validate_model_contract`, `validated_bce_with_logits`, and `validated_logits_to_probs`, eliminating the historical double-sigmoid hazard while preserving exact historical Stage 2B/2E/3B parity (`0.0` drift).
2. **Threshold of Catastrophic Vulnerability Begins Below $\epsilon = 1/255$:** Reducing the white-box perturbation budget by $4\times$ (from $4/255$ down to $1/255$) fails to uncover any regime of preserved adversarial discrimination in `ModelA`–`ModelE`. Clean AUC (`0.699–0.704`) collapses to `0.048–0.075` (FGSM) and `0.031–0.062` (PGD-10) at $\epsilon = 1/255$.
3. **Training-Objective Trade-off Between Loss Smoothness & Clinical Ranking:** Across all three non-zero perturbation budgets ($\epsilon \in \{1/255, 2/255, 4/255\}$), multi-step PGD-5 (`ModelE`) and single-step Fast-AT (`ModelD`) significantly curb adversarial cross-entropy loss inflation relative to BCE baselines (`ModelE - ModelC` PGD-10 loss difference `-0.380`, `-0.648`, `-0.956`, all `perm_p = 0.0005`), yet do not prevent inverted adversarial sample ranking (`ModelE - ModelC` PGD-10 ROC-AUC `-0.0310`, `-0.0277`, `-0.0243`, all `perm_p = 0.0005`).
4. **Confirmatory Check Not Needed:** Because `ModelE` never reached within `+0.01` of `ModelC` in PGD-10 ROC-AUC at $\epsilon = 1/255$ or $2/255$, the predeclared confirmatory multi-restart PGD-20 check did not trigger.
