# FARMUR-CXR Stage 3C Summary — Model Validation Contract & Adversarial $\epsilon$-Sweep

> **Scope & Multi-Seed Disclaimer:** Stage 3A-P0, Stage 3B and Stage 3C were conducted using Seed 42 only. Their results are exploratory fixed-checkpoint comparisons, not multi-seed evidence. Earlier five-seed frozen-backbone experiments (Stage 2C / Stage 2E, Models A & B across Seeds 42–46) are separate.

---

## 1. Non-Bypassable Model Contract Validation (`MODEL_CONTRACT_AUDIT.csv` — 11 / 11 PASS)

- Integrated `validate_model_contract(...)`, `validated_bce_with_logits(...)`, `validated_logits_to_probs(...)`, `detect_double_sigmoid_probs(...)`, and `load_verified_stage_model(...)` into `research_improvements/stage_3a_corrected/scripts/model_utils.py`, invoked automatically inside `build_corrected_model(...)` and wired across all six active Stage 3A-P0 and Stage 3B scripts.
- **6 / 6 Mandatory Negative Regression Tests Rejected Defects Cleanly:**
  - `NEG-01`: Raw `FARMUR_CXR_B0.keras` (`dense` sigmoid layer) rejected with `ValueError`.
  - `NEG-02`: Intermediate `Dense` layer inserted between `global_average_pooling2d` and `linear_head` rejected with `ValueError`.
  - `NEG-03`: Sigmoid probabilities passed into `validated_bce_with_logits` rejected with `InvalidArgumentError`.
  - `NEG-04`: Double-sigmoid transformation (`diff_double = 0.0`, `diff_single = 4.987723e-01`) rejected with `ValueError`.
  - `NEG-05`: Unexpected unfrozen backbone layer (`conv5_block14_2_conv`) rejected with `ValueError`.
  - `NEG-06`: Unfrozen `BatchNormalization` layer (`conv5_block16_1_bn`) rejected with `ValueError`.
- **5 / 5 Active Seed 42 Checkpoints Verified (`ModelA`–`ModelE`):**
  - Exact 121 frozen BN layers (`max_bn_delta = 0.0`), save/reload logit identity (`max_diff = 0.0`), and historical manifest parity (`ModelA` Stage 2B `6.95e-08` / Stage 2E `4.95e-06`; `ModelB` Stage 2B `6.98e-08` / Stage 2E `5.28e-06`).

---

## 2. Full-Precision Five-Model $\epsilon$-Sweep Results (`N = 500`, `166` Patients)

All five models were freshly evaluated at unrounded `float64` precision across $\epsilon \in \{0, 1/255, 2/255, 4/255\}$ (`FGSM` and `PGD-10` with $\alpha = \epsilon / 4$). Full 500-image parity against Stage 3B at $\epsilon = 0$ (CLEAN) and $\epsilon = 4/255$ (FGSM & PGD-10) passed with **`max_logit_diff = 0.0` and `max_prob_diff = 0.0`** for every model (`manifests/stage3b_parity_audit.json`).

### Macro ROC-AUC & Mean BCE Loss (`EPSILON_SWEEP_RESULTS.csv`)

| Model | $\epsilon = 0$ Clean AUC (Loss) | $\epsilon = 1/255$ FGSM AUC (Loss) | $\epsilon = 1/255$ PGD-10 AUC (Loss) | $\epsilon = 2/255$ FGSM AUC (Loss) | $\epsilon = 2/255$ PGD-10 AUC (Loss) | $\epsilon = 4/255$ FGSM AUC (Loss) | $\epsilon = 4/255$ PGD-10 AUC (Loss) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ModelA` (Frozen BCE) | 0.704055 (0.454748) | 0.070474 (1.331178) | 0.058068 (2.744330) | 0.057761 (1.452649) | 0.050305 (4.173859) | 0.059910 (1.426360) | 0.046135 (5.755184) |
| `ModelB` (Frozen Fast-AT) | 0.700511 (0.445598) | 0.062271 (1.182837) | 0.054687 (2.483666) | 0.049967 (1.243508) | 0.049849 (3.810777) | 0.053127 (1.177288) | 0.045081 (5.352942) |
| `ModelC` (Unfrozen BCE) | 0.702675 (0.444897) | 0.075218 (1.322914) | 0.061967 (2.765981) | 0.061210 (1.437741) | 0.053673 (4.219360) | 0.062822 (1.401710) | 0.047591 (5.847499) |
| `ModelD` (Unfrozen Fast-AT) | 0.698983 (0.449192) | 0.047875 (1.123271) | 0.037270 (2.307367) | 0.037871 (1.166503) | 0.033395 (3.500420) | 0.041444 (1.095989) | 0.029597 (4.887787) |
| `ModelE` (Unfrozen PGD-5) | 0.701828 (0.456058) | 0.050486 (1.195925) | 0.030918 (2.385953) | 0.039290 (1.273472) | 0.026023 (3.570873) | 0.043714 (1.226140) | 0.023296 (4.891793) |

---

## 3. Conditional Confirmatory PGD-20 Gate (`CONFIRMATORY_PGD20_RESULTS.csv`)

- **Trigger Rule:** `ModelE_pgd10_roc_auc - ModelC_pgd10_roc_auc >= +0.01` at $\epsilon = 1/255$ or $2/255$.
- **Result: `NOT_TRIGGERED`:**
  - At $\epsilon = 1/255$: `ModelE` (`0.030918`) $-$ `ModelC` (`0.061967`) = **`-0.031049`** (`< +0.01`).
  - At $\epsilon = 2/255$: `ModelE` (`0.026023`) $-$ `ModelC` (`0.053673`) = **`-0.027650`** (`< +0.01`).

---

## 4. Key Inferential Comparisons (`EPSILON_SWEEP_STATISTICS.csv`)

Using `1,000` valid patient-clustered bootstrap resamples (percentile 95% CI) and `1,999` paired patient-cluster prediction-swap permutations (exact two-sided Monte Carlo randomization $p$-value, min `0.0005`):

1. **Clean Performance Equivalence ($\epsilon = 0$):** `ModelE - ModelC` differs by `-0.000847` ROC-AUC (`95% CI [-0.010195, +0.009089]`, `perm_p = 0.9340`); `ModelD - ModelC` is `-0.003692` (`95% CI [-0.012942, +0.005663]`, `perm_p = 0.7025`).
2. **Adversarial Discrimination Collapse Even at $\epsilon = 1/255$:** Across all five models, white-box ranking collapses below `0.08` ROC-AUC (`0.047875–0.075218` under FGSM; `0.030918–0.061967` under PGD-10) and `0.008–0.049` dev-opt Macro F1 even at the minimal `1/255` pixel perturbation.
3. **Loss Escalation vs. Rank Collapse Divergence:**
   - Compared to unfrozen standard BCE (`ModelC`), both unfrozen PGD-5 (`ModelE`) and unfrozen Fast-AT (`ModelD`) significantly reduce *mean BCE loss escalation* across every non-zero $\epsilon$: e.g., `ModelE - ModelC` PGD-10 BCE Loss difference is **`-0.380028`** (`perm_p = 0.0005`) at $1/255$, **`-0.648487`** (`perm_p = 0.0005`) at $2/255$, and **`-0.955707`** (`perm_p = 0.0005`) at $4/255$.
   - Simultaneously, `ModelE` shows slightly lower Macro ROC-AUC and Macro F1 than `ModelC` under non-zero white-box perturbations (`E - C` PGD-10 ROC-AUC: **`-0.031049`** at $1/255$, **`-0.027650`** at $2/255$, **`-0.024295`** at $4/255$, all `perm_p = 0.0005`), confirming that the observed PGD-5 / Fast-AT effect flattens logit/loss magnitude without preserving white-box clinical ranking at any tested $\epsilon \ge 1/255$.
