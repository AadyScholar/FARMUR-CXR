# FARMUR-CXR Stage 3C: Permanent Model Validation Integration Audit

## 1. Objective & Enforcement Summary

To eliminate any possibility of silent sigmoid/logits mismatches or unintended layer unfreezing across FARMUR-CXR, a non-bypassable contract verification suite was permanently integrated into the shared model utilities (`research_improvements/stage_3a_corrected/scripts/model_utils.py`) and wired into all six active Stage 3A-P0 / Stage 3B training and evaluation scripts, as well as the Stage 3C $\epsilon$-sweep harness.

---

## 2. Integrated Functions & Guards (`model_utils.py`)

| Symbol | Role | Enforcement Mechanism |
| :--- | :--- | :--- |
| `validate_model_contract(...)` | 5-part architecture, loss, range, gradient, BN, and equivalence check | Structural check of `Dense(5, activation='linear')` on GAP, $\text{softplus}(z)-yz$ identity ($\le 10^{-6}$), unbounded logit domain (`min_logit < 0`), exact trainable allowlist + 121 frozen BN (`delta=0.0`), finite non-zero input/parameter gradients, optional save/reload (`<= 1e-6`), and Stage 2B/2E manifest parity for `ModelA`/`ModelB`. Sets `model._farmur_contract_validated = True`. |
| `validated_bce_with_logits(...)` | Graph/eager loss wrapper | Requires `model._farmur_contract_validated == True`, linear structural check, finite logits, and runtime `min_logit < 0.0` before calling `tf.nn.sigmoid_cross_entropy_with_logits`. |
| `validated_logits_to_probs(...)` | Single-sigmoid inference wrapper | Enforces `model._farmur_contract_validated == True`, unbounded finite logits, `float64` sigmoid conversion once, and `detect_double_sigmoid_probs(...)`. |
| `detect_double_sigmoid_probs(...)` | Output compression guard | Rejects `[0.5, 0.731059]` probability compression or match to $\sigma(\sigma(z))$ (`diff_double < 1e-4` with `diff_single > 1e-3`). |
| `build_corrected_model(...)` | Canonical DenseNet-121 builder | Calls `validate_model_contract(...)` automatically prior to returning `(model, conv_vars, head_vars)`. |
| `load_verified_stage_model(...)` | Canonical Stage 3C loader | Loads `ModelA`–`ModelE` checkpoints from `MODEL_SPECS`, hashes checkpoints via SHA-256, enables `verify_save_reload=True`, and triggers Stage 2B/2E checks for `ModelA`/`ModelB`. |

---

## 3. Wired Active Scripts

All active scripts compiled cleanly under `.venv/bin/python3 -m py_compile` (historical Stage 2B/2C/2E/3A-P0/3B result CSVs and manifests were not altered):

1. `research_improvements/stage_3a_corrected/scripts/model_utils.py`
2. `research_improvements/stage_3a_corrected/scripts/train_stage_3a_corrected.py`
3. `research_improvements/stage_3a_corrected/scripts/evaluate_clean_corrected.py`
4. `research_improvements/stage_3a_corrected/scripts/evaluate_adversarial_corrected.py`
5. `research_improvements/stage_3b/scripts/train_model_e.py`
6. `research_improvements/stage_3b/scripts/evaluate_clean_stage_3b.py`
7. `research_improvements/stage_3b/scripts/evaluate_adversarial_stage_3b.py`
8. `research_improvements/stage_3c_epsilon_sweep/scripts/run_model_contract_audit.py`
9. `research_improvements/stage_3c_epsilon_sweep/scripts/preflight_stage_3c.py`

---

## 4. Contract Audit Results (`MODEL_CONTRACT_AUDIT.csv`) — 11 / 11 PASS

### Mandatory Negative Regression Tests (6 / 6 PASS)

| Check ID | Defect Tested | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| `NEG-01` | Raw `FARMUR_CXR_B0.keras` sigmoid `dense` head | Rejected (`ValueError`: final layer `dense` has sigmoid activation) | **PASS** |
| `NEG-02` | Intermediate `Dense(16, relu)` inserted between GAP and head | Rejected (`ValueError`: does not directly consume `global_average_pooling2d`) | **PASS** |
| `NEG-03` | Sigmoid probabilities passed into `validated_bce_with_logits` | Rejected (`tf.errors.InvalidArgumentError`: non-negative tensor `min_logit >= 0.0`) | **PASS** |
| `NEG-04` | Double-sigmoid probabilities $\sigma(\sigma(z))$ | Rejected (`ValueError`: `diff_double=0.0`, `diff_single=4.987723e-01`) | **PASS** |
| `NEG-05` | Unexpected unfrozen backbone conv (`conv5_block14_2_conv`) | Rejected (`ValueError`: trainable layer mismatch against allowlist) | **PASS** |
| `NEG-06` | Unfrozen `BatchNormalization` layer (`conv5_block16_1_bn`) | Rejected (`ValueError`: `conv5_block16_1_bn` is trainable) | **PASS** |

### Positive Five-Model Seed 42 Verification (5 / 5 PASS)

| Model | Trainable Params | Frozen BN (`delta`) | Probe Logit Range | Reload Max Diff | Stage 2B / 2E Max Prob Diff | Status |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `ModelA` | 5,125 | 121 (`0.0`) | `[-6.805, 1.874]` | `0.00e+00` | `6.95e-08` / `4.95e-06` | **PASS** |
| `ModelB` | 5,125 | 121 (`0.0`) | `[-5.257, 1.162]` | `0.00e+00` | `6.98e-08` / `5.28e-06` | **PASS** |
| `ModelC` | 328,709 | 121 (`0.0`) | `[-6.413, 1.801]` | `0.00e+00` | N/A | **PASS** |
| `ModelD` | 328,709 | 121 (`0.0`) | `[-5.405, 0.748]` | `0.00e+00` | N/A | **PASS** |
| `ModelE` | 328,709 | 121 (`0.0`) | `[-6.166, 0.699]` | `0.00e+00` | N/A | **PASS** |

---

## 5. Preflight Sanity & M1 Benchmark (`STAGE3C_PREFLIGHT_CHECKS.csv`) — 10 / 10 PASS

Executed after the 11/11 contract audit passed (`preflight_benchmark_stage3c.json`):

- **Stage 3B Parity (16 images):** `ModelA` and `ModelE` both match Stage 3B manifest clean ($\epsilon=0$), FGSM ($\epsilon=4/255$), and PGD-10 ($\epsilon=4/255$) logits & probabilities with `max_diff = 0.00e+00`.
- **Attack Bounds & Gradient Ascent ($\epsilon \in \{1/255, 2/255, 4/255\}$):**
  - `ModelA`: clean loss `0.2902` $\to$ FGSM `{1.0300, 1.1629, 1.1350}` $\to$ PGD-10 `{2.3344, 3.6829, 4.8776}`, exact $L_\infty \le \epsilon$.
  - `ModelE`: clean loss `0.2853` $\to$ FGSM `{0.8187, 0.8768, 0.8303}` $\to$ PGD-10 `{1.9083, 3.1328, 4.2126}`, exact $L_\infty \le \epsilon$.
- **Throughput & System Resources (MacBook M1, 8 GB RAM):**
  - Clean batch mean (16 imgs): `0.5457 s/batch` (`17.46 s` per 500 imgs).
  - Attack batch mean (FGSM + PGD-10, 16 imgs): `15.5851 s/batch` (`498.72 s` = `8.31 min` per $\epsilon$ per model on 500 imgs).
  - Process peak RSS: `2853.03 MB / 8.0 GB`; free disk: `97.97 GB`.
  - **Projected Runtime (5 models $\times$ Clean + $\epsilon \in \{1/255, 2/255, 4/255\}$):** `126.14 minutes` (plus conditional PGD-20 check ~16 min per qualifying pair if triggered) — exceeds the 30-minute `AGENTS.md` threshold, requiring explicit user approval before Part II execution.
