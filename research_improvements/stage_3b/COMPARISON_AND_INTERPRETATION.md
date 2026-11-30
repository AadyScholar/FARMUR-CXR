# FARMUR-CXR — Stage 3B: Five-Model Comparison & Scientific Interpretation

**Workspace:** `/Users/aady/Documents/Minor antigrav`
**Stage:** Stage 3B (Seed 42 Controlled Multi-Step PGD-5 Pilot)
**Source Files:** `CLEAN_EVALUATION.csv`, `ADVERSARIAL_EVALUATION.csv`, `PER_CLASS_RESULTS.csv`, `SUBGROUP_RESULTS.csv`, `PAIRED_STATISTICAL_RESULTS.csv`

---

## 1. Five-Model Clean & Adversarial Comparison Matrix (Full Float Precision)

### 1.1 Clean Generalization (`CLEAN_EVALUATION.csv`)

| Model | Cohort | Macro ROC-AUC (95% Patient CI) | Macro PR-AUC | F1 (@0.50) | F1 (Dev-Opt) | Spec (@0.50) | ECE | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** (Frozen BCE) | Core Test ($N=2,002$) | `0.706149` [`0.6884, 0.7233`] | `0.388206` | `0.193012` | `0.441396` | `0.938051` | `0.038443` | `0.145075` |
| **Model B** (Frozen Fast-AT) | Core Test ($N=2,002$) | `0.705514` [`0.6874, 0.7223`] | `0.383944` | `0.186454` | `0.440979` | `0.952150` | `0.031643` | `0.144388` |
| **Model C** (Unfrozen BCE) | Core Test ($N=2,002$) | `0.705858` [`0.6872, 0.7236`] | `0.387767` | `0.222379` | `0.437739` | `0.932206` | `0.024253` | `0.143456` |
| **Model D** (Unfrozen Fast-AT) | Core Test ($N=2,002$) | `0.702323` [`0.6843, 0.7190`] | `0.380260` | `0.154261` | `0.431161` | `0.962414` | `0.030160` | `0.144879` |
| **Model E** (Unfrozen PGD-5) | Core Test ($N=2,002$) | **`0.702854`** [`0.6848, 0.7196`] | `0.385415` | `0.120230` | `0.437225` | `0.978498` | `0.042086` | `0.146923` |
| **Model A** | Expert Val ($N=202$) | `0.770633` [`0.7351, 0.8029`] | `0.534021` | `0.173633` | `0.563269` | `0.958067` | `0.106030` | `0.177670` |
| **Model B** | Expert Val ($N=202$) | `0.777638` [`0.7423, 0.8115`] | `0.552885` | `0.171974` | `0.577431` | `0.976632` | `0.096359` | `0.169967` |
| **Model C** | Expert Val ($N=202$) | `0.779341` [`0.7449, 0.8127`] | `0.550669` | `0.208085` | `0.505465` | `0.961290` | `0.097364` | `0.171750` |
| **Model D** | Expert Val ($N=202$) | `0.774024` [`0.7397, 0.8081`] | `0.539379` | `0.143023` | `0.463559` | `0.980382` | `0.104423` | `0.172499` |
| **Model E** | Expert Val ($N=202$) | **`0.764160`** [`0.7304, 0.7955`] | `0.528282` | `0.095507` | `0.532436` | `0.988679` | `0.114290` | `0.177558` |

### 1.2 White-Box Adversarial Evaluation ($N=500$ Subset, 166 Patients)

| Model | Clean AUC | FGSM AUC | PGD-10 AUC | Clean Loss | FGSM Loss | PGD-10 Loss | $\Delta$ Loss (PGD-10) | PGD-10 F1 (Dev-Opt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | `0.704055` | `0.059910` | `0.046135` | `0.454748` | `1.426360` | `5.755184` | `+5.300436` | `0.013022` |
| **Model B** | `0.700511` | `0.053127` | `0.045081` | `0.445598` | `1.177288` | `5.352942` | `+4.907343` | `0.009273` |
| **Model C** | `0.702675` | `0.062822` | `0.047591` | `0.444897` | `1.401710` | `5.847499` | `+5.402602` | `0.014152` |
| **Model D** | `0.698983` | `0.041444` | `0.029597` | `0.449192` | `1.095989` | `4.887787` | `+4.438596` | `0.007986` |
| **Model E** | `0.701828` | `0.043714` | **`0.023296`** | `0.456058` | `1.226140` | `4.891793` | `+4.435735` | `0.000000` |

---

## 2. Principal Statistical Comparisons (`PAIRED_STATISTICAL_RESULTS.csv`)

Using 1,000 patient-clustered bootstrap resamples (`seed=42`) with Phipson-Smyth `+1`-corrected two-sided p-values (resolution bound `2 / 1,001 = 0.0020`):

1. **Model E vs. Model D (Multi-Step PGD-5 vs. Single-Step Fast-AT, Both Partially Unfrozen):**
   - **Core Test Clean ROC-AUC:** `+0.000521` (95% CI `[-0.002785, +0.004137]`, `p = 0.7952`, `397/1,000` crossed 0) — equivalent clean discrimination.
   - **Expert Validation Clean ROC-AUC:** **`-0.009924`** (95% CI `[-0.018474, -0.001835]`, `p = 0.0220`, `10/1,000` crossed 0) — Model E generalized slightly worse on radiologist consensus labels.
   - **Adversarial Subset FGSM ROC-AUC:** `+0.002216` (95% CI `[-0.001523, +0.005548]`, `p = 0.1958`, `97/1,000` crossed 0) — no meaningful difference.
   - **Adversarial Subset PGD-10 ROC-AUC:** **`-0.006262`** (95% CI `[-0.010410, -0.002716]`, `p < 0.0020` [`0/1,000` crossed 0; Phipson-Smyth `p = 0.0020`]) — Model E was statistically *worse* than Model D under PGD-10 (`0.0233` vs. `0.0296`).

2. **Model E vs. Model C (PGD-5 Mixed-Loss vs. Standard BCE Fine-Tuning):**
   - **Core Test Clean ROC-AUC:** `-0.002963` (95% CI `[-0.007995, +0.001898]`, `p = 0.2617`, `130/1,000` crossed 0).
   - **Expert Validation Clean ROC-AUC:** **`-0.014950`** (95% CI `[-0.025146, -0.004607]`, `p = 0.0100`, `4/1,000` crossed 0).
   - **FGSM ROC-AUC:** **`-0.019000`** (95% CI `[-0.024387, -0.013969]`, `p < 0.0020` [`0/1,000` crossed 0]).
   - **PGD-10 ROC-AUC:** **`-0.024101`** (95% CI `[-0.029536, -0.018846]`, `p < 0.0020` [`0/1,000` crossed 0]).
   - **Interpretation:** Under this protocol, adding PGD-5 mixed-loss adversarial training added **zero** robustness value beyond standard BCE fine-tuning; it degraded attacked ROC-AUC (`-0.0241`) and Expert Validation clean AUC (`-0.0150`).

---

## 3. Per-Pathology & Demographic Subgroup Findings

- **Per-Pathology Vulnerability (`PER_CLASS_RESULTS.csv`):**
  - Clean Core Test ROC-AUC for Model E matched the overall profile: Atelectasis `0.6634`, Cardiomegaly `0.6845`, Consolidation `0.6512`, Edema `0.7478`, Pleural Effusion `0.7673`.
  - Under white-box PGD-10, **every single pathology collapsed below `0.07` ROC-AUC** for Model E: Atelectasis `0.0655`, Cardiomegaly `0.0020`, Consolidation `0.0198`, Edema `0.0253`, Pleural Effusion `0.0040`, with PGD-10 `f1_devopt = 0.0000` across all 5 pathologies (Model E predicted negative or inverted under attack).
- **Demographic Subgroups (`SUBGROUP_RESULTS.csv`):**
  - On the 500-image subset (`226` Male, `274` Female), Model E preserved the pre-existing clean sex gap (`Male = 0.7369` vs. `Female = 0.6700`, gap `0.0669`, nearly identical to Model A's `0.0703` and Model D's `0.0753`).
  - Under PGD-10, all sex and age subgroups (`<40`, `41-60`, `61-75`, `>75`) collapsed uniformly across all five models (Model E PGD-10 ROC-AUC: Male `0.0185`, Female `0.0266`; Age tiers `0.0137–0.0257`).

---

## 4. Scientific Decision & Root Synthesis of Why Stage 3B Failed

1. **Did Multi-Step PGD-5 Improve Attacked Discrimination Over Fast-AT or BCE?**
   **No.** Model E (`PGD-10 ROC-AUC = 0.0233`, `FGSM = 0.0437`) did not improve over Model D (`0.0296` / `0.0414`) or Model C (`0.0476` / `0.0628`), and every model remains near complete prediction inversion (`~0.02–0.05` ROC-AUC, far below random chance `0.50`). Because PGD-10 already achieved complete inversion (`loss = 4.8918`, `ROC-AUC = 0.0233`), there is zero evidence of gradient masking, and the conditional PGD-20 3-restart check was appropriately not triggered.
2. **Why Did Even Iterative PGD-5 Training Fail Here?**
   Three tightly controlled factors explain this negative outcome:
   - **Frozen Early & Mid Backbone (`95.3%` of Network Frozen):** Only the final 4 Conv2D layers in DenseBlock 4 (`conv5_block15..16`) were trainable (`backbone_lr = 1e-5` for 400 updates; Step 100 selected = only 100 updates). Pixel-space perturbations ($\epsilon = 4/255$) propagate through 116 frozen earlier Conv2D layers (and frozen BatchNorm statistics), where high-frequency non-robust features already amplify before reaching DenseBlock 4.
   - **Mixed 50/50 BCE Objective vs. Canonical PGD-AT/TRADES:** Equal-weighting clean and adversarial BCE (`0.5 * L_clean + 0.5 * L_adv`) without KL-consistency regularization allows the linear head to reduce attacked BCE loss slightly (`5.85 -> 4.89`) simply by attenuating logit spread (`std: 1.40 -> 1.12`) rather than aligning clean and adversarial feature manifolds.
   - **Short Fine-Tuning Budget:** Two epochs (`400` updates) at `1e-5` backbone learning rate from an undefended B2-B checkpoint is too small to re-learn robust low-level and mid-level convolutional filters.
3. **Is Further Five-Seed Replication Justified?**
   **No.** While one seed (Seed 42) cannot mathematically establish multi-seed population variance, replicating an approach whose Seed 42 pilot runs take `~79` minutes per seed and yield `PGD-10 ROC-AUC = 0.0233` (statistically worse than both BCE and single-step Fast-AT) would consume ~5.5+ hours of compute across Seeds 43–46 without resolving the underlying architectural bottleneck (frozen early/mid DenseNet-121 layers and unregularized mixed BCE). Future robustness work—if pursued—would need full-backbone adversarial training (or unfreezing early blocks with normalized/BN-aware adaptation), canonical Madry PGD-AT or TRADES KL-consistency regularization, and a larger optimization budget.
