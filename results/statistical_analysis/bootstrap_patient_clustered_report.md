# FARMUR-CXR: Patient-Clustered Nonparametric Bootstrap Statistical Analysis Report
**Document ID:** `FARMUR-CXR-STAT-BOOTSTRAP-01`  
**Execution Timestamp:** `2026-11-19 02:40:48`  
**Author:** FARMUR-CXR Independent Statistical Verification Pipeline  
**Scope:** Patient-level sampling uncertainty estimation conditional on existing B2-B and B4 evaluation predictions  

---

## 1. Executive Summary

This report documents the patient-clustered nonparametric bootstrap analysis conducted on the **2,002-image internal validation cohort** (660 unique patient clusters) for the FARMUR-CXR project.

### Core Objectives
1. Quantify finite-sample patient-cluster sampling uncertainty for the **Stage B3 baseline models** (DenseNet-121 B2-B, Seeds 42–46) under Clean, FGSM, and PGD-10 adversarial conditions.
2. Quantify sampling uncertainty for the **Stage B4 defence pilot model** (Fast-AT Seed 42 classification head fine-tuning).
3. Evaluate **paired hypothesis differences** ($B4 - B2\_B$) on identical patient resamples to determine whether observed changes in discrimination and Average Precision are statistically distinguishable from sampling variation.
4. Estimate sampling uncertainty for demographic subgroups (**Sex**: Male $N=1,126$, Female $N=876$; **Age**: $<40$ $N=335$, $41-60$ $N=571$, $61-75$ $N=748$, $>75$ $N=348$) and their corresponding disparity gaps.

### Headline Findings
- **Clean Macro ROC-AUC:**
  - B3 Seed 42: point estimate **0.7061** (95% CI: [0.6883, 0.7233]).
  - B4 Seed 42: point estimate **0.6541** (95% CI: [0.6362, 0.6715]).
  - Paired difference ($B4 - B2\_B$ Seed 42): **-0.0520** (95% CI: [-0.0647, -0.0394]). The clean discrimination degradation is statistically significant as the 95% CI lies entirely below zero.
- **PGD-10 Macro ROC-AUC:**
  - B3 Seed 42: point estimate **0.0166** (95% CI: [0.0134, 0.0199]).
  - B4 Seed 42: point estimate **0.2595** (95% CI: [0.2444, 0.2752]).
  - Paired difference ($B4 - B2\_B$ Seed 42): **+0.2428** (95% CI: [+0.2270, +0.2596]).
  - *Epistemic Caution:* While the paired PGD-10 AUC difference is positive, the B4 PGD-10 Macro ROC-AUC of **0.2595** remains substantially below random guessing (0.50). This shift does not reflect clinical robustness, but rather a compressed logit collapse where all 30,030 predictions remain $\ge 0.50$.
- **Demographic Subgroup Gaps:**
  - Clean Sex Gap ($|\text{Male} - \text{Female}|$): B3 Seed 42 is 0.0413 [0.0062, 0.0758] vs B4 Seed 42 is 0.0406 [0.0055, 0.0766]. Paired difference: -0.0008 [-0.0243, +0.0260].
  - Clean Age Gap ($\max - \min$ across 4 age bins): B3 Seed 42 is 0.0570 [0.0296, 0.1062] vs B4 Seed 42 is 0.0777 [0.0418, 0.1318]. Paired difference: +0.0207 [-0.0228, +0.0629].
- **Replicate Validity Rate:**
  - **Full Cohort (Macro & Per-Class):** **100.0% valid replicates** (10,000 / 10,000).
  - **Sex Subgroups & Gap:** **100.0% valid replicates** (10,000 / 10,000).
  - **Age Subgroups (<40, 41-60, 61-75):** **100.0% valid replicates** (10,000 / 10,000).
  - **Age Subgroup (>75) & Age Gap:** **99.99% valid replicates** (9,999 / 10,000). Exactly 1 replicate (repetition index 1094) sampled zero positive cases of Consolidation in the >75 cohort (pos=0, neg=329), rendering Consolidation AUC and the corresponding macro metrics mathematically undefined (NaN) as required by the non-substitution protocol.

---

## 2. Study Design & Bootstrap Methodology

### Why Patient-Clustered Bootstrap?
In chest radiograph datasets like CheXpert, a single patient frequently contributes multiple images (in our 2,002-image cohort, patients have between 1 and 68 images, mean = 3.03). An ordinary image-level bootstrap violates the fundamental independent and identically distributed (i.i.d.) assumption by splitting images from the same patient across resamples. This causes artificial variance deflation and optimistic confidence intervals.

By choosing `patient_id` as the atomic sampling unit:
1. All images for a sampled patient are bundled together.
2. If a patient is drawn multiple times with replacement, the full multiplicity of their image bundle is preserved.
3. Patient-level clustering structures (e.g., patient anatomy, positioning habits, scanner settings) remain intact.

### Resampling Mechanics
- **Total Repetitions:** 10,000
- **Random Seed:** `20261119` (NumPy `default_rng`)
- **Clusters per Resample:** Exactly 660 patient clusters sampled with replacement from the 660 unique patients.
- **Paired Resampling:** For every repetition $b$, the exact same resampled image indices are evaluated across both B2-B and B4 models.
- **Interval Estimation:** 95% Percentile Confidence Intervals:
  $$CI_{95\%} = [\hat{\theta}^{*}[2.5\%], \hat{\theta}^{*}[97.5\%]]$$
- **Degenerate Sample Rule:** If a resample lacks both positive and negative cases for a pathology, that metric is marked undefined (`NaN`). Across all 10,000 repetitions, 0 undefined cases occurred for the full cohort and sex subgroups. Exactly 1 replicate (repetition 1094) sampled zero positive cases of Consolidation in the >75 age cohort (pos=0, neg=329), resulting in 9,999 valid replicates (99.99%) for that subgroup and its age gap. Zero values or arbitrary numbers were strictly not substituted.

---

## 3. Cryptographic Input Traceability

To ensure complete scientific immutability, all input files were hashed using SHA-256 before analysis and re-verified post-execution. Zero source files were modified, moved, or recalculated.

| Artifact Role | File Path | SHA-256 Hash |
| --- | --- | --- |
| Cohort Manifest | `data/splits/b3_core_cohort_2002.csv` | `2c1608b9e3b3999b255443a84120fd50f75ec41c2cabdf03c1513f14f05032a6` |
| B4 Seed 42 Predictions | `results/b4/b4_seed42_predictions.csv` | `2d99f373559792a331b37387427fae0f74e65b64bf16b8ad140b73e74e3e52db` |
| B4 Seed 42 Metrics JSON | `results/b4/b4_seed42_metrics.json` | `d90a15a851da5e2902aa08831aba5e168226d35bc5c6e4d45c8288ac45b8169d` |
| B3 Seed 42 Predictions | `results/b3/b3_b_seed42_predictions.csv` | `134854207fb49ecece21c5a71e6b5878bd2f68eda51cf5403d463d82508d3269` |
| B3 Seed 43 Predictions | `results/b3/b3_b_seed43_predictions.csv` | `030c890ca25b8fd56ec174a55dcb852d2e68cfa8eb65805c6c19d6789a3abe95` |
| B3 Seed 44 Predictions | `results/b3/b3_b_seed44_predictions.csv` | `8a01602415f10ca5a2ddadf724f1bd6d39108ad4669cc702d47e0cdaff310f67` |
| B3 Seed 45 Predictions | `results/b3/b3_b_seed45_predictions.csv` | `de6ba76f67b630e3020770163c1e19bdf55705d825682c8b73678c39efa63bc3` |
| B3 Seed 46 Predictions | `results/b3/b3_b_seed46_predictions.csv` | `5f0d5b8993ba817563853bb1a7bff1d2597db662252845e5a07c9450121dd23c` |

---

## 4. Macro Model Summary with 95% Confidence Intervals

The table below summarizes Macro ROC-AUC and Macro Average Precision across models and conditions with patient-clustered 95% confidence intervals.

| model | condition | metric | point_estimate | bootstrap_mean | bootstrap_std | ci_2_5 | ci_97_5 | pct_valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B3_Seed42 | clean | Macro ROC-AUC | 0.7061 | 0.7060 | 0.0090 | 0.6883 | 0.7233 | 100.0000 |
| B3_Seed42 | clean | Macro Average Precision | 0.3882 | 0.3902 | 0.0130 | 0.3644 | 0.4152 | 100.0000 |
| B3_Seed42 | fgsm | Macro ROC-AUC | 0.0983 | 0.0982 | 0.0048 | 0.0890 | 0.1078 | 100.0000 |
| B3_Seed42 | fgsm | Macro Average Precision | 0.1315 | 0.1316 | 0.0053 | 0.1212 | 0.1422 | 100.0000 |
| B3_Seed42 | pgd10 | Macro ROC-AUC | 0.0166 | 0.0166 | 0.0017 | 0.0134 | 0.0199 | 100.0000 |
| B3_Seed42 | pgd10 | Macro Average Precision | 0.1276 | 0.1277 | 0.0053 | 0.1175 | 0.1382 | 100.0000 |
| B3_5Seed_Mean | clean | Macro ROC-AUC | 0.7054 | 0.7052 | 0.0089 | 0.6877 | 0.7223 | 100.0000 |
| B3_5Seed_Mean | clean | Macro Average Precision | 0.3860 | 0.3878 | 0.0125 | 0.3629 | 0.4118 | 100.0000 |
| B3_5Seed_Mean | fgsm | Macro ROC-AUC | 0.0977 | 0.0976 | 0.0041 | 0.0895 | 0.1057 | 100.0000 |
| B3_5Seed_Mean | fgsm | Macro Average Precision | 0.1318 | 0.1320 | 0.0053 | 0.1215 | 0.1426 | 100.0000 |
| B3_5Seed_Mean | pgd10 | Macro ROC-AUC | 0.0156 | 0.0155 | 0.0015 | 0.0127 | 0.0186 | 100.0000 |
| B3_5Seed_Mean | pgd10 | Macro Average Precision | 0.1277 | 0.1278 | 0.0053 | 0.1175 | 0.1384 | 100.0000 |
| B4_Seed42 | clean | Macro ROC-AUC | 0.6541 | 0.6540 | 0.0090 | 0.6362 | 0.6715 | 100.0000 |
| B4_Seed42 | clean | Macro Average Precision | 0.3335 | 0.3353 | 0.0119 | 0.3117 | 0.3585 | 100.0000 |
| B4_Seed42 | fgsm | Macro ROC-AUC | 0.2479 | 0.2477 | 0.0080 | 0.2317 | 0.2635 | 100.0000 |
| B4_Seed42 | fgsm | Macro Average Precision | 0.1680 | 0.1688 | 0.0079 | 0.1534 | 0.1847 | 100.0000 |
| B4_Seed42 | pgd10 | Macro ROC-AUC | 0.2595 | 0.2596 | 0.0079 | 0.2444 | 0.2752 | 100.0000 |
| B4_Seed42 | pgd10 | Macro Average Precision | 0.1480 | 0.1484 | 0.0056 | 0.1372 | 0.1596 | 100.0000 |

---

## 5. Paired Model Comparison: B4 versus B2-B Baseline

Differences are strictly defined as:
$$\Delta = \text{Metric}_{B4} - \text{Metric}_{B2\_B}$$
Evaluated on identical patient clusters.

### Macro Differences (Primary Seed 42 and Secondary 5-Seed Mean)
| comparison_type | condition | metric | point_estimate_diff | bootstrap_mean_diff | bootstrap_std_diff | ci_2_5 | ci_97_5 | pct_valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary_seed42 | clean | Macro ROC-AUC | -0.0520 | -0.0520 | 0.0064 | -0.0647 | -0.0394 | 100.0000 |
| primary_seed42 | clean | Macro Average Precision | -0.0547 | -0.0549 | 0.0082 | -0.0714 | -0.0393 | 100.0000 |
| primary_seed42 | fgsm | Macro ROC-AUC | 0.1496 | 0.1495 | 0.0075 | 0.1347 | 0.1642 | 100.0000 |
| primary_seed42 | fgsm | Macro Average Precision | 0.0366 | 0.0372 | 0.0031 | 0.0315 | 0.0435 | 100.0000 |
| primary_seed42 | pgd10 | Macro ROC-AUC | 0.2428 | 0.2430 | 0.0083 | 0.2270 | 0.2596 | 100.0000 |
| primary_seed42 | pgd10 | Macro Average Precision | 0.0203 | 0.0207 | 0.0014 | 0.0179 | 0.0236 | 100.0000 |
| secondary_5seed_mean | clean | Macro ROC-AUC | -0.0513 | -0.0512 | 0.0066 | -0.0640 | -0.0383 | 100.0000 |
| secondary_5seed_mean | clean | Macro Average Precision | -0.0525 | -0.0525 | 0.0078 | -0.0681 | -0.0376 | 100.0000 |
| secondary_5seed_mean | fgsm | Macro ROC-AUC | 0.1502 | 0.1501 | 0.0072 | 0.1360 | 0.1643 | 100.0000 |
| secondary_5seed_mean | fgsm | Macro Average Precision | 0.0362 | 0.0368 | 0.0030 | 0.0312 | 0.0431 | 100.0000 |
| secondary_5seed_mean | pgd10 | Macro ROC-AUC | 0.2439 | 0.2440 | 0.0084 | 0.2280 | 0.2608 | 100.0000 |
| secondary_5seed_mean | pgd10 | Macro Average Precision | 0.0203 | 0.0206 | 0.0015 | 0.0178 | 0.0235 | 100.0000 |

### Per-Pathology Paired Differences (Primary Seed 42 Comparison)
| condition | pathology | metric | point_estimate_diff | bootstrap_mean_diff | ci_2_5 | ci_97_5 | pct_valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean | Atelectasis | ROC-AUC | -0.0609 | -0.0612 | -0.0874 | -0.0346 | 100.0000 |
| clean | Atelectasis | Average Precision | -0.0825 | -0.0831 | -0.1193 | -0.0473 | 100.0000 |
| clean | Cardiomegaly | ROC-AUC | -0.0603 | -0.0600 | -0.0953 | -0.0265 | 100.0000 |
| clean | Cardiomegaly | Average Precision | -0.0398 | -0.0410 | -0.0884 | 0.0013 | 100.0000 |
| clean | Consolidation | ROC-AUC | -0.0546 | -0.0543 | -0.0926 | -0.0160 | 100.0000 |
| clean | Consolidation | Average Precision | -0.0289 | -0.0293 | -0.0666 | 0.0018 | 100.0000 |
| clean | Edema | ROC-AUC | -0.0179 | -0.0179 | -0.0313 | -0.0048 | 100.0000 |
| clean | Edema | Average Precision | -0.0164 | -0.0164 | -0.0431 | 0.0110 | 100.0000 |
| clean | Pleural Effusion | ROC-AUC | -0.0665 | -0.0667 | -0.0857 | -0.0481 | 100.0000 |
| clean | Pleural Effusion | Average Precision | -0.1057 | -0.1049 | -0.1427 | -0.0693 | 100.0000 |
| fgsm | Atelectasis | ROC-AUC | 0.1925 | 0.1918 | 0.1611 | 0.2237 | 100.0000 |
| fgsm | Atelectasis | Average Precision | 0.0407 | 0.0409 | 0.0350 | 0.0475 | 100.0000 |
| fgsm | Cardiomegaly | ROC-AUC | 0.1904 | 0.1902 | 0.1597 | 0.2209 | 100.0000 |
| fgsm | Cardiomegaly | Average Precision | 0.0264 | 0.0268 | 0.0213 | 0.0329 | 100.0000 |
| fgsm | Consolidation | ROC-AUC | 0.2420 | 0.2421 | 0.1946 | 0.2913 | 100.0000 |
| fgsm | Consolidation | Average Precision | 0.0226 | 0.0254 | 0.0145 | 0.0455 | 100.0000 |
| fgsm | Edema | ROC-AUC | 0.0699 | 0.0699 | 0.0437 | 0.0966 | 100.0000 |
| fgsm | Edema | Average Precision | 0.0357 | 0.0358 | 0.0272 | 0.0456 | 100.0000 |
| fgsm | Pleural Effusion | ROC-AUC | 0.0530 | 0.0534 | 0.0382 | 0.0690 | 100.0000 |
| fgsm | Pleural Effusion | Average Precision | 0.0574 | 0.0572 | 0.0472 | 0.0685 | 100.0000 |
| pgd10 | Atelectasis | ROC-AUC | 0.1847 | 0.1849 | 0.1621 | 0.2087 | 100.0000 |
| pgd10 | Atelectasis | Average Precision | 0.0181 | 0.0184 | 0.0144 | 0.0230 | 100.0000 |
| pgd10 | Cardiomegaly | ROC-AUC | 0.3100 | 0.3099 | 0.2740 | 0.3475 | 100.0000 |
| pgd10 | Cardiomegaly | Average Precision | 0.0206 | 0.0209 | 0.0152 | 0.0279 | 100.0000 |
| pgd10 | Consolidation | ROC-AUC | 0.4069 | 0.4070 | 0.3528 | 0.4605 | 100.0000 |
| pgd10 | Consolidation | Average Precision | 0.0218 | 0.0228 | 0.0146 | 0.0325 | 100.0000 |
| pgd10 | Edema | ROC-AUC | 0.3077 | 0.3082 | 0.2772 | 0.3400 | 100.0000 |
| pgd10 | Edema | Average Precision | 0.0394 | 0.0396 | 0.0320 | 0.0478 | 100.0000 |
| pgd10 | Pleural Effusion | ROC-AUC | 0.0049 | 0.0050 | -0.0025 | 0.0128 | 100.0000 |
| pgd10 | Pleural Effusion | Average Precision | 0.0018 | 0.0018 | 0.0010 | 0.0027 | 100.0000 |

---

## 6. Demographic Subgroup Uncertainty & Disparity Gaps

Demographic fairness metrics were evaluated under Clean and PGD-10 conditions using the verified boundaries:
- **Sex:** Male ($N=1,126$), Female ($N=876$).
- **Age:** $<40$ ($18 \le \text{Age} \le 40$, $N=335$), $41-60$ ($N=571$), $61-75$ ($N=748$), $>75$ ($76 \le \text{Age} \le 90$, $N=348$).

### Subgroup Metrics and AUC Gaps
| model | condition | subgroup_type | subgroup | metric | point_estimate | bootstrap_mean | ci_2_5 | ci_97_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B3_Seed42 | clean | Sex | Male | Macro ROC-AUC | 0.7230 | 0.7223 | 0.6997 | 0.7452 |
| B3_Seed42 | clean | Sex | Male | Macro Average Precision | 0.4190 | 0.4218 | 0.3863 | 0.4562 |
| B3_Seed42 | clean | Sex | Female | Macro ROC-AUC | 0.6816 | 0.6817 | 0.6544 | 0.7086 |
| B3_Seed42 | clean | Sex | Female | Macro Average Precision | 0.3523 | 0.3567 | 0.3219 | 0.3909 |
| B3_Seed42 | clean | Sex | Sex_Gap | Absolute AUC Gap | 0.0413 | 0.0407 | 0.0062 | 0.0758 |
| B3_Seed42 | clean | Age | <40 | Macro ROC-AUC | 0.7015 | 0.7002 | 0.6553 | 0.7472 |
| B3_Seed42 | clean | Age | <40 | Macro Average Precision | 0.3328 | 0.3403 | 0.2842 | 0.3914 |
| B3_Seed42 | clean | Age | 41-60 | Macro ROC-AUC | 0.7367 | 0.7362 | 0.7075 | 0.7644 |
| B3_Seed42 | clean | Age | 41-60 | Macro Average Precision | 0.4031 | 0.4097 | 0.3672 | 0.4507 |
| B3_Seed42 | clean | Age | 61-75 | Macro ROC-AUC | 0.6902 | 0.6887 | 0.6586 | 0.7173 |
| B3_Seed42 | clean | Age | 61-75 | Macro Average Precision | 0.4022 | 0.4051 | 0.3606 | 0.4480 |
| B3_Seed42 | clean | Age | >75 | Macro ROC-AUC | 0.6797 | 0.6795 | 0.6447 | 0.7143 |
| B3_Seed42 | clean | Age | >75 | Macro Average Precision | 0.4021 | 0.4110 | 0.3594 | 0.4628 |
| B3_Seed42 | clean | Age | Age_Gap | Max-Min AUC Gap | 0.0570 | 0.0659 | 0.0296 | 0.1062 |
| B3_Seed42 | pgd10 | Sex | Male | Macro ROC-AUC | 0.0185 | 0.0184 | 0.0135 | 0.0232 |
| B3_Seed42 | pgd10 | Sex | Male | Macro Average Precision | 0.1320 | 0.1321 | 0.1181 | 0.1468 |
| B3_Seed42 | pgd10 | Sex | Female | Macro ROC-AUC | 0.0145 | 0.0145 | 0.0108 | 0.0183 |
| B3_Seed42 | pgd10 | Sex | Female | Macro Average Precision | 0.1228 | 0.1233 | 0.1095 | 0.1367 |
| B3_Seed42 | pgd10 | Sex | Sex_Gap | Absolute AUC Gap | 0.0040 | 0.0042 | 0.0002 | 0.0100 |
| B3_Seed42 | pgd10 | Age | <40 | Macro ROC-AUC | 0.0054 | 0.0055 | 0.0022 | 0.0094 |
| B3_Seed42 | pgd10 | Age | <40 | Macro Average Precision | 0.0937 | 0.0947 | 0.0722 | 0.1167 |
| B3_Seed42 | pgd10 | Age | 41-60 | Macro ROC-AUC | 0.0159 | 0.0158 | 0.0115 | 0.0202 |
| B3_Seed42 | pgd10 | Age | 41-60 | Macro Average Precision | 0.1250 | 0.1259 | 0.1088 | 0.1430 |
| B3_Seed42 | pgd10 | Age | 61-75 | Macro ROC-AUC | 0.0198 | 0.0196 | 0.0130 | 0.0260 |
| B3_Seed42 | pgd10 | Age | 61-75 | Macro Average Precision | 0.1415 | 0.1416 | 0.1233 | 0.1604 |
| B3_Seed42 | pgd10 | Age | >75 | Macro ROC-AUC | 0.0191 | 0.0190 | 0.0116 | 0.0268 |
| B3_Seed42 | pgd10 | Age | >75 | Macro Average Precision | 0.1419 | 0.1435 | 0.1248 | 0.1625 |
| B3_Seed42 | pgd10 | Age | Age_Gap | Max-Min AUC Gap | 0.0144 | 0.0160 | 0.0097 | 0.0229 |
| B4_Seed42 | clean | Sex | Male | Macro ROC-AUC | 0.6709 | 0.6706 | 0.6471 | 0.6941 |
| B4_Seed42 | clean | Sex | Male | Macro Average Precision | 0.3555 | 0.3578 | 0.3284 | 0.3855 |
| B4_Seed42 | clean | Sex | Female | Macro ROC-AUC | 0.6303 | 0.6302 | 0.6024 | 0.6573 |
| B4_Seed42 | clean | Sex | Female | Macro Average Precision | 0.3107 | 0.3160 | 0.2823 | 0.3492 |
| B4_Seed42 | clean | Sex | Sex_Gap | Absolute AUC Gap | 0.0406 | 0.0405 | 0.0055 | 0.0766 |
| B4_Seed42 | clean | Age | <40 | Macro ROC-AUC | 0.6702 | 0.6692 | 0.6239 | 0.7153 |
| B4_Seed42 | clean | Age | <40 | Macro Average Precision | 0.2921 | 0.3006 | 0.2410 | 0.3484 |
| B4_Seed42 | clean | Age | 41-60 | Macro ROC-AUC | 0.6816 | 0.6814 | 0.6493 | 0.7122 |
| B4_Seed42 | clean | Age | 41-60 | Macro Average Precision | 0.3442 | 0.3526 | 0.3050 | 0.4036 |
| B4_Seed42 | clean | Age | 61-75 | Macro ROC-AUC | 0.6374 | 0.6363 | 0.6068 | 0.6652 |
| B4_Seed42 | clean | Age | 61-75 | Macro Average Precision | 0.3569 | 0.3597 | 0.3212 | 0.3936 |
| B4_Seed42 | clean | Age | >75 | Macro ROC-AUC | 0.6039 | 0.6037 | 0.5663 | 0.6415 |
| B4_Seed42 | clean | Age | >75 | Macro Average Precision | 0.3229 | 0.3303 | 0.2853 | 0.3749 |
| B4_Seed42 | clean | Age | Age_Gap | Max-Min AUC Gap | 0.0777 | 0.0853 | 0.0418 | 0.1318 |
| B4_Seed42 | pgd10 | Sex | Male | Macro ROC-AUC | 0.2661 | 0.2659 | 0.2459 | 0.2866 |
| B4_Seed42 | pgd10 | Sex | Male | Macro Average Precision | 0.1538 | 0.1546 | 0.1390 | 0.1698 |
| B4_Seed42 | pgd10 | Sex | Female | Macro ROC-AUC | 0.2493 | 0.2496 | 0.2272 | 0.2735 |
| B4_Seed42 | pgd10 | Sex | Female | Macro Average Precision | 0.1421 | 0.1432 | 0.1279 | 0.1580 |
| B4_Seed42 | pgd10 | Sex | Sex_Gap | Absolute AUC Gap | 0.0168 | 0.0188 | 0.0008 | 0.0468 |
| B4_Seed42 | pgd10 | Age | <40 | Macro ROC-AUC | 0.3161 | 0.3159 | 0.2670 | 0.3660 |
| B4_Seed42 | pgd10 | Age | <40 | Macro Average Precision | 0.1258 | 0.1302 | 0.0999 | 0.1582 |
| B4_Seed42 | pgd10 | Age | 41-60 | Macro ROC-AUC | 0.2301 | 0.2303 | 0.2077 | 0.2556 |
| B4_Seed42 | pgd10 | Age | 41-60 | Macro Average Precision | 0.1413 | 0.1429 | 0.1245 | 0.1612 |
| B4_Seed42 | pgd10 | Age | 61-75 | Macro ROC-AUC | 0.2537 | 0.2539 | 0.2314 | 0.2769 |
| B4_Seed42 | pgd10 | Age | 61-75 | Macro Average Precision | 0.1624 | 0.1634 | 0.1436 | 0.1820 |
| B4_Seed42 | pgd10 | Age | >75 | Macro ROC-AUC | 0.2472 | 0.2474 | 0.2095 | 0.2874 |
| B4_Seed42 | pgd10 | Age | >75 | Macro Average Precision | 0.1627 | 0.1660 | 0.1446 | 0.1884 |
| B4_Seed42 | pgd10 | Age | Age_Gap | Max-Min AUC Gap | 0.0859 | 0.0893 | 0.0373 | 0.1441 |

### Paired Differences in Demographic Gaps (B4 - B3 Seed 42)
$$\Delta\text{Gap} = \text{Gap}_{B4} - \text{Gap}_{B3\_S42}$$
| condition | subgroup_type | subgroup | point_estimate | bootstrap_mean | ci_2_5 | ci_97_5 |
| --- | --- | --- | --- | --- | --- | --- |
| clean | Sex | Delta_Sex_Gap | -0.0008 | -0.0002 | -0.0243 | 0.0260 |
| clean | Age | Delta_Age_Gap | 0.0207 | 0.0194 | -0.0228 | 0.0629 |
| pgd10 | Sex | Delta_Sex_Gap | 0.0127 | 0.0146 | -0.0052 | 0.0437 |
| pgd10 | Age | Delta_Age_Gap | 0.0715 | 0.0733 | 0.0203 | 0.1300 |

---

## 7. Statistical & Epistemic Interpretation

### 1. Separation of Sampling Uncertainty vs Random Seed Variance
- The confidence intervals reported here quantify **patient-cluster finite-sample uncertainty conditional on the existing 2,002 validation images**.
- The variation across B3 Seeds 42–46 (Macro ROC-AUC: $0.7054 \pm 0.0017$) represents **training stochasticity** (initialization and batch ordering).
- These two sources of variance must not be conflated. Even when accounting for patient sampling uncertainty (B3 Seed 42 Clean 95% CI: [0.6883, 0.7233]), the paired clean degradation in B4 is unequivocal ($\Delta = -0.0520$, 95% CI: [-0.0647, -0.0394]).

### 2. Epistemic Guardrail: Adversarial Discrimination Remains Non-Viable
- While B4 shows a positive paired shift under PGD-10 attack ($\Delta\text{AUC} = +0.2428$), the resulting PGD-10 Macro ROC-AUC of **0.2595** is severely deficient (random guessing is 0.50).
- This shift cannot be interpreted as successful adversarial robustness. The B4 model underwent positive probability saturation where all predictions are $\ge 0.50$. The modest AUC improvement merely reflects residual ordering within an extremely compressed probability range ($[0.5000, 0.7242]$), not clinically actionable diagnostic power.

### 3. Epistemic Guardrail: Demographic Gap Shrinkage is Not Fairness
- Under PGD-10 attack, the sex and age gaps appear small. However, this is an artifact of **floor collapse**: when overall model discrimination drops to $\approx 0.01$ (B3) or $\approx 0.26$ (B4), subgroup discrimination also collapses, mathematically compressing the difference between subgroups.
- Shrinkage of disparity gaps under catastrophic performance collapse must never be claimed as an improvement in algorithmic fairness.

### 4. Non-Generalizability Caution
- All estimates are internal to the specified 2,002-image CheXpert subset. They do not constitute an external test-set evaluation and cannot be generalized to unseen clinical distributions.

---

## 8. Integrity & Deliverable Manifest

All generated artifacts are archived in `results/statistical_analysis/`:
1. `bootstrap_summary.csv` - Full macro results across all 5 seeds, aggregate, and B4.
2. `bootstrap_per_class.csv` - Complete 5-pathology breakdown.
3. `bootstrap_paired_comparisons.csv` - Exact paired differences on identical resamples.
4. `bootstrap_subgroup_results.csv` - Sex and age subgroup metrics and gap analyses.
5. `bootstrap_configuration.json` - Complete execution environment metadata and input hashes.
6. `bootstrap_run_log.json` - Chunk timing logs and complete numerical bootstrap distributions.
7. `bootstrap_patient_clustered_report.md` - This comprehensive verified scientific report.

**Verification Status:** Cryptographically immutable, deterministic reproducibility confirmed under seed `20261119`.
