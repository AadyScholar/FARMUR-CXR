# FARMUR-CXR — Stage 2D: Research Findings, Scientific Scope, and Methodological Limitations

This document presents the scientifically defensible conclusions and explicit boundary conditions of the FARMUR-CXR research project, establishing rigorous qualifications for all claims made in the final Master Research Report.

---

## 1. Authoritative Research Findings (Supported by Primary Evidence)

### Finding 1: Clean Discrimination is Similar Between Tested Models
- **Observation:** Across 5 independent physical training replications (Seeds 42–46) evaluated on the 2,002-radiograph test cohort, Macro ROC-AUC was $0.7054 \pm 0.0019$ for Model A (Baseline) and $0.7053 \pm 0.0016$ for Model B (Fast-AT).
- **Statistical Evidence:** The paired difference was $\Delta = -0.000100 \pm 0.001007$ (paired $t = -0.2219, p = 0.83523$; exact Wilcoxon signed-rank $p = 1.0000$).
- **Scientific Qualification:** The lack of a statistically significant difference ($p = 0.84$) indicates that within the statistical power of a 5-seed study on 2,002 images, Fast-AT did not impair clean discrimination. However, a non-significant $p$-value does not mathematically prove absolute identity or formal equivalence in the absence of an a priori validated bioequivalence trial design. Clean discrimination between the two models is described as **statistically indistinguishable and practically identical**.
- **Precision-Recall Discrimination:** Macro PR-AUC exhibited a small difference: $0.3860 \pm 0.0018$ (Baseline) vs. $0.3830 \pm 0.0011$ (Fast-AT), $\Delta = -0.003020 \pm 0.000858$ (paired $t = -7.8661, p = 0.00141$). Due to very small cross-seed variance ($\text{SD} = 0.00086$), this $0.3\%$ relative difference is statistically detectable, but practically negligible.

### Finding 2: Model-Specific Thresholds Substantially Reduce the Apparent F1 Deficit
- **Observation:** Evaluating Model B with Model A’s non-calibrated baseline thresholds produced an apparent F1 drop ($0.4414 \to 0.4271, \Delta = -0.0143$).
- **Resolution:** When each model is evaluated under thresholds independently optimized on the patient-disjoint development cohort ($N=26,870$), Model B achieves a clean Macro F1 of **$0.4410$** on Seed 42 and **$0.4399 \pm 0.0032$** across all 5 seeds (compared to Baseline $0.4414 \pm 0.0030$).
- **Statistical Evidence:** Paired $t$-test confirms no statistically significant difference in clean decision utility under model-specific thresholds ($\Delta = -0.001500 \pm 0.002273, t = -1.4758, p = 0.21402$; Wilcoxon $p = 0.3125$).
- **Scientific Qualification:** Pre-specified absolute margins (such as $|\Delta| \le 0.005$) represent empirical project criteria, not externally validated regulatory or clinical equivalence standards. The evidence establishes that threshold mismatch was the primary driver of historical F1 reduction.

### Finding 3: Calibration Improves Numerically, but Statistical Support is Limited
- **Observation:** Expected Calibration Error (ECE across 10 bins) dropped from $0.0543 \pm 0.0217$ in Baseline to **$0.0306 \pm 0.0036$** in Fast-AT — representing a **43.6% numerical reduction in calibration error** and an 83.4% reduction in cross-seed variance.
- **Statistical Evidence:** Paired $t$-test yields $\Delta = -0.023740 \pm 0.023850, t = -2.2258, p = 0.090031$; Wilcoxon signed-rank $p = 0.06250$.
- **Scientific Qualification:** Because $p = 0.0900 > 0.05$, this observed calibration improvement cannot be claimed as formally statistically significant at the conventional 5% significance level. It is properly characterized as an **encouraging numerical trend and variance reduction with limited statistical support**.

### Finding 4: The Tested Head-Only Fast-AT Procedure Does Not Confer Adversarial Robustness
- **Observation:** On the standardized 500-radiograph subset, both models collapse catastrophically under white-box pixel perturbations ($\epsilon = 4/255$):
  - **Clean:** Baseline AUC $0.7035 \pm 0.0039$ vs. Fast-AT AUC $0.7014 \pm 0.0025$ ($p = 0.1348$).
  - **FGSM ($\epsilon = 4/255$):** Baseline AUC $0.0659 \pm 0.0058$ vs. Fast-AT AUC $0.0573 \pm 0.0034$.
  - **PGD-10 ($\epsilon = 4/255, \alpha = 1/255$):** Baseline AUC $0.0536 \pm 0.0057$ vs. Fast-AT AUC $0.0461 \pm 0.0028$.
- **Statistical Evidence:** Under matched 5-seed attacks, the Fast-AT arm actually yields **slightly lower attacked AUC** than the baseline:
  - FGSM paired difference: $\Delta = -0.008540 \pm 0.002824$ (paired $t = -6.7629, p = 0.00249$).
  - PGD-10 paired difference: $\Delta = -0.007460 \pm 0.003139$ (paired $t = -5.3142, p = 0.00603$).
- **Scientific Qualification:** Fast Adversarial Training restricted to the linear head fails to confer white-box adversarial robustness. Under white-box gradient ascent, Fast-AT models perform slightly worse than unregularized baselines, likely because head training slightly steepens the loss surface around clean representations.

---

## 2. Distinguishing Empirical Observations from Proposed Explanations

| Aspect | Empirical Observation (Fact) | Proposed Scientific Explanation (Hypothesis) |
| :--- | :--- | :--- |
| **White-Box Attack Failure** | Both Baseline and Fast-AT models collapse to $\text{AUC} \le 0.066$ under FGSM and $\text{AUC} \le 0.054$ under PGD-10. | Freezing the 121-layer DenseNet trunk prevents convolutional filters from adapting to pixel perturbations. Input-space gradient ascent perturbs the images, propagating through frozen layers and shifting latent feature vectors into unmodeled regions where the 5-neuron linear head cannot compensate. |
| **Lower Attacked AUC for Fast-AT** | Fast-AT yields $0.0085$ lower FGSM AUC ($p=0.0025$) and $0.0075$ lower PGD AUC ($p=0.0060$) than Baseline. | Adversarial training on the linear head increases gradient norm around the decision boundary, making the linear head more sensitive to latent feature shifts induced by input-space perturbations. |
| **B2 Logit vs. Prob AUC Discrepancy** | Soft-F1 reports 0.5619 on logits and 0.5818 on probabilities; BCE reports 0.6983 on both. | Soft-F1 gradient explosion drove logits for Atelectasis and Pleural Effusion to $> +22.0$, forcing $>99.5\%$ of probabilities to saturate to exact float32 $1.0$. This collapsed probability rank discrimination to $0.5000$, pulling macro AUC toward random chance. |
| **Sensitivity Improvement** | Fast-AT improves clean sensitivity from $0.6740$ to $0.6879$ ($\Delta = +0.0139, p = 0.00081$). | Mixing adversarial examples during training acts as an implicit data augmentation and regularization mechanism that broadens the decision boundary around minority positive clusters. |

---

## 3. Explicit Project Limitations and Scope Boundaries

1. **Architectural Boundary:**
   - All empirical findings in Stage 2 apply specifically to a **frozen DenseNet-121 feature extractor with a single trainable linear classification head**.
   - These experiments **do not prove** that no frozen-backbone defense could ever succeed under alternative paradigms (e.g., nonlinear adapter layers, latent feature defense, randomized smoothing, or certified robust representations). The conclusions must be explicitly scoped to **linear head-only Fast-AT**.

2. **Under-Resourced Prototype Scope (Not Clinical Readiness):**
   - The models achieve a clean Macro ROC-AUC of $\sim 0.705$ on downsampled $224 \times 224$ radiographs trained on 3,200 images.
   - This performance represents an academic proof-of-concept under strict computational resource constraints (Apple M1, 8 GB unified memory). It **does not establish clinical readiness** or suitability for diagnostic deployment, where production systems typically require full-resolution inputs ($1024 \times 1024$), complete multi-institutional training cohorts ($>200,000$ images), and higher discrimination ($\text{AUC} > 0.85$).

3. **Demographic Fairness Scope:**
   - Demographic fairness evaluations (Sex and Age subgroup analyses) were conducted using metadata available in CheXpert.
   - Fairness improvements achieved in Stage B8 were derived through **post-hoc threshold adjustments** (group-specific operating points), not by altering the underlying latent representations.

4. **External Generalizability (Stage B9):**
   - Stage B9 is verified as a theoretical protocol and harmonization framework. No external radiographs (MIMIC-CXR, PadChest) were downloaded or evaluated due to hardware and local storage boundaries.
   - The research cannot claim empirical generalizability across diverse hospital systems or imaging hardware.
