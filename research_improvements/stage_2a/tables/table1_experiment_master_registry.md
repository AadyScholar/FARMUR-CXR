# Table 1: FARMUR-CXR Master Experiment Registry

| Stage ID | Description | Cohort | Model / Head | Primary Metric | Status |
| --- | --- | --- | --- | --- | --- |
| B0 | Historical Baseline Model | CheXpert Training Set (Unconstrained) | DenseNet-121 (Keras 2 Sigmoid) | Macro F1 = 0.3991 (Saved notebook) | HISTORICAL_ARCHIVE |
| B1 | Standardized PyTorch Baseline | CheXpert valid.csv (N=202) | DenseNet-121 (Frozen Backbone + Sigmoid) | Macro ROC-AUC = 0.6019, F1 = 0.4370 | VERIFIED_EMPIRICAL |
| B2 | 5-Seed Loss Comparison (Soft-F1 vs BCE) | Patient-partitioned validation set | Linear Head on Frozen DenseNet | BCE (0.6983) > Soft-F1 (0.5619), p=0.0027 | VERIFIED_EMPIRICAL |
| B3 | Adversarial Robustness Baseline | Core Cohort (N=2,002) | B2-B Model under FGSM / PGD-10 | Corrupted attack objective (double-sigmoid) | QUALIFIED_ATTACK_DEFECT |
| B4 | Fast Adversarial Training Pilot | N=3,200 Train, N=2,002 Eval | Fast-AT Linear Head on Frozen DenseNet | Clean AUC = 0.6541, PGD-10 AUC = 0.2595 | QUALIFIED_IMPLEMENTATION_ERROR |
| B5 | Calibration & Threshold Optimization | N=26,870 Dev, N=2,002 Eval | B2-B Model with Platt / Isotonic Scaling | Optimal F1 = 0.4414 (Default F1 = 0.3941) | VERIFIED_EMPIRICAL |
| B6 | Advanced Loss Exploration (5 seeds) | Core Cohort (N=2,002) | Weighted BCE, Focal Loss, ASL | BCE (0.7054) superior; Focal/ASL degrade ECE | VERIFIED_EMPIRICAL |
| B7 | Comprehensive Multi-Perturbation Stress | N=244 (Corruptions/FGSM), N=128 (PGD-10) | Linear Logit Model Evaluation | Clean AUC = 0.7066, FGSM = 0.0641, PGD = 0.0510 | VERIFIED_EMPIRICAL |
| B8 | Demographic Fairness Mitigation | Core Cohort (N=2,002) | Group-balanced Sample Reweighting | Sex gap reduced from 0.0431 to 0.0396 (p=0.0054) | VERIFIED_EMPIRICAL |
| B9 | External Validation Feasibility | MIMIC-CXR-JPG & Multi-center metadata | In-silico taxonomic harmonization protocol | Feasibility score = 0.94 / 1.00 | THEORETICAL_UNTESTED_ON_PIXELS |
