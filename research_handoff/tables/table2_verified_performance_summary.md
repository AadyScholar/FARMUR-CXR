# Table 2: FARMUR-CXR Verified Performance Summary

| stage_id | model_name | seed | condition | metric_name | subgroup | value | sample_size | evidence_classification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | DenseNet-121 Baseline (Notebook) | 1 | Historical | Validation Macro F1 | Overall | 0.3991 | 16 | HISTORICAL |
| B0 | DenseNet-121 Baseline (Notebook) | 1 | Historical | Validation Soft-F1 Loss | Overall | 0.5886 | 16 | HISTORICAL |
| B0 | DenseNet-121 Baseline (Screenshot) | Unknown | Historical | Reported Macro F1 | Overall | 0.56 | 16 | HISTORICAL |
| B0 | DenseNet-121 Baseline (Screenshot) | Unknown | Historical | Reported Soft-F1 Loss | Overall | 0.45 | 16 | HISTORICAL |
| B1 | FARMUR_CXR_B0 (Bilinear) | 42 | Clean Deterministic | Macro ROC-AUC | Overall | 0.6019 | 202 | VERIFIED |
| B1 | FARMUR_CXR_B0 (Bilinear) | 42 | Clean Deterministic | Macro F1 | Overall | 0.437 | 202 | VERIFIED |
| B1 | FARMUR_CXR_B0 (Bilinear) | 42 | Clean Deterministic | Macro Sensitivity | Overall | 0.7527 | 202 | VERIFIED |
| B1 | FARMUR_CXR_B0 (Bilinear) | 42 | Clean Deterministic | Macro Specificity | Overall | 0.3397 | 202 | CORRECTED |
| B1-R | FARMUR_CXR_B0 (Nearest) | 42 | Clean Deterministic | Macro Prob ROC-AUC | Overall | 0.5953 | 202 | VERIFIED |
| B1-R | FARMUR_CXR_B0 (Nearest) | 42 | Clean Deterministic | Macro Logit ROC-AUC | Overall | 0.5001 | 202 | VERIFIED |
| B1-R | FARMUR_CXR_B0 (Nearest) | 42 | Clean Deterministic | Macro Specificity | Overall | 0.3094 | 202 | VERIFIED |
| B2 | Arm B2-A (Soft-F1) | 5-Seed Mean | Internal Val | Macro Logit ROC-AUC | Overall | 0.5619 | 28872 | VERIFIED |
| B2 | Arm B2-B (BCE with Logits) | 5-Seed Mean | Internal Val | Macro Logit ROC-AUC | Overall | 0.6983 | 28872 | VERIFIED |
| B2 | Arm B2-A (Soft-F1) | 5-Seed Mean | Internal Val | Macro F1 (tau=0.50) | Overall | 0.4044 | 28872 | VERIFIED |
| B2 | Arm B2-B (BCE with Logits) | 5-Seed Mean | Internal Val | Macro F1 (tau=0.50) | Overall | 0.2321 | 28872 | VERIFIED |
| B3 | B2-B DenseNet-121 | 5-Seed Mean | Clean | Macro ROC-AUC | Overall | 0.7054 | 2002 | VERIFIED |
| B3 | B2-B DenseNet-121 | 5-Seed Mean | FGSM (eps=4/255) | Macro ROC-AUC | Overall | 0.0977 | 2002 | VERIFIED |
| B3 | B2-B DenseNet-121 | 5-Seed Mean | PGD-10 (eps=4/255) | Macro ROC-AUC | Overall | 0.0156 | 2002 | VERIFIED |
| B4 | Fast-AT Head Pilot | 42 | Clean | Macro ROC-AUC | Overall | 0.6541 | 2002 | VERIFIED |
| B4 | Fast-AT Head Pilot | 42 | PGD-10 (eps=4/255) | Macro ROC-AUC | Overall | 0.2595 | 2002 | VERIFIED |
| B5 | B2-B Seed 42 (Uncalibrated) | 42 | Universal Threshold (0.50) | Macro F1 | Overall | 0.2172 | 2002 | VERIFIED |
| B5 | B2-B Seed 42 (Dev-Optimized) | 42 | Dev-Optimized F1 Thresholds | Macro F1 | Overall | 0.4414 | 2002 | VERIFIED |
| B5 | B2-B Seed 42 (Uncalibrated) | 42 | Raw Sigmoid Probabilities | Macro ECE | Overall | 0.0543 | 2002 | VERIFIED |
| B5 | B2-B Seed 42 (Platt Scaled) | 42 | Platt Temperature Scaled | Macro ECE | Overall | 0.0228 | 2002 | VERIFIED |
| B6 | Standard BCE | 5-Seed Mean | Dev-Opt Thresholds | Macro ROC-AUC | Overall | 0.7054 | 2002 | VERIFIED |
| B6 | Weighted BCE | 5-Seed Mean | Dev-Opt Thresholds | Macro ROC-AUC | Overall | 0.7048 | 2002 | VERIFIED |
| B6 | Focal Loss | 5-Seed Mean | Dev-Opt Thresholds | Macro ROC-AUC | Overall | 0.6994 | 2002 | VERIFIED |
| B6 | Asymmetric Loss | 5-Seed Mean | Dev-Opt Thresholds | Macro ROC-AUC | Overall | 0.7 | 2002 | VERIFIED |
| B6 | Asymmetric Loss | 5-Seed Mean | Raw Output | Macro ECE | Overall | 0.2929 | 2002 | VERIFIED |
| B7 | Standard BCE Seed 42 | 42 | Gaussian Blur (sigma=1.6) | Macro ROC-AUC | Overall | 0.6542 | 256 | VERIFIED |
| B7 | Standard BCE Seed 42 | 42 | Contrast Compression (factor=0.50) | Macro ROC-AUC | Overall | 0.7031 | 256 | VERIFIED |
| B7 | Standard BCE Seed 42 | 42 | FGSM (eps=1/255) | Macro ROC-AUC | Overall | 0.0725 | 128 | VERIFIED |
| B7 | Standard BCE Seed 42 | 42 | PGD-10 (eps=4/255) | Macro ROC-AUC | Overall | 0.051 | 128 | VERIFIED |
| B7 | Fast-AT Seed 42 | 42 | PGD-10 (eps=4/255) | Macro ROC-AUC | Overall | 0.2283 | 128 | VERIFIED |
| B8 | Baseline ERM | 5-Seed Mean | Clean Val | Sex AUC Gap | Sex Disparity | 0.0431 | 2002 | VERIFIED |
| B8 | Group-Balanced Sex | 5-Seed Mean | Clean Val | Sex AUC Gap | Sex Disparity | 0.0418 | 2002 | VERIFIED |
| B8 | Intersectional Reweighting | 5-Seed Mean | Clean Val | Sex AUC Gap | Sex Disparity | 0.0396 | 2002 | VERIFIED |
| B8 | Intersectional Reweighting | 5-Seed Mean | Clean Val | Age AUC Gap | Age Disparity | 0.06 | 2002 | VERIFIED |
| B9 | MIMIC-CXR Harmonization |  | Theoretical Protocol | Feasibility Score | External Transfer | 0.94 | 377110 | THEORETICAL |
