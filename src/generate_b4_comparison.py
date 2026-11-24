#!/usr/bin/env python3
import json
import os
import numpy as np
import pandas as pd

with open("results/b3/b3_b_seed42_metrics.json") as f:
    b2 = json.load(f)
with open("results/b4/b4_seed42_metrics.json") as f:
    b4 = json.load(f)

b2_clean = b2["evaluations"]["clean"]
b2_fgsm = b2["evaluations"]["fgsm"]
b2_pgd = b2["evaluations"]["pgd10"]

b4_clean = b4["evaluations"]["clean"]
b4_fgsm = b4["evaluations"]["fgsm"]
b4_pgd = b4["evaluations"]["pgd10"]

b2_preds = pd.read_csv("results/b3/b3_b_seed42_predictions.csv")
raw_labels = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
b2_clean_pos = float(np.mean([(b2_preds[f"pred_clean_{c}"]).mean() for c in raw_labels]))
b2_fgsm_pos = float(np.mean([(b2_preds[f"pred_fgsm_{c}"]).mean() for c in raw_labels]))
b2_pgd_pos = float(np.mean([(b2_preds[f"pred_pgd10_{c}"]).mean() for c in raw_labels]))

label_cols = ["label_Atelectasis", "label_Cardiomegaly", "label_Consolidation", "label_Edema", "label_Pleural Effusion"]

comparison = {
    "summary_table": {
        "clean_roc_auc": {"B2_B": b2_clean["macro_roc_auc"], "B4": b4_clean["macro_roc_auc"], "delta": round(b4_clean["macro_roc_auc"] - b2_clean["macro_roc_auc"], 4)},
        "fgsm_roc_auc":  {"B2_B": b2_fgsm["macro_roc_auc"],  "B4": b4_fgsm["macro_roc_auc"],  "delta": round(b4_fgsm["macro_roc_auc"] - b2_fgsm["macro_roc_auc"], 4)},
        "pgd10_roc_auc": {"B2_B": b2_pgd["macro_roc_auc"],   "B4": b4_pgd["macro_roc_auc"],   "delta": round(b4_pgd["macro_roc_auc"] - b2_pgd["macro_roc_auc"], 4)},
        "clean_pr_auc":  {"B2_B": b2_clean["macro_pr_auc"],  "B4": b4_clean["macro_pr_auc"],  "delta": round(b4_clean["macro_pr_auc"] - b2_clean["macro_pr_auc"], 4)},
        "fgsm_pr_auc":   {"B2_B": b2_fgsm["macro_pr_auc"],   "B4": b4_fgsm["macro_pr_auc"],   "delta": round(b4_fgsm["macro_pr_auc"] - b2_fgsm["macro_pr_auc"], 4)},
        "pgd10_pr_auc":  {"B2_B": b2_pgd["macro_pr_auc"],    "B4": b4_pgd["macro_pr_auc"],    "delta": round(b4_pgd["macro_pr_auc"] - b2_pgd["macro_pr_auc"], 4)},
        "clean_pos_pred_rate": {"B2_B": round(b2_clean_pos, 4), "B4": b4_clean["positive_prediction_rate"], "delta": round(b4_clean["positive_prediction_rate"] - b2_clean_pos, 4)},
        "fgsm_pos_pred_rate":  {"B2_B": round(b2_fgsm_pos, 4),  "B4": b4_fgsm["positive_prediction_rate"],  "delta": round(b4_fgsm["positive_prediction_rate"] - b2_fgsm_pos, 4)},
        "pgd10_pos_pred_rate": {"B2_B": round(b2_pgd_pos, 4),   "B4": b4_pgd["positive_prediction_rate"],   "delta": round(b4_pgd["positive_prediction_rate"] - b2_pgd_pos, 4)},
        "clean_f1":      {"B2_B": b2_clean["macro_f1"],       "B4": b4_clean["macro_f1"],       "delta": round(b4_clean["macro_f1"] - b2_clean["macro_f1"], 4)},
        "fgsm_f1":       {"B2_B": b2_fgsm["macro_f1"],        "B4": b4_fgsm["macro_f1"],        "delta": round(b4_fgsm["macro_f1"] - b2_fgsm["macro_f1"], 4)},
        "pgd10_f1":      {"B2_B": b2_pgd["macro_f1"],         "B4": b4_pgd["macro_f1"],         "delta": round(b4_pgd["macro_f1"] - b2_pgd["macro_f1"], 4)},
        "clean_sensitivity": {"B2_B": b2_clean["macro_sensitivity"], "B4": b4_clean["macro_sensitivity"], "delta": round(b4_clean["macro_sensitivity"] - b2_clean["macro_sensitivity"], 4)},
        "pgd10_sensitivity": {"B2_B": b2_pgd["macro_sensitivity"],   "B4": b4_pgd["macro_sensitivity"],   "delta": round(b4_pgd["macro_sensitivity"] - b2_pgd["macro_sensitivity"], 4)},
        "clean_specificity": {"B2_B": b2_clean["macro_specificity"], "B4": b4_clean["macro_specificity"], "delta": round(b4_clean["macro_specificity"] - b2_clean["macro_specificity"], 4)},
        "pgd10_specificity": {"B2_B": b2_pgd["macro_specificity"],   "B4": b4_pgd["macro_specificity"],   "delta": round(b4_pgd["macro_specificity"] - b2_pgd["macro_specificity"], 4)},
        "clean_sex_auc_gap":   {"B2_B": b2_clean["demographics"]["Sex"]["auc_gap"], "B4": b4_clean["demographics"]["Sex"]["auc_gap"], "delta": round(b4_clean["demographics"]["Sex"]["auc_gap"] - b2_clean["demographics"]["Sex"]["auc_gap"], 4)},
        "pgd10_sex_auc_gap":   {"B2_B": b2_pgd["demographics"]["Sex"]["auc_gap"],   "B4": b4_pgd["demographics"]["Sex"]["auc_gap"],   "delta": round(b4_pgd["demographics"]["Sex"]["auc_gap"] - b2_pgd["demographics"]["Sex"]["auc_gap"], 4)},
        "clean_age_auc_gap":   {"B2_B": b2_clean["demographics"]["Age"]["auc_gap"], "B4": b4_clean["demographics"]["Age"]["auc_gap"], "delta": round(b4_clean["demographics"]["Age"]["auc_gap"] - b2_clean["demographics"]["Age"]["auc_gap"], 4)},
        "pgd10_age_auc_gap":   {"B2_B": b2_pgd["demographics"]["Age"]["auc_gap"],   "B4": b4_pgd["demographics"]["Age"]["auc_gap"],   "delta": round(b4_pgd["demographics"]["Age"]["auc_gap"] - b2_pgd["demographics"]["Age"]["auc_gap"], 4)}
    },
    "per_class_pgd10_auc": {
        col: {
            "B2_B": b2_pgd["per_class"][col]["roc_auc"],
            "B4": b4_pgd["per_class"][col]["roc_auc"],
            "delta": round(b4_pgd["per_class"][col]["roc_auc"] - b2_pgd["per_class"][col]["roc_auc"], 4) if (b4_pgd["per_class"][col]["roc_auc"] and b2_pgd["per_class"][col]["roc_auc"]) else None
        } for col in label_cols
    },
    "per_class_clean_auc": {
        col: {
            "B2_B": b2_clean["per_class"][col]["roc_auc"],
            "B4": b4_clean["per_class"][col]["roc_auc"],
            "delta": round(b4_clean["per_class"][col]["roc_auc"] - b2_clean["per_class"][col]["roc_auc"], 4) if (b4_clean["per_class"][col]["roc_auc"] and b2_clean["per_class"][col]["roc_auc"]) else None
        } for col in label_cols
    }
}

with open("results/b4/b4_seed42_comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

print("Saved results/b4/b4_seed42_comparison.json successfully.")
print("\n" + "="*80)
print("FARMUR-CXR: B4 (Fast-AT) vs B2-B (Baseline) SEED 42 COMPARISON")
print("="*80)
for k, v in comparison["summary_table"].items():
    b2_val = str(v["B2_B"])
    b4_val = str(v["B4"])
    delta_val = f"{v['delta']:+.4f}" if v['delta'] is not None else "N/A"
    print(f"{k:<25} | B2-B: {b2_val:<8} | B4: {b4_val:<8} | Delta: {delta_val}")
print("="*80)
print("\nPer-class PGD-10 ROC-AUC:")
for c, v in comparison["per_class_pgd10_auc"].items():
    b2_val = str(v["B2_B"])
    b4_val = str(v["B4"])
    delta_val = f"{v['delta']:+.4f}" if v['delta'] is not None else "N/A"
    print(f"  {c:<25} | B2-B: {b2_val:<8} | B4: {b4_val:<8} | Delta: {delta_val}")
print("\nPer-class Clean ROC-AUC:")
for c, v in comparison["per_class_clean_auc"].items():
    b2_val = str(v["B2_B"])
    b4_val = str(v["B4"])
    delta_val = f"{v['delta']:+.4f}" if v['delta'] is not None else "N/A"
    print(f"  {c:<25} | B2-B: {b2_val:<8} | B4: {b4_val:<8} | Delta: {delta_val}")
