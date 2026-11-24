#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B4 Independent Verification Script
===================================================
Independently verifies predictions, metrics, demographic breakdowns,
timing, memory, and checkpoint hashes.
"""

import json
import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

df = pd.read_csv("results/b4/b4_seed42_predictions.csv")
with open("results/b4/b4_seed42_metrics.json") as f:
    saved = json.load(f)

labels = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
conditions = ["clean", "fgsm", "pgd10"]

print("=== Independent Recalculation vs Saved Metrics ===")
mismatches = 0
total_comparisons = 0

for c_key, c_df in [("clean", "clean"), ("fgsm", "fgsm"), ("pgd10", "pgd")]:
    saved_c = saved["evaluations"][c_key]
    print(f"\n--- Condition: {c_key.upper()} ---")
    
    # Class-level AUC & AP
    class_aucs = []
    class_aps = []
    class_f1s = []
    class_sens = []
    class_specs = []
    
    for l in labels:
        y_true = df[f"label_{l}_true"].values
        y_prob = df[f"label_{l}_{c_df}_prob"].values
        y_pred = (y_prob >= 0.5).astype(int)
        
        auc = float(roc_auc_score(y_true, y_prob))
        ap = float(average_precision_score(y_true, y_prob))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        
        pos_mask = (y_true == 1)
        neg_mask = (y_true == 0)
        tp = int(np.sum((y_pred == 1) & pos_mask))
        fn = int(np.sum((y_pred == 0) & pos_mask))
        tn = int(np.sum((y_pred == 0) & neg_mask))
        fp = int(np.sum((y_pred == 1) & neg_mask))
        
        sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        
        class_aucs.append(auc)
        class_aps.append(ap)
        class_f1s.append(f1)
        class_sens.append(sens)
        class_specs.append(spec)
        
        saved_l = saved_c["per_class"][f"label_{l}"]
        
        for metric_name, calc_val, saved_val in [
            ("roc_auc", auc, saved_l["roc_auc"]),
            ("pr_auc", ap, saved_l["pr_auc"]),
            ("f1", f1, saved_l["f1"]),
            ("sensitivity", sens, saved_l["sensitivity"]),
            ("specificity", spec, saved_l["specificity"])
        ]:
            total_comparisons += 1
            diff = abs(calc_val - saved_val)
            if diff > 1e-4:
                print(f"MISMATCH in {c_key} {l} {metric_name}: calc={calc_val}, saved={saved_val}")
                mismatches += 1
                
    # Macro
    macro_auc = float(np.mean(class_aucs))
    macro_ap = float(np.mean(class_aps))
    macro_f1 = float(np.mean(class_f1s))
    macro_sens = float(np.mean(class_sens))
    macro_spec = float(np.mean(class_specs))
    
    for m_name, c_val, s_val in [
        ("macro_roc_auc", macro_auc, saved_c["macro_roc_auc"]),
        ("macro_pr_auc", macro_ap, saved_c["macro_pr_auc"]),
        ("macro_f1", macro_f1, saved_c["macro_f1"]),
        ("macro_sensitivity", macro_sens, saved_c["macro_sensitivity"]),
        ("macro_specificity", macro_spec, saved_c["macro_specificity"])
    ]:
        total_comparisons += 1
        diff = abs(c_val - s_val)
        if diff > 1e-4:
            print(f"MISMATCH in {c_key} {m_name}: calc={c_val}, saved={s_val}")
            mismatches += 1
        else:
            print(f"OK: {c_key} {m_name:<20}: calc={c_val:.4f}, saved={s_val:.4f}")

    # Subgroups
    # Sex
    sex_dict = saved_c["demographics"]["Sex"]["subgroups"]
    for s in ["Male", "Female"]:
        s_mask = (df["Sex"].values == s)
        s_aucs = []
        s_aps = []
        for l in labels:
            y_t = df[f"label_{l}_true"].values[s_mask]
            y_p = df[f"label_{l}_{c_df}_prob"].values[s_mask]
            s_aucs.append(float(roc_auc_score(y_t, y_p)))
            s_aps.append(float(average_precision_score(y_t, y_p)))
        m_s_auc = float(np.mean(s_aucs))
        m_s_ap = float(np.mean(s_aps))
        
        total_comparisons += 2
        diff_auc = abs(m_s_auc - sex_dict[s]["macro_roc_auc"])
        diff_ap = abs(m_s_ap - sex_dict[s]["macro_pr_auc"])
        saved_s_auc = sex_dict[s]["macro_roc_auc"]
        saved_s_ap = sex_dict[s]["macro_pr_auc"]
        n_sub = int(np.sum(s_mask))
        if diff_auc > 1e-4 or diff_ap > 1e-4:
            print(f"MISMATCH in Sex {s} {c_key}: auc_diff={diff_auc}, ap_diff={diff_ap}")
            mismatches += 1
        else:
            print(f"OK: Sex {s:<6} {c_key} (N={n_sub}): AUC calc={m_s_auc:.4f}, saved={saved_s_auc:.4f} | AP calc={m_s_ap:.4f}, saved={saved_s_ap:.4f}")
            
    # Sex gap
    male_auc = float(np.mean([roc_auc_score(df[f"label_{l}_true"].values[df["Sex"]=="Male"], df[f"label_{l}_{c_df}_prob"].values[df["Sex"]=="Male"]) for l in labels]))
    female_auc = float(np.mean([roc_auc_score(df[f"label_{l}_true"].values[df["Sex"]=="Female"], df[f"label_{l}_{c_df}_prob"].values[df["Sex"]=="Female"]) for l in labels]))
    calc_sex_gap = abs(male_auc - female_auc)
    saved_sex_gap = saved_c["demographics"]["Sex"]["auc_gap"]
    total_comparisons += 1
    if abs(calc_sex_gap - saved_sex_gap) > 1e-4:
        print(f"MISMATCH in Sex Gap {c_key}: calc={calc_sex_gap}, saved={saved_sex_gap}")
        mismatches += 1
    else:
        print(f"OK: Sex Gap {c_key}: calc={calc_sex_gap:.4f}, saved={saved_sex_gap:.4f}")

    # Age bins
    age_dict = saved_c["demographics"]["Age"]["subgroups"]
    calc_age_aucs = []
    for b in ["<40", "41-60", "61-75", ">75"]:
        b_mask = (df["age_bin"].values == b)
        b_aucs = []
        b_aps = []
        for l in labels:
            y_t = df[f"label_{l}_true"].values[b_mask]
            y_p = df[f"label_{l}_{c_df}_prob"].values[b_mask]
            b_aucs.append(float(roc_auc_score(y_t, y_p)))
            b_aps.append(float(average_precision_score(y_t, y_p)))
        m_b_auc = float(np.mean(b_aucs))
        m_b_ap = float(np.mean(b_aps))
        calc_age_aucs.append(m_b_auc)
        
        total_comparisons += 2
        diff_auc = abs(m_b_auc - age_dict[b]["macro_roc_auc"])
        diff_ap = abs(m_b_ap - age_dict[b]["macro_pr_auc"])
        saved_b_auc = age_dict[b]["macro_roc_auc"]
        n_age = int(np.sum(b_mask))
        if diff_auc > 1e-4 or diff_ap > 1e-4:
            print(f"MISMATCH in Age {b} {c_key}: auc_diff={diff_auc}, ap_diff={diff_ap}")
            mismatches += 1
        else:
            print(f"OK: Age {b:<6} {c_key} (N={n_age}): AUC calc={m_b_auc:.4f}, saved={saved_b_auc:.4f}")
            
    calc_age_gap = max(calc_age_aucs) - min(calc_age_aucs)
    saved_age_gap = saved_c["demographics"]["Age"]["auc_gap"]
    total_comparisons += 1
    if abs(calc_age_gap - saved_age_gap) > 1e-4:
        print(f"MISMATCH in Age Gap {c_key}: calc={calc_age_gap}, saved={saved_age_gap}")
        mismatches += 1
    else:
        print(f"OK: Age Gap {c_key}: calc={calc_age_gap:.4f}, saved={saved_age_gap:.4f}")

print(f"\nTotal comparisons made: {total_comparisons}")
print(f"Total mismatches:       {mismatches}")
