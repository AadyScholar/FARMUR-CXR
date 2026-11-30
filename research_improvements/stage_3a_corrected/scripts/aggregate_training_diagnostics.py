#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A-P0 Training Results & Stability Diagnostics Aggregator
===========================================================================
Reads the Model C and Model D training logs, dev diagnostics, and summary JSONs
to generate:
- research_improvements/stage_3a_corrected/CORRECTED_TRAINING_RESULTS.csv
- research_improvements/stage_3a_corrected/FEATURE_AND_GRADIENT_DIAGNOSTICS.csv
"""

import os
import json
import numpy as np
import pandas as pd

STAGE_DIR = "research_improvements/stage_3a_corrected"
MANIFESTS_DIR = os.path.join(STAGE_DIR, "manifests")


def main():
    summary_rows = []
    diag_frames = []

    for m_type, m_name in [
        ("C", "Unfrozen DenseNet-121 + BCE (Stage 3A-P0)"),
        ("D", "Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)")
    ]:
        sum_path = os.path.join(MANIFESTS_DIR, f"model_{m_type}_corrected_seed42_summary.json")
        log_path = os.path.join(MANIFESTS_DIR, f"model_{m_type}_corrected_seed42_training_log.csv")
        dev_path = os.path.join(MANIFESTS_DIR, f"model_{m_type}_corrected_seed42_dev_diagnostics.csv")

        with open(sum_path, "r") as f:
            s = json.load(f)
        df_log = pd.read_csv(log_path)
        df_dev = pd.read_csv(dev_path)

        train_step_sec = float(df_log["step_time_sec"].sum())
        ep1 = df_log[df_log["epoch"] == 1]
        ep2 = df_log[df_log["epoch"] == 2]

        summary_rows.append({
            "model_id": s["model_id"],
            "model_name": m_name,
            "seed": s["seed"],
            "objective": s["objective"],
            "optimizer": s["optimizer"],
            "head_lr": s["head_lr"],
            "backbone_lr": s["backbone_lr"],
            "trainable_params": s["trainable_params"],
            "epochs": s["epochs"],
            "total_steps": s["total_steps"],
            "training_steps_runtime_sec": round(train_step_sec, 2),
            "training_steps_runtime_min": round(train_step_sec / 60.0, 2),
            "total_wall_runtime_sec": s["total_runtime_sec"],
            "total_wall_runtime_min": s["total_runtime_min"],
            "peak_rss_mb": s["peak_rss_mb"],
            "epoch1_mean_clean_loss": round(float(ep1["clean_loss"].mean()), 6),
            "epoch1_mean_adv_loss": round(float(ep1["adv_loss"].mean()), 6) if m_type == "D" else None,
            "epoch1_mean_total_loss": round(float(ep1["total_loss"].mean()), 6),
            "epoch2_mean_clean_loss": round(float(ep2["clean_loss"].mean()), 6),
            "epoch2_mean_adv_loss": round(float(ep2["adv_loss"].mean()), 6) if m_type == "D" else None,
            "epoch2_mean_total_loss": round(float(ep2["total_loss"].mean()), 6),
            "mean_head_grad_norm": round(float(df_log["head_grad_norm"].mean()), 6),
            "mean_backbone_grad_norm": round(float(df_log["backbone_grad_norm"].mean()), 6),
            "max_adv_delta_linf": round(float(df_log["adv_delta_linf"].max()), 6) if m_type == "D" else 0.0,
            "final_dev_clean_roc_auc": s["final_dev_clean_roc_auc"],
            "final_dev_pgd10_roc_auc": s["final_dev_pgd10_roc_auc"],
            "final_dev_logit_std": s["final_dev_logit_std"],
            "final_dev_gap_feat_var": s["final_dev_gap_feat_var"],
            "final_checkpoint_sha256": s["final_checkpoint_sha256"]
        })

        # Merge 50-step window batch gradient/loss/variance stats into dev_diagnostics
        window_rows = []
        for _, row in df_dev.iterrows():
            st = int(row["global_step"])
            if st == 0:
                w = df_log.iloc[:1]
                row_dict = row.to_dict()
                row_dict.update({
                    "window_clean_loss": None,
                    "window_adv_loss": None,
                    "window_total_loss": None,
                    "window_head_grad_norm": None,
                    "window_backbone_grad_norm": None,
                    "window_adv_delta_linf_max": None
                })
            else:
                w = df_log[(df_log["global_step"] > st - 50) & (df_log["global_step"] <= st)]
                row_dict = row.to_dict()
                row_dict.update({
                    "window_clean_loss": round(float(w["clean_loss"].mean()), 6),
                    "window_adv_loss": round(float(w["adv_loss"].mean()), 6) if m_type == "D" else None,
                    "window_total_loss": round(float(w["total_loss"].mean()), 6),
                    "window_head_grad_norm": round(float(w["head_grad_norm"].mean()), 6),
                    "window_backbone_grad_norm": round(float(w["backbone_grad_norm"].mean()), 6),
                    "window_adv_delta_linf_max": round(float(w["adv_delta_linf"].max()), 6) if m_type == "D" else 0.0
                })
            window_rows.append(row_dict)
        diag_frames.append(pd.DataFrame(window_rows))

    df_sum = pd.DataFrame(summary_rows)
    out_sum = os.path.join(STAGE_DIR, "CORRECTED_TRAINING_RESULTS.csv")
    df_sum.to_csv(out_sum, index=False)

    df_diag = pd.concat(diag_frames, ignore_index=True)
    out_diag = os.path.join(STAGE_DIR, "FEATURE_AND_GRADIENT_DIAGNOSTICS.csv")
    df_diag.to_csv(out_diag, index=False)

    print(f"Saved: {out_sum}")
    print(f"Saved: {out_diag}")
    print(df_sum[["model_id", "training_steps_runtime_min", "epoch1_mean_total_loss", "epoch2_mean_total_loss", "final_dev_clean_roc_auc", "final_dev_pgd10_roc_auc", "final_dev_logit_std", "final_dev_gap_feat_var"]].to_string(index=False))


if __name__ == "__main__":
    main()
