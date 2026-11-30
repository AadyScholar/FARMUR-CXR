#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2C Publication Figures Generator
==================================================
Academic B.Tech Project: Fairness-Aware and Robust Multi-label CXR Classification

Generates 4 high-resolution (300 DPI) publication figures directly from
verified Stage 2C empirical outputs:
- fig1_five_seed_robustness.png (Clean, FGSM, PGD-10 across 5 seeds for Model A vs B)
- fig2_threshold_decision_utility.png (F1 curves across threshold sweeps & comparison)
- fig3_per_class_5seed_vulnerability.png (Per-class degradation under attack)
- fig4_paired_differences_forest.png (Forest plot of paired differences across seeds)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_DIR = "research_improvements/stage_2c"
FIGS_DIR = os.path.join(OUTPUT_DIR, "figures")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})

def plot_fig1_multiseed_robustness():
    csv_path = os.path.join(OUTPUT_DIR, "FIVE_SEED_ADVERSARIAL_RESULTS.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping Fig 1: {csv_path} not ready yet.")
        return

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    conditions = ["CLEAN", "FGSM", "PGD"]
    x = np.arange(len(conditions))
    width = 0.35

    # Group by condition and model
    summary = df.groupby(["condition", "model_id"])[["macro_roc_auc", "macro_pr_auc"]].agg(["mean", "std"]).loc[conditions]

    mean_a_auc = summary.xs("ModelA", level="model_id")["macro_roc_auc"]["mean"].values
    std_a_auc = summary.xs("ModelA", level="model_id")["macro_roc_auc"]["std"].values
    mean_b_auc = summary.xs("ModelB", level="model_id")["macro_roc_auc"]["mean"].values
    std_b_auc = summary.xs("ModelB", level="model_id")["macro_roc_auc"]["std"].values

    # Panel A: ROC-AUC
    rects1 = axes[0].bar(x - width/2, mean_a_auc, width, yerr=std_a_auc, capsize=4,
                         label="Model A (B2-B Baseline, N=5)", color="#2b5c8f", alpha=0.85, edgecolor="black")
    rects2 = axes[0].bar(x + width/2, mean_b_auc, width, yerr=std_b_auc, capsize=4,
                         label="Model B (Corrected Fast-AT, N=5)", color="#d95f02", alpha=0.85, edgecolor="black")

    axes[0].set_ylabel("Macro ROC-AUC (Mean ± Sample SD)")
    axes[0].set_title("(A) Five-Seed Robustness: Discrimination under Attack")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Clean X-rays", "FGSM (ε=4/255)", "PGD-10 (ε=4/255)"])
    axes[0].set_ylim(0.0, 0.85)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none")

    for rect in rects1:
        h = rect.get_height()
        axes[0].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        axes[0].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: PR-AUC
    mean_a_ap = summary.xs("ModelA", level="model_id")["macro_pr_auc"]["mean"].values
    std_a_ap = summary.xs("ModelA", level="model_id")["macro_pr_auc"]["std"].values
    mean_b_ap = summary.xs("ModelB", level="model_id")["macro_pr_auc"]["mean"].values
    std_b_ap = summary.xs("ModelB", level="model_id")["macro_pr_auc"]["std"].values

    rects3 = axes[1].bar(x - width/2, mean_a_ap, width, yerr=std_a_ap, capsize=4,
                         label="Model A (B2-B Baseline, N=5)", color="#2b5c8f", alpha=0.85, edgecolor="black")
    rects4 = axes[1].bar(x + width/2, mean_b_ap, width, yerr=std_b_ap, capsize=4,
                         label="Model B (Corrected Fast-AT, N=5)", color="#d95f02", alpha=0.85, edgecolor="black")

    axes[1].set_ylabel("Macro PR-AUC (Average Precision)")
    axes[1].set_title("(B) Five-Seed Robustness: Precision-Recall under Attack")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Clean X-rays", "FGSM (ε=4/255)", "PGD-10 (ε=4/255)"])
    axes[1].set_ylim(0.0, 0.50)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none")

    for rect in rects3:
        h = rect.get_height()
        axes[1].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for rect in rects4:
        h = rect.get_height()
        axes[1].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig1_five_seed_robustness.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig2_threshold_decision_utility():
    sweep_csv = os.path.join(OUTPUT_DIR, "B4_DEV_THRESHOLD_SWEEP.csv")
    comp_csv = os.path.join(OUTPUT_DIR, "B4_THRESHOLD_COMPARISON.csv")
    if not os.path.exists(sweep_csv) or not os.path.exists(comp_csv):
        print("Skipping Fig 2: Sweep CSV not found.")
        return

    df_sweep = pd.read_csv(sweep_csv)
    df_comp = pd.read_csv(comp_csv)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)

    # Panel A: Threshold Sweeps across Pathologies
    classes = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]

    for c_idx, c_name in enumerate(classes):
        sub = df_sweep[df_sweep["class_name"] == c_name]
        axes[0].plot(sub["threshold"], sub["f1"], label=c_name, color=colors[c_idx], lw=2.0)

    axes[0].set_xlabel("Decision Threshold (τ)")
    axes[0].set_ylabel("Macro F1 Score on Development Set")
    axes[0].set_title("(A) Fast-AT Development F1 vs. Threshold (N=26,870)")
    axes[0].set_xlim(0.0, 0.8)
    axes[0].set_ylim(0.0, 0.70)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none")

    # Panel B: Three-way comparison
    strat_labels = ["Universal 0.50", "Common B5", "Model-Specific Opt"]
    m_a_f1 = [df_comp[df_comp["comparison"].str.startswith("1") & (df_comp["model"].str.contains("Model A"))]["macro_f1"].iloc[0],
              df_comp[df_comp["comparison"].str.startswith("2") & (df_comp["model"].str.contains("Model A"))]["macro_f1"].iloc[0],
              df_comp[df_comp["comparison"].str.startswith("3.") & (df_comp["model"].str.contains("Model A"))]["macro_f1"].iloc[0]]

    m_b_f1 = [df_comp[df_comp["comparison"].str.startswith("1") & (df_comp["model"].str.contains("Model B"))]["macro_f1"].iloc[0],
              df_comp[df_comp["comparison"].str.startswith("2") & (df_comp["model"].str.contains("Model B"))]["macro_f1"].iloc[0],
              df_comp[df_comp["comparison"].str.startswith("3.") & (df_comp["model"].str.contains("Model B"))]["macro_f1"].iloc[0]]

    x = np.arange(len(strat_labels))
    width = 0.35

    r1 = axes[1].bar(x - width/2, m_a_f1, width, label="Model A Baseline", color="#2b5c8f", alpha=0.85, edgecolor="black")
    r2 = axes[1].bar(x + width/2, m_b_f1, width, label="Model B Fast-AT", color="#d95f02", alpha=0.85, edgecolor="black")

    axes[1].set_ylabel("Macro F1 Score on Core Evaluation Cohort")
    axes[1].set_title("(B) Decision Utility: Universal vs. Shared vs. Specific Thresholds")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(strat_labels)
    axes[1].set_ylim(0.0, 0.55)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none")

    for rect in r1:
        h = rect.get_height()
        axes[1].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for rect in r2:
        h = rect.get_height()
        axes[1].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig2_threshold_decision_utility.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig3_per_class():
    csv_path = os.path.join(OUTPUT_DIR, "PER_CLASS_RESULTS.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping Fig 3: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)

    classes = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    summary = df.groupby(["class_name", "model_id"])[["roc_auc", "f1_devopt"]].mean().loc[classes]

    x = np.arange(len(classes))
    width = 0.35

    a_auc = summary.xs("ModelA", level="model_id")["roc_auc"].values
    b_auc = summary.xs("ModelB", level="model_id")["roc_auc"].values

    axes[0].bar(x - width/2, a_auc, width, label="Model A Baseline", color="#2b5c8f", alpha=0.85, edgecolor="black")
    axes[0].bar(x + width/2, b_auc, width, label="Model B Fast-AT", color="#d95f02", alpha=0.85, edgecolor="black")
    axes[0].set_ylabel("Clean ROC-AUC (5-Seed Mean)")
    axes[0].set_title("(A) Pathology-Specific Discrimination (N=2,002)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, rotation=15)
    axes[0].set_ylim(0.0, 0.85)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none")

    a_f1 = summary.xs("ModelA", level="model_id")["f1_devopt"].values
    b_f1 = summary.xs("ModelB", level="model_id")["f1_devopt"].values

    axes[1].bar(x - width/2, a_f1, width, label="Model A Baseline", color="#2b5c8f", alpha=0.85, edgecolor="black")
    axes[1].bar(x + width/2, b_f1, width, label="Model B Fast-AT", color="#d95f02", alpha=0.85, edgecolor="black")
    axes[1].set_ylabel("Clean Macro F1 (Dev-Optimized, 5-Seed Mean)")
    axes[1].set_title("(B) Pathology-Specific Decision F1 Parity")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes, rotation=15)
    axes[1].set_ylim(0.0, 0.75)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig3_per_class_5seed_vulnerability.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig4_forest_plot():
    csv_path = os.path.join(OUTPUT_DIR, "FIVE_SEED_STATISTICS.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping Fig 4: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)

    y_pos = np.arange(len(df))
    metrics = df["metric"].tolist()
    diffs = df["mean_difference"].values
    sds = df["sd_difference"].values

    # 95% t-confidence intervals across N=5 seeds: t_crit for df=4 is 2.776
    ci_half = 2.776 * (sds / np.sqrt(5))

    for i in range(len(df)):
        col = "#d95f02" if df["statistically_significant_005"].iloc[i] else "#2b5c8f"
        ax.errorbar(diffs[i], y_pos[i], xerr=[[ci_half[i]], [ci_half[i]]], fmt="o",
                    color=col, ecolor=col, elinewidth=2.5, capsize=5, capthick=1.5, markersize=8)

        p_txt = f"p={df['paired_t_pvalue'].iloc[i]:.4f}" if df['paired_t_pvalue'].iloc[i] > 0 else "p<0.0001"
        ax.annotate(f"Δ={diffs[i]:+.4f} (95% CI: [{diffs[i]-ci_half[i]:+.4f}, {diffs[i]+ci_half[i]:+.4f}]) | {p_txt}",
                    xy=(max(diffs[i] + ci_half[i], diffs[i]) + 0.005, y_pos[i]),
                    va="center", fontsize=8.5, fontweight="bold" if df["statistically_significant_005"].iloc[i] else "normal")

    ax.axvline(x=0, color="red", ls="--", lw=1.5, label="Zero Difference (Parity)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(metrics)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Difference: Model B (Corrected Fast-AT) − Model A (Baseline)")
    ax.set_title("Five-Seed Paired Differences & 95% Confidence Intervals (N=5 Seeds)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="lower right")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig4_paired_differences_forest.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

if __name__ == "__main__":
    os.makedirs(FIGS_DIR, exist_ok=True)
    plot_fig1_multiseed_robustness()
    plot_fig2_threshold_decision_utility()
    plot_fig3_per_class()
    plot_fig4_forest_plot()
