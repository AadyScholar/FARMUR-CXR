#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2D Publication Figures Generator
==================================================
Produces high-resolution (300 DPI) publication figures directly from
the authoritative Stage 2D empirical tables:
- fig1_five_seed_robustness.png (Clean, FGSM, PGD-10 across 5 seeds for Model A vs B)
- fig2_threshold_decision_utility.png (F1 curves across threshold sweeps & comparison)
- fig3_per_class_5seed_vulnerability.png (Pathology-specific discrimination and decision parity)
- fig4_paired_differences_forest.png (Comprehensive forest plot of paired differences & 95% CIs)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STAGE_2D_DIR = "research_improvements/stage_2d"
FIGS_DIR = os.path.join(STAGE_2D_DIR, "figures")
os.makedirs(FIGS_DIR, exist_ok=True)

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
    csv_path = "research_improvements/stage_2c/FIVE_SEED_ADVERSARIAL_RESULTS.csv"
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    conditions = ["CLEAN", "FGSM", "PGD"]
    x = np.arange(len(conditions))
    width = 0.35

    # Group by condition and model_id
    summary = df.groupby(["condition", "model_id"])[["macro_roc_auc", "macro_pr_auc"]].agg(["mean", "std"])
    summary = summary.loc[conditions]

    # Panel A: ROC-AUC
    a_auc_mean = summary.xs("ModelA", level="model_id")[("macro_roc_auc", "mean")].values
    a_auc_std = summary.xs("ModelA", level="model_id")[("macro_roc_auc", "std")].values
    b_auc_mean = summary.xs("ModelB", level="model_id")[("macro_roc_auc", "mean")].values
    b_auc_std = summary.xs("ModelB", level="model_id")[("macro_roc_auc", "std")].values

    rects1 = axes[0].bar(x - width/2, a_auc_mean, width, yerr=a_auc_std, label="Model A (B2-B Baseline)",
                         color="#2b5c8f", capsize=5, alpha=0.9, edgecolor="black")
    rects2 = axes[0].bar(x + width/2, b_auc_mean, width, yerr=b_auc_std, label="Model B (Corrected Fast-AT)",
                         color="#d95f02", capsize=5, alpha=0.9, edgecolor="black")

    # Add raw scatter dots for each seed
    for i, cond in enumerate(conditions):
        seeds_a = df[(df["condition"] == cond) & (df["model_id"] == "ModelA")]["macro_roc_auc"].values
        seeds_b = df[(df["condition"] == cond) & (df["model_id"] == "ModelB")]["macro_roc_auc"].values
        axes[0].scatter(np.full_like(seeds_a, x[i] - width/2), seeds_a, color="#103050", zorder=5, s=30, alpha=0.7)
        axes[0].scatter(np.full_like(seeds_b, x[i] + width/2), seeds_b, color="#802000", zorder=5, s=30, alpha=0.7)

    axes[0].set_ylabel("Macro ROC-AUC (Mean ± SD across 5 Seeds)")
    axes[0].set_title("(A) Five-Seed Robustness: ROC-AUC Under Attack")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Clean\n(Unperturbed)", "FGSM\n(ε = 4/255)", "PGD-10\n(ε = 4/255, α = 1/255)"])
    axes[0].set_ylim(0.0, 0.85)
    axes[0].axhline(y=0.5, color="gray", linestyle=":", label="Random Guessing (AUC = 0.50)")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none")

    # Panel B: PR-AUC
    a_pr_mean = summary.xs("ModelA", level="model_id")[("macro_pr_auc", "mean")].values
    a_pr_std = summary.xs("ModelA", level="model_id")[("macro_pr_auc", "std")].values
    b_pr_mean = summary.xs("ModelB", level="model_id")[("macro_pr_auc", "mean")].values
    b_pr_std = summary.xs("ModelB", level="model_id")[("macro_pr_auc", "std")].values

    axes[1].bar(x - width/2, a_pr_mean, width, yerr=a_pr_std, label="Model A (B2-B Baseline)",
                color="#2b5c8f", capsize=5, alpha=0.9, edgecolor="black")
    axes[1].bar(x + width/2, b_pr_mean, width, yerr=b_pr_std, label="Model B (Corrected Fast-AT)",
                color="#d95f02", capsize=5, alpha=0.9, edgecolor="black")

    for i, cond in enumerate(conditions):
        seeds_a = df[(df["condition"] == cond) & (df["model_id"] == "ModelA")]["macro_pr_auc"].values
        seeds_b = df[(df["condition"] == cond) & (df["model_id"] == "ModelB")]["macro_pr_auc"].values
        axes[1].scatter(np.full_like(seeds_a, x[i] - width/2), seeds_a, color="#103050", zorder=5, s=30, alpha=0.7)
        axes[1].scatter(np.full_like(seeds_b, x[i] + width/2), seeds_b, color="#802000", zorder=5, s=30, alpha=0.7)

    axes[1].set_ylabel("Macro PR-AUC (Mean ± SD across 5 Seeds)")
    axes[1].set_title("(B) Five-Seed Robustness: Precision-Recall AUC")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Clean\n(Unperturbed)", "FGSM\n(ε = 4/255)", "PGD-10\n(ε = 4/255, α = 1/255)"])
    axes[1].set_ylim(0.0, 0.50)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig1_five_seed_robustness.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig2_threshold_decision_utility():
    sweep_path = "research_improvements/stage_2c/B4_DEV_THRESHOLD_SWEEP.csv"
    comp_path = "research_improvements/stage_2c/B4_THRESHOLD_COMPARISON.csv"
    if not os.path.exists(sweep_path) or not os.path.exists(comp_path):
        print("Skipping Fig 2: sweep or comp csv missing.")
        return

    df_sweep = pd.read_csv(sweep_path)
    df_comp = pd.read_csv(comp_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Panel A: Sweep curves on Dev Set for Model B
    classes = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    for i, c in enumerate(classes):
        sub = df_sweep[df_sweep["class_name"] == c].sort_values("threshold")
        axes[0].plot(sub["threshold"], sub["f1"], label=f"{c} (max={sub['f1'].max():.3f})", color=colors[i], lw=2)

        best_row = sub.loc[sub["f1"].idxmax()]
        axes[0].scatter([best_row["threshold"]], [best_row["f1"]], color=colors[i], s=50, zorder=5)

    axes[0].set_xlabel("Decision Threshold (τ)")
    axes[0].set_ylabel("Development Set F1 Score")
    axes[0].set_title("(A) Independent Dev-Set Threshold Sweeps (Model B, N=26,870)")
    axes[0].set_xlim(0.0, 0.8)
    axes[0].set_ylim(0.0, 0.65)
    axes[0].axvline(x=0.5, color="gray", linestyle=":", label="Universal τ = 0.50")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none", fontsize=9)

    # Panel B: Three-regime decision utility comparison
    regimes = ["Universal (τ = 0.50)", "Cross-Applied (Base τ)", "Native Dev-Opt τ"]
    x = np.arange(len(regimes))
    width = 0.35

    f1_a = [
        df_comp[(df_comp["comparison"].str.startswith("1.")) & (df_comp["model"].str.startswith("Model A"))]["macro_f1"].values[0],
        df_comp[(df_comp["comparison"].str.startswith("2.")) & (df_comp["model"].str.startswith("Model A"))]["macro_f1"].values[0],
        df_comp[(df_comp["comparison"].str.startswith("3. Model-Specific")) & (df_comp["model"].str.startswith("Model A"))]["macro_f1"].values[0]
    ]
    f1_b = [
        df_comp[(df_comp["comparison"].str.startswith("1.")) & (df_comp["model"].str.startswith("Model B"))]["macro_f1"].values[0],
        df_comp[(df_comp["comparison"].str.startswith("2.")) & (df_comp["model"].str.startswith("Model B"))]["macro_f1"].values[0],
        df_comp[(df_comp["comparison"].str.startswith("3. Model-Specific")) & (df_comp["model"].str.startswith("Model B"))]["macro_f1"].values[0]
    ]

    axes[1].bar(x - width/2, f1_a, width, label="Model A (Baseline)", color="#2b5c8f", alpha=0.9, edgecolor="black")
    axes[1].bar(x + width/2, f1_b, width, label="Model B (Fast-AT)", color="#d95f02", alpha=0.9, edgecolor="black")

    for i in range(len(regimes)):
        axes[1].text(x[i] - width/2, f1_a[i] + 0.015, f"{f1_a[i]:.4f}", ha="center", fontsize=9, fontweight="bold")
        axes[1].text(x[i] + width/2, f1_b[i] + 0.015, f"{f1_b[i]:.4f}", ha="center", fontsize=9, fontweight="bold")

    axes[1].set_ylabel("Clean Macro F1 Score (Test Cohort N=2,002)")
    axes[1].set_title("(B) Decision Utility Across Threshold Regimes")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(regimes)
    axes[1].set_ylim(0.0, 0.55)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig2_threshold_decision_utility.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig3_per_class():
    csv_path = "research_improvements/stage_2c/PER_CLASS_RESULTS.csv"
    if not os.path.exists(csv_path):
        print("Skipping Fig 3: PER_CLASS_RESULTS.csv missing.")
        return

    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)

    classes = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    summary = df.groupby(["class_name", "model_id"])[["roc_auc", "f1_devopt"]].mean().loc[classes]

    x = np.arange(len(classes))
    width = 0.35

    a_auc = summary.xs("ModelA", level="model_id")["roc_auc"].values
    b_auc = summary.xs("ModelB", level="model_id")["roc_auc"].values

    axes[0].bar(x - width/2, a_auc, width, label="Model A (Baseline)", color="#2b5c8f", alpha=0.85, edgecolor="black")
    axes[0].bar(x + width/2, b_auc, width, label="Model B (Fast-AT)", color="#d95f02", alpha=0.85, edgecolor="black")
    axes[0].set_ylabel("Clean ROC-AUC (5-Seed Mean)")
    axes[0].set_title("(A) Pathology-Specific Discrimination (N=2,002)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, rotation=15)
    axes[0].set_ylim(0.0, 0.85)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none")

    a_f1 = summary.xs("ModelA", level="model_id")["f1_devopt"].values
    b_f1 = summary.xs("ModelB", level="model_id")["f1_devopt"].values

    axes[1].bar(x - width/2, a_f1, width, label="Model A (Baseline)", color="#2b5c8f", alpha=0.85, edgecolor="black")
    axes[1].bar(x + width/2, b_f1, width, label="Model B (Fast-AT)", color="#d95f02", alpha=0.85, edgecolor="black")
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

def plot_fig4_comprehensive_forest():
    stat_path = os.path.join(STAGE_2D_DIR, "AUTHORITATIVE_STATISTICAL_TESTS.csv")
    df_stat = pd.read_csv(stat_path)

    # Filter to the core Stage 2C comparisons
    df_plot = df_stat[df_stat["stage"] == "Stage 2C / 2D"].copy().reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=300)

    y_pos = np.arange(len(df_plot))
    labels = [f"{row['metric']} [{row['condition']}]" for _, row in df_plot.iterrows()]
    diffs = df_plot["paired_difference_mean"].values
    ci_low = df_plot["ci_95_lower"].values
    ci_high = df_plot["ci_95_upper"].values
    p_vals = df_plot["p_value"].values
    sig = df_plot["significant_005"].values

    xerr_left = diffs - ci_low
    xerr_right = ci_high - diffs

    for i in range(len(df_plot)):
        col = "#d95f02" if sig[i] else "#2b5c8f"
        ax.errorbar(diffs[i], y_pos[i], xerr=[[xerr_left[i]], [xerr_right[i]]], fmt="o",
                    color=col, ecolor=col, elinewidth=2.2, capsize=4.5, capthick=1.5, markersize=7.5)

        p_txt = f"p = {p_vals[i]:.5f}" if p_vals[i] >= 0.0001 else "p < 0.0001"
        ax.annotate(f"Δ = {diffs[i]:+.4f} (95% CI: [{ci_low[i]:+.4f}, {ci_high[i]:+.4f}]) | {p_txt}",
                    xy=(max(ci_high[i], diffs[i]) + 0.002, y_pos[i]),
                    va="center", fontsize=8.5, fontweight="bold" if sig[i] else "normal")

    ax.axvline(x=0, color="red", ls="--", lw=1.5, label="Parity (Zero Paired Difference)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Difference: Model B (Corrected Fast-AT) − Model A (Baseline)")
    ax.set_title("Authoritative Five-Seed Paired Differences & 95% Confidence Intervals (N=5 Seeds)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="lower right")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig4_paired_differences_forest.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

if __name__ == "__main__":
    plot_fig1_multiseed_robustness()
    plot_fig2_threshold_decision_utility()
    plot_fig3_per_class()
    plot_fig4_comprehensive_forest()
