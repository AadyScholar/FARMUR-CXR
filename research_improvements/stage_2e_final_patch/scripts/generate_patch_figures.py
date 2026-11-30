#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2E Final Patch Publication Figures Generator
==============================================================
Produces high-resolution (300 DPI) publication figures for the final patch:
- fig1_expert_vs_internal_discrimination.png (Internal vs Expert cohort ROC-AUC & PR-AUC)
- fig2_expert_per_class_performance.png (Per-pathology ROC-AUC on expert cohort)
- fig3_expert_paired_forest_plot.png (Paired differences and 95% CIs on expert cohort, including corrected F1 univ 0.50)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PATCH_DIR = "research_improvements/stage_2e_final_patch"
FIGS_DIR = os.path.join(PATCH_DIR, "figures")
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

def plot_fig1_cohort_comparison():
    comp_csv = os.path.join(PATCH_DIR, "FIVE_SEED_COMPARISONS.csv")
    df = pd.read_csv(comp_csv)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # ROC-AUC Comparison
    auc_data = df[df["metric"] == "Macro ROC-AUC"]
    labels = ["Model A (Baseline)", "Model B (Fast-AT)"]
    x = np.arange(len(labels))
    width = 0.35

    int_auc = auc_data["internal_test_mean_2002"].values
    int_auc_sd = auc_data["internal_test_sd_2002"].values
    exp_auc = auc_data["expert_valid_mean_202"].values
    exp_auc_sd = auc_data["expert_valid_sd_202"].values

    axes[0].bar(x - width/2, int_auc, width, yerr=int_auc_sd, capsize=5,
                label="Internal Test (N=2,002, NLP Labels)", color="#2b5c8f", alpha=0.9, edgecolor="black")
    axes[0].bar(x + width/2, exp_auc, width, yerr=exp_auc_sd, capsize=5,
                label="Official Validation (N=202, Expert Labels)", color="#2ca02c", alpha=0.9, edgecolor="black")

    for i in range(len(labels)):
        axes[0].text(x[i] - width/2, int_auc[i] + 0.02, f"{int_auc[i]:.4f}", ha="center", fontsize=9.5, fontweight="bold")
        axes[0].text(x[i] + width/2, exp_auc[i] + 0.02, f"{exp_auc[i]:.4f}", ha="center", fontsize=9.5, fontweight="bold")

    axes[0].set_ylabel("Macro ROC-AUC (Mean ± SD across 5 Seeds)")
    axes[0].set_title("(A) Discrimination: NLP Labels vs Expert Radiologist Labels")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0.0, 0.90)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none", loc="lower right")

    # PR-AUC Comparison
    pr_data = df[df["metric"] == "Macro PR-AUC"]
    int_pr = pr_data["internal_test_mean_2002"].values
    int_pr_sd = pr_data["internal_test_sd_2002"].values
    exp_pr = pr_data["expert_valid_mean_202"].values
    exp_pr_sd = pr_data["expert_valid_sd_202"].values

    axes[1].bar(x - width/2, int_pr, width, yerr=int_pr_sd, capsize=5,
                label="Internal Test (N=2,002, NLP Labels)", color="#2b5c8f", alpha=0.9, edgecolor="black")
    axes[1].bar(x + width/2, exp_pr, width, yerr=exp_pr_sd, capsize=5,
                label="Official Validation (N=202, Expert Labels)", color="#2ca02c", alpha=0.9, edgecolor="black")

    for i in range(len(labels)):
        axes[1].text(x[i] - width/2, int_pr[i] + 0.02, f"{int_pr[i]:.4f}", ha="center", fontsize=9.5, fontweight="bold")
        axes[1].text(x[i] + width/2, exp_pr[i] + 0.02, f"{exp_pr[i]:.4f}", ha="center", fontsize=9.5, fontweight="bold")

    axes[1].set_ylabel("Macro PR-AUC (Mean ± SD across 5 Seeds)")
    axes[1].set_title("(B) Precision-Recall AUC Across Cohorts")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0.0, 0.70)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none", loc="lower right")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig1_expert_vs_internal_discrimination.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig2_expert_per_class():
    res_csv = os.path.join(PATCH_DIR, "CORRECTED_EXPERT_METRICS.csv")
    df = pd.read_csv(res_csv)

    classes = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural_Effusion"]
    clean_names = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    x = np.arange(len(classes))
    width = 0.35

    a_means = [df[df["model_id"] == "ModelA"][f"auc_{c}"].mean() for c in classes]
    a_sds = [df[df["model_id"] == "ModelA"][f"auc_{c}"].std(ddof=1) for c in classes]

    b_means = [df[df["model_id"] == "ModelB"][f"auc_{c}"].mean() for c in classes]
    b_sds = [df[df["model_id"] == "ModelB"][f"auc_{c}"].std(ddof=1) for c in classes]

    ax.bar(x - width/2, a_means, width, yerr=a_sds, capsize=5, label="Model A (Baseline)", color="#2b5c8f", alpha=0.9, edgecolor="black")
    ax.bar(x + width/2, b_means, width, yerr=b_sds, capsize=5, label="Model B (Fast-AT)", color="#d95f02", alpha=0.9, edgecolor="black")

    for i in range(len(classes)):
        ax.text(x[i] - width/2, a_means[i] + 0.02, f"{a_means[i]:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.text(x[i] + width/2, b_means[i] + 0.02, f"{b_means[i]:.3f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_ylabel("ROC-AUC on Expert-Annotated Cohort (N=202)")
    ax.set_title("Pathology-Specific Discrimination Under Radiologist Consensus Labels")
    ax.set_xticks(x)
    ax.set_xticklabels(clean_names)
    ax.set_ylim(0.5, 0.95)
    ax.axhline(y=0.5, color="gray", linestyle=":", label="Random Chance (0.50)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="lower right")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig2_expert_per_class_performance.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig3_paired_forest():
    stat_csv = os.path.join(PATCH_DIR, "CORRECTED_STATISTICAL_RESULTS.csv")
    df = pd.read_csv(stat_csv)

    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=300)

    y_pos = np.arange(len(df))
    metrics = df["metric"].tolist()
    diffs = df["paired_diff_mean"].values
    ci_l = df["ci_95_lower"].values
    ci_u = df["ci_95_upper"].values
    p_vals = df["p_value"].values
    sigs = df["significant_005"].values

    xerr_l = diffs - ci_l
    xerr_r = ci_u - diffs

    for i in range(len(df)):
        col = "#d95f02" if sigs[i] else "#2b5c8f"
        ax.errorbar(diffs[i], y_pos[i], xerr=[[xerr_l[i]], [xerr_r[i]]], fmt="o",
                    color=col, ecolor=col, elinewidth=2.2, capsize=4.5, capthick=1.5, markersize=7)

        p_str = f"p = {p_vals[i]:.5f}" if p_vals[i] >= 0.0001 else "p < 0.0001"
        ax.annotate(f"Δ = {diffs[i]:+.4f} [{ci_l[i]:+.4f}, {ci_u[i]:+.4f}] | {p_str}",
                    xy=(max(ci_u[i], diffs[i]) + 0.002, y_pos[i]),
                    va="center", fontsize=8.5, fontweight="bold" if sigs[i] else "normal")

    ax.axvline(x=0, color="red", ls="--", lw=1.5, label="Parity (Zero Paired Difference)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(metrics, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Difference: Model B (Corrected Fast-AT) − Model A (Baseline)")
    ax.set_title("Expert Cohort Paired Differences & 95% Confidence Intervals (N=5 Seeds)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="lower right")

    # Add margin on right for annotations
    ax.set_xlim(-0.09, 0.065)

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig3_expert_paired_forest_plot.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

if __name__ == "__main__":
    plot_fig1_cohort_comparison()
    plot_fig2_expert_per_class()
    plot_fig3_paired_forest()
