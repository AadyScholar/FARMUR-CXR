#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 2B Publication Figures Generator
==================================================
Generates publication-quality empirical figures directly from authentic
evaluation outputs and training logs:
- fig1_training_trajectory.png (Clean vs Adv loss, gradient norms, weight displacement)
- fig2_clean_vs_attacked_auc.png (Model A vs Model B across Clean, FGSM, PGD-10)
- fig3_per_class_robustness.png (Per-class ROC-AUC and PR-AUC under attack)
- fig4_bootstrap_confidence_intervals.png (1,000-resample bootstrap distributions)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

OUTPUT_DIR = "research_improvements/stage_2b"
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

def plot_fig1_training():
    csv_path = os.path.join(OUTPUT_DIR, "TRAINING_RESULTS.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping Fig 1: {csv_path} not found yet.")
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Panel A: Loss Curves
    axes[0].plot(df["global_step"], df["clean_loss"], color="#2b5c8f", label="Clean BCE Loss", alpha=0.7, lw=1.5)
    axes[0].plot(df["global_step"], df["adv_loss"], color="#d95f02", label="Fast-AT Adv Loss", alpha=0.7, lw=1.5)
    axes[0].plot(df["global_step"], df["total_loss"], color="#7570b3", label="Total Objective (0.5+0.5)", lw=2.2)

    # 25-step moving average
    ma_total = df["total_loss"].rolling(20, min_periods=1).mean()
    axes[0].plot(df["global_step"], ma_total, color="#000000", ls="--", lw=1.8, label="Total Loss (Moving Avg)")

    axes[0].axvline(x=200, color="gray", ls=":", lw=1.2, label="Epoch 1 Checkpoint")
    axes[0].set_xlabel("Global Parameter Update Step")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].set_title("(A) Fast-AT Training Trajectory (True Logits)")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none")

    # Panel B: Gradient Norms & Weight Norm
    ax2 = axes[1]
    ax2_twin = ax2.twinx()

    p1 = ax2.plot(df["global_step"], df["grad_norm"], color="#1b9e77", lw=1.5, label="Global Gradient Norm ||∇_θ L||", alpha=0.7)
    p2 = ax2_twin.plot(df["global_step"], df["head_weight_norm"], color="#e7298a", lw=2.0, label="Head Weight Norm ||W_t||")

    ax2.axvline(x=200, color="gray", ls=":", lw=1.2)
    ax2.set_xlabel("Global Parameter Update Step")
    ax2.set_ylabel("Global Gradient Norm", color="#1b9e77")
    ax2_twin.set_ylabel("Classification Head Weight Norm ||W||", color="#e7298a")
    ax2.set_title("(B) Gradient Stability & Parameter Norm Evolution")

    # Combined legend
    lines = p1 + p2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, frameon=True, facecolor="white", edgecolor="none", loc="upper left")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig1_training_trajectory.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig2_clean_vs_attacked():
    csv_path = os.path.join(OUTPUT_DIR, "ADVERSARIAL_EVALUATION.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping Fig 2: {csv_path} not found.")
        return
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    conditions = ["CLEAN", "FGSM", "PGD"]
    x = np.arange(len(conditions))
    width = 0.35

    df_a = df[df["model_id"] == "ModelA"].set_index("condition").loc[conditions]
    df_b = df[df["model_id"] == "ModelB"].set_index("condition").loc[conditions]

    # Panel A: Macro ROC-AUC
    rects1 = axes[0].bar(x - width/2, df_a["macro_roc_auc"], width, label="Model A (B2-B Baseline)", color="#2b5c8f", alpha=0.85, edgecolor="black")
    rects2 = axes[0].bar(x + width/2, df_b["macro_roc_auc"], width, label="Model B (Corrected Fast-AT)", color="#d95f02", alpha=0.85, edgecolor="black")

    axes[0].set_ylabel("Macro ROC-AUC")
    axes[0].set_title("(A) Discrimination Under Adversarial Attacks (N=2,002)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Clean X-rays", "FGSM (ε=4/255)", "PGD-10 (ε=4/255)"])
    axes[0].set_ylim(0.0, 0.85)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none")

    # Add values on bars
    for rect in rects1:
        h = rect.get_height()
        axes[0].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        axes[0].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel B: Macro PR-AUC (Average Precision)
    rects3 = axes[1].bar(x - width/2, df_a["macro_pr_auc"], width, label="Model A (B2-B Baseline)", color="#2b5c8f", alpha=0.85, edgecolor="black")
    rects4 = axes[1].bar(x + width/2, df_b["macro_pr_auc"], width, label="Model B (Corrected Fast-AT)", color="#d95f02", alpha=0.85, edgecolor="black")

    axes[1].set_ylabel("Macro PR-AUC (Average Precision)")
    axes[1].set_title("(B) Precision-Recall Discrimination Under Attack")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Clean X-rays", "FGSM (ε=4/255)", "PGD-10 (ε=4/255)"])
    axes[1].set_ylim(0.0, 0.50)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none")

    for rect in rects3:
        h = rect.get_height()
        axes[1].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for rect in rects4:
        h = rect.get_height()
        axes[1].annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig2_clean_vs_attacked_auc.png")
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
    x = np.arange(len(classes))
    width = 0.35

    # Filter for PGD condition
    df_pgd_a = df[(df["model_id"] == "ModelA") & (df["condition"] == "PGD")].set_index("class_name").loc[classes]
    df_pgd_b = df[(df["model_id"] == "ModelB") & (df["condition"] == "PGD")].set_index("class_name").loc[classes]

    # Panel A: PGD ROC-AUC per class
    axes[0].bar(x - width/2, df_pgd_a["roc_auc"], width, label="Model A Baseline", color="#2b5c8f", alpha=0.85, edgecolor="black")
    axes[0].bar(x + width/2, df_pgd_b["roc_auc"], width, label="Model B Fast-AT", color="#d95f02", alpha=0.85, edgecolor="black")
    axes[0].set_ylabel("ROC-AUC under PGD-10")
    axes[0].set_title("(A) Pathology-Specific Discrimination under PGD-10")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, rotation=15)
    axes[0].set_ylim(0.0, 0.70)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="none")

    # Panel B: F1 Dev-Opt per class under Clean vs PGD
    df_clean_a = df[(df["model_id"] == "ModelA") & (df["condition"] == "CLEAN")].set_index("class_name").loc[classes]
    df_clean_b = df[(df["model_id"] == "ModelB") & (df["condition"] == "CLEAN")].set_index("class_name").loc[classes]

    axes[1].plot(x, df_clean_a["f1_devopt"], marker="o", color="#2b5c8f", label="Model A Clean", lw=2)
    axes[1].plot(x, df_clean_b["f1_devopt"], marker="s", color="#d95f02", label="Model B Clean", lw=2)
    axes[1].plot(x, df_pgd_a["f1_devopt"], marker="^", ls="--", color="#2b5c8f", label="Model A PGD-10", lw=2)
    axes[1].plot(x, df_pgd_b["f1_devopt"], marker="v", ls="--", color="#d95f02", label="Model B PGD-10", lw=2)

    axes[1].set_ylabel("Macro F1 (Dev-Optimized Thresholds)")
    axes[1].set_title("(B) Clean vs PGD-10 F1 Score across Pathologies")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes, rotation=15)
    axes[1].set_ylim(0.0, 0.70)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig3_per_class_robustness.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

def plot_fig4_paired_stats():
    csv_path = os.path.join(OUTPUT_DIR, "PAIRED_STATISTICAL_RESULTS.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping Fig 4: {csv_path} not found.")
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)

    y_pos = np.arange(len(df))
    metrics = df["metric"].tolist()
    diffs = df["mean_difference"].values
    ci_low = df["ci_95_lower"].values
    ci_high = df["ci_95_upper"].values

    xerr_low = diffs - ci_low
    xerr_high = ci_high - diffs

    for i in range(len(df)):
        col = "#1b9e77" if df["significant_at_005"].iloc[i] else "#7570b3"
        ax.errorbar(diffs[i], y_pos[i], xerr=[[xerr_low[i]], [xerr_high[i]]], fmt="o", color="#2b5c8f",
                    ecolor=col, elinewidth=2.5, capsize=5, capthick=1.5, markersize=8)

    ax.axvline(x=0, color="red", ls="--", lw=1.5, label="Null Effect Line (Δ = 0)")

    for i in range(len(df)):
        p_txt = f"p={df['bootstrap_p_value'].iloc[i]:.4f}" if df['bootstrap_p_value'].iloc[i] > 0 else "p<0.0001"
        ax.annotate(f"Δ={diffs[i]:+.4f} [{ci_low[i]:+.4f}, {ci_high[i]:+.4f}]\n{p_txt}",
                    xy=(max(ci_high[i], diffs[i]) + 0.005, y_pos[i]),
                    va="center", fontsize=9, fontweight="bold" if df["significant_at_005"].iloc[i] else "normal")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(metrics)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Difference: Model B (Corrected Fast-AT) − Model A (Baseline)")
    ax.set_title("Patient-Clustered Bootstrap Paired Differences (1,000 Resamples, 95% CI)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="lower right")

    plt.tight_layout()
    out_file = os.path.join(FIGS_DIR, "fig4_bootstrap_confidence_intervals.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file}")

if __name__ == "__main__":
    os.makedirs(FIGS_DIR, exist_ok=True)
    plot_fig1_training()
    plot_fig2_clean_vs_attacked()
    plot_fig3_per_class()
    plot_fig4_paired_stats()
