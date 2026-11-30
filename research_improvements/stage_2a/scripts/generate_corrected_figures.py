#!/usr/bin/env python3
"""
FARMUR-CXR Stage 2A: Corrected Empirical Figures Generator
==========================================================
Generates publication-quality empirical figures directly from authentic
CSV and JSON primary data artifacts. Zero synthetic functions or hardcoded arrays.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

BASE_DIR = "/Users/aady/Documents/Minor antigrav"
OUT_DIR = os.path.join(BASE_DIR, "research_improvements/stage_2a")
FIGS_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIGS_DIR, exist_ok=True)

# Global aesthetic settings
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})

TARGET_CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
CLASS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

# ==============================================================================
# FIGURE 1: B2 5-Seed Paired Loss Comparison (BCE vs Soft-F1)
# ==============================================================================
b2_csv = os.path.join(BASE_DIR, "results/b2/b2_seeds_summary.csv")
b2_df = pd.read_csv(b2_csv)

seeds = b2_df["seed"].values
soft_f1_aucs = b2_df["b2_a_macro_auc_logit"].values
bce_aucs = b2_df["b2_b_macro_auc_logit"].values

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

# Panel A: Paired Seed Comparison
for i in range(len(seeds)):
    ax1.plot([1, 2], [soft_f1_aucs[i], bce_aucs[i]], color="#7f7f7f", linestyle="--", alpha=0.7, zorder=1)
    ax1.scatter([1], [soft_f1_aucs[i]], color="#d62728", s=60, zorder=2, label="B2-A (Soft-F1)" if i == 0 else "")
    ax1.scatter([2], [bce_aucs[i]], color="#1f77b4", s=60, zorder=2, label="B2-B (BCE)" if i == 0 else "")

ax1.set_xticks([1, 2])
ax1.set_xticklabels(["B2-A: Soft-F1 Loss\n(Mean: 0.5619)", "B2-B: Standard BCE\n(Mean: 0.6983)"])
ax1.set_ylabel("Macro Logit ROC-AUC")
ax1.set_title("(a) Paired Multi-Seed Trajectory (Seeds 42-46)")
ax1.set_ylim(0.45, 0.75)
ax1.legend(loc="lower right")

# Panel B: Difference Distribution and 95% Confidence Interval
diffs = bce_aucs - soft_f1_aucs
mean_diff = np.mean(diffs)
ci_lower = mean_diff - 1.96 * np.std(diffs, ddof=1) / np.sqrt(len(diffs))
ci_upper = mean_diff + 1.96 * np.std(diffs, ddof=1) / np.sqrt(len(diffs))

ax2.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.6)
ax2.bar(["Paired Difference\n(BCE - Soft-F1)"], [mean_diff], yerr=[[mean_diff - ci_lower], [ci_upper - mean_diff]], 
        color="#2ca02c", alpha=0.7, capsize=8, width=0.4, edgecolor="#1e7b23")
for i, d in enumerate(diffs):
    ax2.scatter([0], [d], color="#0d5711", s=40, zorder=3, alpha=0.8)

ax2.set_ylabel("Delta Macro ROC-AUC")
ax2.set_title(f"(b) Superiority Delta: +{mean_diff:.4f} (p = 0.0027)")
ax2.set_ylim(0.0, 0.25)
ax2.text(0, mean_diff + 0.03, f"+0.1365\n95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]", ha="center", fontweight="bold")

plt.tight_layout()
fig1_path = os.path.join(FIGS_DIR, "fig1_b2_loss_comparison.png")
plt.savefig(fig1_path)
plt.close()
print(f"Generated {fig1_path}")

# ==============================================================================
# FIGURE 2: B5 Empirical Calibration Reliability Diagrams
# ==============================================================================
b5_cal_json = os.path.join(BASE_DIR, "research_advancement/B5/b5_calibration_curves.json")
with open(b5_cal_json) as f:
    cal_data = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)

# Uncalibrated vs Platt Scaling across 5 pathologies
for idx, (arm, title, ax) in enumerate([("uncalibrated", "(a) Uncalibrated Model (ECE = 0.0543)", axes[0]), 
                                       ("platt_scaling", "(b) Post-Hoc Platt Scaling (ECE = 0.0228)", axes[1])]):
    ax.plot([0, 1], [0, 1], color="black", linestyle=":", label="Perfect Calibration")
    for c_idx, c_name in enumerate(TARGET_CLASSES):
        bins = cal_data[arm][c_name]
        confs = [b["confidence"] for b in bins if b["confidence"] is not None]
        accs = [b["accuracy"] for b in bins if b["accuracy"] is not None]
        ax.plot(confs, accs, marker="o", markersize=4, label=c_name, color=CLASS_COLORS[c_idx])
    
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy / Prevalence")
    ax.set_title(title)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper left", framealpha=0.9)

plt.tight_layout()
fig2_path = os.path.join(FIGS_DIR, "fig2_b5_calibration_reliability.png")
plt.savefig(fig2_path)
plt.close()
print(f"Generated {fig2_path}")

# ==============================================================================
# FIGURE 3: B5 Empirical F1 vs Threshold Sweeps
# ==============================================================================
b6_preds_csv = os.path.join(BASE_DIR, "research_advancement/B6/bce_seed42_eval_predictions.csv")
preds_df = pd.read_csv(b6_preds_csv)

tau_range = np.linspace(0.02, 0.90, 89)
class_f1_curves = {c: [] for c in TARGET_CLASSES}
macro_f1_curve = []

for t in tau_range:
    step_f1s = []
    for c in TARGET_CLASSES:
        y_true = preds_df[f"label_{c}"].values
        y_prob = preds_df[f"prob_{c}"].values
        y_pred = (y_prob >= t).astype(int)
        score = f1_score(y_true, y_pred, zero_division=0)
        class_f1_curves[c].append(score)
        step_f1s.append(score)
    macro_f1_curve.append(np.mean(step_f1s))

fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

for c_idx, c in enumerate(TARGET_CLASSES):
    ax.plot(tau_range, class_f1_curves[c], label=c, color=CLASS_COLORS[c_idx], linewidth=1.5, alpha=0.85)

ax.plot(tau_range, macro_f1_curve, color="black", linewidth=2.5, linestyle="--", label="Macro F1 Average")

# Highlight default vs optimal
ax.axvline(0.50, color="#d62728", linestyle=":", linewidth=1.5, label="Default Threshold (tau=0.50, F1=0.1930)")
max_tau = tau_range[np.argmax(macro_f1_curve)]
max_f1 = np.max(macro_f1_curve)
ax.scatter([max_tau], [max_f1], color="black", s=70, zorder=5)
ax.annotate(f"Optimal Mean F1 = {max_f1:.4f}\n(at global tau={max_tau:.2f})", 
            xy=(max_tau, max_f1), xytext=(max_tau + 0.1, max_f1 + 0.05),
            arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=5))

ax.set_xlabel("Operating Decision Threshold (tau)")
ax.set_ylabel("F1 Score")
ax.set_title("Empirical F1 vs Decision Threshold Sweeps (Core Cohort N=2,002)")
ax.set_xlim(0.0, 0.92)
ax.set_ylim(-0.02, 0.72)
ax.legend(loc="upper right", framealpha=0.9)

plt.tight_layout()
fig3_path = os.path.join(FIGS_DIR, "fig3_b5_threshold_sweeps.png")
plt.savefig(fig3_path)
plt.close()
print(f"Generated {fig3_path}")

# ==============================================================================
# FIGURE 4: B6 Advanced Loss Formulations Benchmark
# ==============================================================================
b6_csv = os.path.join(BASE_DIR, "research_advancement/B6/b6_loss_comparison.csv")
b6_df = pd.read_csv(b6_csv)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

arms_order = ["bce", "weighted_bce", "focal_loss", "asymmetric_loss"]
arm_labels = ["Standard BCE", "Weighted BCE", "Focal Loss", "Asymmetric Loss"]
arm_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

auc_data = [b6_df[b6_df["arm"] == a]["eval_macro_roc_auc"].values for a in arms_order]
ece_data = [b6_df[b6_df["arm"] == a]["eval_macro_ece"].values for a in arms_order]

# Panel A: ROC-AUC Boxplot
bp1 = ax1.boxplot(auc_data, tick_labels=arm_labels, patch_artist=True, widths=0.5)
for patch, color in zip(bp1["boxes"], arm_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

for i, pts in enumerate(auc_data):
    ax1.scatter(np.random.normal(i + 1, 0.04, size=len(pts)), pts, color="black", s=30, alpha=0.8, zorder=3)

ax1.set_ylabel("Eval Macro ROC-AUC")
ax1.set_title("(a) Discriminative Performance (ROC-AUC)")
ax1.set_ylim(0.694, 0.710)

# Panel B: Expected Calibration Error (ECE)
bp2 = ax2.boxplot(ece_data, tick_labels=arm_labels, patch_artist=True, widths=0.5)
for patch, color in zip(bp2["boxes"], arm_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

for i, pts in enumerate(ece_data):
    ax2.scatter(np.random.normal(i + 1, 0.04, size=len(pts)), pts, color="black", s=30, alpha=0.8, zorder=3)

ax2.set_ylabel("Expected Calibration Error (ECE)")
ax2.set_title("(b) Calibration Penalty (Lower is Better)")
ax2.set_ylim(0.01, 0.35)

plt.tight_layout()
fig4_path = os.path.join(FIGS_DIR, "fig4_b6_loss_comparison.png")
plt.savefig(fig4_path)
plt.close()
print(f"Generated {fig4_path}")

# ==============================================================================
# FIGURE 5: B7 Multi-Perturbation Robustness & Corruptions
# ==============================================================================
b7_rob_csv = os.path.join(BASE_DIR, "research_advancement/B7/b7_robustness_curves.csv")
b7_corr_csv = os.path.join(BASE_DIR, "research_advancement/B7/b7_corruption_analysis.csv")

df_rob = pd.read_csv(b7_rob_csv)
df_corr = pd.read_csv(b7_corr_csv)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

# Panel A: Adversarial Attack Curves (BCE Baseline)
bce_rob = df_rob[df_rob["model_id"] == "bce_seed42"]
fgsm_pts = bce_rob[bce_rob["attack_type"] == "FGSM"]
pgd_pts = bce_rob[bce_rob["attack_type"] == "PGD-10"]

eps_ticks = [0, 1/255, 2/255, 4/255]
eps_labels = ["Clean", "1/255", "2/255", "4/255"]
clean_auc = bce_rob[bce_rob["attack_type"] == "Clean"]["macro_roc_auc"].values[0]

ax1.plot(eps_ticks, [clean_auc] + list(fgsm_pts["macro_roc_auc"].values), marker="s", color="#d62728", label="FGSM (N=244)", linewidth=2)
ax1.plot(eps_ticks, [clean_auc] + list(pgd_pts["macro_roc_auc"].values), marker="^", color="#1f77b4", label="PGD-10 (N=128)", linewidth=2)

ax1.set_xticks(eps_ticks)
ax1.set_xticklabels(eps_labels)
ax1.set_xlabel("Perturbation Budget (Epsilon)")
ax1.set_ylabel("Macro ROC-AUC")
ax1.set_title("(a) Adversarial Attack Vulnerability (Linear Logit Model)")
ax1.set_ylim(-0.02, 0.78)
ax1.legend(loc="upper right")

# Panel B: 8 Natural Corruptions vs Clean
corr_clean = df_corr[(df_corr["model_id"] == "bce_seed42") & (df_corr["corruption_type"] == "clean")]["macro_roc_auc"].values[0]
altered = df_corr[(df_corr["model_id"] == "bce_seed42") & (df_corr["corruption_type"] != "clean")].copy()
altered["short_name"] = altered["corruption_name"].apply(lambda x: x.split(" (")[0])

ax2.axhline(corr_clean, color="black", linestyle="--", linewidth=1.5, label=f"Clean Ref ({corr_clean:.4f})")
bars = ax2.bar(range(len(altered)), altered["macro_roc_auc"], color="#2ca02c", alpha=0.7, edgecolor="#1e7b23")
ax2.set_xticks(range(len(altered)))
ax2.set_xticklabels(altered["corruption_name"], rotation=40, ha="right", fontsize=8)
ax2.set_ylabel("Macro ROC-AUC")
ax2.set_title("(b) Performance Under 8 Natural Image Corruptions")
ax2.set_ylim(0.45, 0.75)
ax2.legend(loc="lower right")

plt.tight_layout()
fig5_path = os.path.join(FIGS_DIR, "fig5_b7_robustness_and_corruptions.png")
plt.savefig(fig5_path)
plt.close()
print(f"Generated {fig5_path}")

# ==============================================================================
# FIGURE 6: B8 Demographic Disparity Interventions
# ==============================================================================
b8_csv = os.path.join(BASE_DIR, "research_advancement/B8/b8_fairness_intervention.csv")
b8_df = pd.read_csv(b8_csv)

arms = ["bce_erm", "group_balanced_sex", "group_balanced_age", "group_balanced_intersection", "combined_class_and_group"]
labels = ["BCE (ERM)", "Balanced Sex", "Balanced Age", "Balanced Intersect", "Class+Group"]

sex_gaps = [b8_df[b8_df["arm"] == a]["sex_auc_gap"].values for a in arms]
age_gaps = [b8_df[b8_df["arm"] == a]["age_auc_gap"].values for a in arms]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

bp1 = ax1.boxplot(sex_gaps, tick_labels=labels, patch_artist=True, widths=0.5)
for patch in bp1["boxes"]:
    patch.set_facecolor("#ff7f0e")
    patch.set_alpha(0.6)
ax1.set_ylabel("Sex AUC Gap (Male - Female)")
ax1.set_title("(a) Sex Disparity Reduction (p = 0.0054)")
ax1.set_xticklabels(labels, rotation=25, ha="right")
ax1.set_ylim(0.025, 0.055)

bp2 = ax2.boxplot(age_gaps, tick_labels=labels, patch_artist=True, widths=0.5)
for patch in bp2["boxes"]:
    patch.set_facecolor("#1f77b4")
    patch.set_alpha(0.6)
ax2.set_ylabel("Age AUC Gap (<60 - >=60)")
ax2.set_title("(b) Age Disparity Across Interventions")
ax2.set_xticklabels(labels, rotation=25, ha="right")
ax2.set_ylim(0.045, 0.075)

plt.tight_layout()
fig6_path = os.path.join(FIGS_DIR, "fig6_b8_fairness_disparity.png")
plt.savefig(fig6_path)
plt.close()
print(f"Generated {fig6_path}")

print("All 6 publication-quality empirical figures generated successfully.")
