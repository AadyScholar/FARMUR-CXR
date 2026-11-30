#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A-P0 Publication Figure Generator
====================================================
Generates four 300-DPI diagnostic and comparative figures under:
`research_improvements/stage_3a_corrected/figures/`

1. fig1_double_sigmoid_root_cause.png
2. fig2_training_stability_and_diagnostics.png
3. fig3_four_arm_clean_and_adversarial_auc.png
4. fig4_historical_vs_corrected_comparison.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE3A_DIR = "research_improvements/stage_3a"
CORR_DIR = "research_improvements/stage_3a_corrected"
FIG_DIR = os.path.join(CORR_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "Helvetica, Arial, DejaVu Sans"

CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
MODELS = ["ModelA", "ModelB", "ModelC", "ModelD"]
COLORS = {
    "ModelA": "#1f77b4",
    "ModelB": "#ff7f0e",
    "ModelC": "#2ca02c",
    "ModelD": "#d62728",
}
SHORT_NAMES = {
    "ModelA": "Model A\n(Frozen BCE)",
    "ModelB": "Model B\n(Frozen Fast-AT)",
    "ModelC": "Model C\n(Unfrozen BCE)",
    "ModelD": "Model D\n(Unfrozen Fast-AT)",
}


def make_fig1():
    df_old = pd.read_csv(os.path.join(STAGE3A_DIR, "manifests", "clean_test_predictions_stage3a.csv"))
    df_new = pd.read_csv(os.path.join(CORR_DIR, "manifests", "clean_test_predictions_corrected.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)

    # Panel A: Buggy vs Repaired Probability Ranges
    ax = axes[0]
    old_data = [df_old[[f"{m}_prob_{c}" for c in CLASSES]].values.ravel() for m in MODELS]
    new_data = [df_new[[f"{m}_prob_{c}" for c in CLASSES]].values.ravel() for m in MODELS]

    pos_old = np.arange(len(MODELS)) * 2.2 - 0.38
    pos_new = np.arange(len(MODELS)) * 2.2 + 0.38

    bp1 = ax.boxplot(old_data, positions=pos_old, widths=0.58, patch_artist=True, showfliers=False)
    bp2 = ax.boxplot(new_data, positions=pos_new, widths=0.58, patch_artist=True, showfliers=False)

    for patch in bp1["boxes"]:
        patch.set_facecolor("#e7969c")
        patch.set_edgecolor("#a50f15")
    for patch in bp2["boxes"]:
        patch.set_facecolor("#74c476")
        patch.set_edgecolor("#006d2c")
    for med in bp1["medians"]:
        med.set_color("#67000d")
        med.set_linewidth(1.8)
    for med in bp2["medians"]:
        med.set_color("#00441b")
        med.set_linewidth(1.8)

    ax.axhspan(0.50, 0.7311, color="#fee0d2", alpha=0.35, label="Double-Sigmoid Range [0.500, 0.731]")
    ax.axhline(0.50, color="red", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xticks(np.arange(len(MODELS)) * 2.2)
    ax.set_xticklabels([SHORT_NAMES[m] for m in MODELS], fontsize=9)
    ax.set_ylabel("Predicted Probability", fontsize=11, fontweight="bold")
    ax.set_title("A: Core Test (N=2,002) Prediction Compression vs. Repair", fontsize=11.5, fontweight="bold")
    ax.set_ylim(-0.04, 1.02)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#e7969c", edgecolor="#a50f15", label="Invalidated Stage 3A (Double-Sigmoid)"),
        Patch(facecolor="#74c476", edgecolor="#006d2c", label="Repaired Stage 3A-P0 (True Linear Logits)"),
        Patch(facecolor="#fee0d2", alpha=0.5, label="Theoretical sigma(sigma(z)) Bound [0.50, 0.731]")
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel B: Raw Unbounded Logit Distributions in Repaired Stage 3A-P0
    ax2 = axes[1]
    logit_data = [df_new[[f"{m}_logit_{c}" for c in CLASSES]].values.ravel() for m in MODELS]
    bp3 = ax2.boxplot(logit_data, positions=np.arange(len(MODELS)), widths=0.55, patch_artist=True, showfliers=False)
    for idx, patch in enumerate(bp3["boxes"]):
        m = MODELS[idx]
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.75)
        patch.set_edgecolor("black")
    for med in bp3["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)

    ax2.axhline(0.0, color="gray", linestyle="--", linewidth=1.0, label="Zero Logit (p = 0.50)")
    ax2.set_xticks(np.arange(len(MODELS)))
    ax2.set_xticklabels([SHORT_NAMES[m] for m in MODELS], fontsize=9)
    ax2.set_ylabel("Raw Linear Logit (z)", fontsize=11, fontweight="bold")
    ax2.set_title("B: Repaired Stage 3A-P0 Raw Logit Distributions (Non-Collapsed)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_double_sigmoid_root_cause.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def make_fig2():
    log_c = pd.read_csv(os.path.join(CORR_DIR, "manifests", "model_C_corrected_seed42_training_log.csv"))
    log_d = pd.read_csv(os.path.join(CORR_DIR, "manifests", "model_D_corrected_seed42_training_log.csv"))
    diag = pd.read_csv(os.path.join(CORR_DIR, "FEATURE_AND_GRADIENT_DIAGNOSTICS.csv"))

    diag_c = diag[diag["model_id"] == "ModelC_Corrected"]
    diag_d = diag[diag["model_id"] == "ModelD_Corrected"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=300)

    # Panel A: Training Loss Trajectories
    ax = axes[0, 0]
    ax.plot(log_c["global_step"], log_c["clean_loss"].rolling(10, min_periods=1).mean(),
            label="Model C Clean Loss (10-step MA)", color=COLORS["ModelC"], linewidth=2.0)
    ax.plot(log_d["global_step"], log_d["clean_loss"].rolling(10, min_periods=1).mean(),
            label="Model D Clean Loss (10-step MA)", color="#ff7f0e", linewidth=2.0)
    ax.plot(log_d["global_step"], log_d["adv_loss"].rolling(10, min_periods=1).mean(),
            label="Model D Adv Loss (10-step MA)", color=COLORS["ModelD"], linewidth=2.0, linestyle="--")
    ax.plot(log_d["global_step"], log_d["total_loss"].rolling(10, min_periods=1).mean(),
            label="Model D Total Loss (0.5 Cln + 0.5 Adv)", color="#7f0000", linewidth=1.8, alpha=0.8)
    ax.axhline(np.log(2.0), color="black", linestyle=":", linewidth=1.1, label="ln(2) = 0.6931 (Historical Trap)")
    ax.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("BCE-with-Logits Loss", fontsize=10, fontweight="bold")
    ax.set_title("A: Corrected Training Loss Trajectories (Models C & D)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Gradient Norms (Head & Backbone)
    ax = axes[0, 1]
    ax.plot(log_c["global_step"], log_c["head_grad_norm"].rolling(10, min_periods=1).mean(),
            label="Model C Head Grad Norm", color=COLORS["ModelC"], linewidth=1.8)
    ax.plot(log_c["global_step"], log_c["backbone_grad_norm"].rolling(10, min_periods=1).mean(),
            label="Model C Backbone Grad Norm", color="#74c476", linewidth=1.8, linestyle="--")
    ax.plot(log_d["global_step"], log_d["head_grad_norm"].rolling(10, min_periods=1).mean(),
            label="Model D Head Grad Norm", color=COLORS["ModelD"], linewidth=1.8)
    ax.plot(log_d["global_step"], log_d["backbone_grad_norm"].rolling(10, min_periods=1).mean(),
            label="Model D Backbone Grad Norm", color="#fb6a4a", linewidth=1.8, linestyle="--")
    ax.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("Global L2 Gradient Norm", fontsize=10, fontweight="bold")
    ax.set_title("B: Parameter Gradient Norms (10-Step Moving Average)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel C: GAP Feature Variance & Logit Std
    ax = axes[1, 0]
    l1 = ax.plot(diag_c["global_step"], diag_c["dev_logit_std"], marker="o", color=COLORS["ModelC"],
                 linewidth=2.0, label="Model C Logit Std (Left)")
    l2 = ax.plot(diag_d["global_step"], diag_d["dev_logit_std"], marker="s", color=COLORS["ModelD"],
                 linewidth=2.0, label="Model D Logit Std (Left)")
    ax.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("Dev Logit Std (Unbounded)", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.8)

    ax_r = ax.twinx()
    l3 = ax_r.plot(diag_c["global_step"], diag_c["dev_gap_feat_var"], marker="^", linestyle="--",
                   color="#006d2c", linewidth=1.6, label="Model C GAP Var (Right)")
    l4 = ax_r.plot(diag_d["global_step"], diag_d["dev_gap_feat_var"], marker="v", linestyle="--",
                   color="#a50f15", linewidth=1.6, label="Model D GAP Var (Right)")
    ax_r.set_ylabel("Mean GAP Feature Variance", fontsize=10, fontweight="bold")
    ax_r.set_ylim(0.0, 0.25)

    lines = l1 + l2 + l3 + l4
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="lower left", fontsize=8)
    ax.set_title("C: Representation Variance & Logit Spread (Dev Slice N=128)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel D: Dev Clean & PGD-10 ROC-AUC
    ax = axes[1, 1]
    ax.plot(diag_c["global_step"], diag_c["dev_clean_roc_auc"], marker="o", color=COLORS["ModelC"],
            linewidth=2.2, label="Model C Clean ROC-AUC (N=128)")
    ax.plot(diag_d["global_step"], diag_d["dev_clean_roc_auc"], marker="s", color=COLORS["ModelD"],
            linewidth=2.2, label="Model D Clean ROC-AUC (N=128)")

    pgd_c = diag_c.dropna(subset=["dev_pgd10_roc_auc"])
    pgd_d = diag_d.dropna(subset=["dev_pgd10_roc_auc"])
    ax.plot(pgd_c["global_step"], pgd_c["dev_pgd10_roc_auc"], marker="^", linestyle="--", color=COLORS["ModelC"],
            linewidth=2.0, label="Model C PGD-10 ROC-AUC")
    ax.plot(pgd_d["global_step"], pgd_d["dev_pgd10_roc_auc"], marker="v", linestyle="--", color=COLORS["ModelD"],
            linewidth=2.0, label="Model D PGD-10 ROC-AUC")
    ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.1, label="Random Chance (0.50)")
    ax.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("Macro ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("D: Development Clean Discrimination vs. PGD-10 Vulnerability", fontsize=11.5, fontweight="bold")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_training_stability_and_diagnostics.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def make_fig3():
    clean_df = pd.read_csv(os.path.join(CORR_DIR, "CLEAN_EVALUATION.csv"))
    adv_df = pd.read_csv(os.path.join(CORR_DIR, "ADVERSARIAL_EVALUATION.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=300)

    # Panel A: Clean Generalization with 95% CIs
    ax = axes[0]
    core = clean_df[clean_df["cohort"] == "Internal Core Test (N=2,002)"]
    exp = clean_df[clean_df["cohort"] == "CheXpert Expert Validation (N=202)"]
    x = np.arange(len(MODELS))
    w = 0.35

    core_auc = [core[core["model_id"] == m]["macro_roc_auc"].values[0] for m in MODELS]
    core_err = [
        [core[core["model_id"] == m]["macro_roc_auc"].values[0] - core[core["model_id"] == m]["auc_ci_95_lower"].values[0] for m in MODELS],
        [core[core["model_id"] == m]["auc_ci_95_upper"].values[0] - core[core["model_id"] == m]["macro_roc_auc"].values[0] for m in MODELS],
    ]
    exp_auc = [exp[exp["model_id"] == m]["macro_roc_auc"].values[0] for m in MODELS]
    exp_err = [
        [exp[exp["model_id"] == m]["macro_roc_auc"].values[0] - exp[exp["model_id"] == m]["auc_ci_95_lower"].values[0] for m in MODELS],
        [exp[exp["model_id"] == m]["auc_ci_95_upper"].values[0] - exp[exp["model_id"] == m]["macro_roc_auc"].values[0] for m in MODELS],
    ]

    b1 = ax.bar(x - w/2, core_auc, w, yerr=core_err, capsize=4, label="Internal Core Test (N=2,002)",
                color="#4c72b0", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w/2, exp_auc, w, yerr=exp_err, capsize=4, label="CheXpert Expert Validation (N=202)",
                color="#55a868", edgecolor="black", linewidth=0.6)
    ax.axhline(0.50, color="red", linestyle="--", linewidth=1.0, label="Chance (0.50)")

    for bar in b1:
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, y + 0.025, f"{y:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar in b2:
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, y + 0.028, f"{y:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[m] for m in MODELS], fontsize=9)
    ax.set_ylabel("Macro ROC-AUC (95% Patient Bootstrap CI)", fontsize=10.5, fontweight="bold")
    ax.set_title("A: Repaired Clean Generalization Performance", fontsize=12, fontweight="bold")
    ax.set_ylim(0.40, 0.90)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel B: Adversarial Robustness Curve (Clean -> FGSM -> PGD-10)
    ax2 = axes[1]
    conds = ["CLEAN", "FGSM", "PGD10"]
    cond_labels = ["Clean", "White-Box FGSM\n(eps=4/255)", "White-Box PGD-10\n(eps=4/255, alpha=1/255)"]
    xc = np.arange(len(conds))

    for m in MODELS:
        vals = [adv_df[(adv_df["model_id"] == m) & (adv_df["condition"] == c)]["macro_roc_auc"].values[0] for c in conds]
        ax2.plot(xc, vals, marker="o", linewidth=2.2, markersize=7, color=COLORS[m], label=SHORT_NAMES[m].replace("\n", " "))
        for xi, yi in zip(xc, vals):
            offset_y = 7 if m in ["ModelA", "ModelC"] else -13
            ax2.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, offset_y),
                         ha="center", fontsize=8, fontweight="bold", color=COLORS[m])

    ax2.axhline(0.50, color="gray", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cond_labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Macro ROC-AUC (Adversarial Subset N=500)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B: White-Box Adversarial Robustness Profile", fontsize=12, fontweight="bold")
    ax2.set_ylim(-0.04, 0.80)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_four_arm_clean_and_adversarial_auc.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def make_fig4():
    old_clean = pd.read_csv(os.path.join(STAGE3A_DIR, "CLEAN_EVALUATION.csv"))
    new_clean = pd.read_csv(os.path.join(CORR_DIR, "CLEAN_EVALUATION.csv"))
    old_adv = pd.read_csv(os.path.join(STAGE3A_DIR, "ADVERSARIAL_EVALUATION.csv"))
    new_adv = pd.read_csv(os.path.join(CORR_DIR, "ADVERSARIAL_EVALUATION.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    x = np.arange(len(MODELS))
    w = 0.35

    # Panel A: Clean Core Test ROC-AUC
    ax = axes[0]
    old_core = [old_clean[(old_clean["model_id"] == m) & (old_clean["cohort"] == "Internal Core Test (N=2,002)")]["macro_roc_auc"].values[0] for m in MODELS]
    new_core = [new_clean[(new_clean["model_id"] == m) & (new_clean["cohort"] == "Internal Core Test (N=2,002)")]["macro_roc_auc"].values[0] for m in MODELS]
    b1 = ax.bar(x - w/2, old_core, w, label="Invalidated Stage 3A", color="#de77ae", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w/2, new_core, w, label="Corrected Stage 3A-P0", color="#4d9221", edgecolor="black", linewidth=0.5)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axhline(0.50, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[m] for m in MODELS], fontsize=8.5)
    ax.set_ylabel("Macro ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_ylim(0.40, 0.82)
    ax.set_title("A: Clean Core Test ROC-AUC", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel B: Clean Core Test Macro Specificity @ 0.50 (exposing [0.50, 0.731] collapse)
    ax = axes[1]
    # In invalidated Stage 3A, universal 0.50 threshold gave 0.0 specificity for all 4 models (all probabilities >= 0.50)
    old_spec = [0.0, 0.0, 0.0, 0.0]
    new_spec = [new_clean[(new_clean["model_id"] == m) & (new_clean["cohort"] == "Internal Core Test (N=2,002)")]["macro_specificity_univ05"].values[0] for m in MODELS]
    b1 = ax.bar(x - w/2, old_spec, w, label="Invalidated Stage 3A (u05)", color="#de77ae", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w/2, new_spec, w, label="Corrected Stage 3A-P0 (u05)", color="#4d9221", edgecolor="black", linewidth=0.5)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[m] for m in MODELS], fontsize=8.5)
    ax.set_ylabel("Macro Specificity @ Threshold 0.50", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("B: Operating Calibration Fix (@ Threshold 0.50)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel C: White-Box PGD-10 ROC-AUC (N=500)
    ax = axes[2]
    old_pgd = [old_adv[old_adv["model_id"] == m]["pgd10_roc_auc"].values[0] for m in MODELS]
    new_pgd = [new_adv[(new_adv["model_id"] == m) & (new_adv["condition"] == "PGD10")]["macro_roc_auc"].values[0] for m in MODELS]
    b1 = ax.bar(x - w/2, old_pgd, w, label="Invalidated Stage 3A", color="#de77ae", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w/2, new_pgd, w, label="Corrected Stage 3A-P0", color="#4d9221", edgecolor="black", linewidth=0.5)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[m] for m in MODELS], fontsize=8.5)
    ax.set_ylabel("PGD-10 Macro ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 0.32)
    ax.set_title("C: PGD-10 ROC-AUC (Artifact vs. True Gradients)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_historical_vs_corrected_comparison.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 Stage 3A-P0 figures generated successfully.")
