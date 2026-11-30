#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3B Publication Figure Generator
=================================================
Generates four 300-DPI figures under `research_improvements/stage_3b/figures/`:
1. fig1_model_e_training_diagnostics.png
2. fig2_five_model_clean_and_adversarial_auc.png
3. fig3_per_class_and_subgroup_robustness.png
4. fig4_paired_bootstrap_comparisons.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE3A_CORR = "research_improvements/stage_3a_corrected"
STAGE3B_DIR = "research_improvements/stage_3b"
FIG_DIR = os.path.join(STAGE3B_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "Helvetica, Arial, DejaVu Sans"

MODELS = ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"]
CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
COLORS = {
    "ModelA": "#1f77b4",
    "ModelB": "#ff7f0e",
    "ModelC": "#2ca02c",
    "ModelD": "#d62728",
    "ModelE": "#9467bd",
}
SHORT_NAMES = {
    "ModelA": "Model A\n(Frozen BCE)",
    "ModelB": "Model B\n(Frozen Fast-AT)",
    "ModelC": "Model C\n(Unfrozen BCE)",
    "ModelD": "Model D\n(Unfrozen Fast-AT)",
    "ModelE": "Model E\n(Unfrozen PGD-5)",
}


def make_fig1():
    log_c = pd.read_csv(os.path.join(STAGE3A_CORR, "manifests", "model_C_corrected_seed42_training_log.csv"))
    log_d = pd.read_csv(os.path.join(STAGE3A_CORR, "manifests", "model_D_corrected_seed42_training_log.csv"))
    log_e = pd.read_csv(os.path.join(STAGE3B_DIR, "manifests", "model_E_seed42_training_log.csv"))

    diag_cd = pd.read_csv(os.path.join(STAGE3A_CORR, "FEATURE_AND_GRADIENT_DIAGNOSTICS.csv"))
    diag_c = diag_cd[diag_cd["model_id"] == "ModelC_Corrected"]
    diag_d = diag_cd[diag_cd["model_id"] == "ModelD_Corrected"]
    diag_e = pd.read_csv(os.path.join(STAGE3B_DIR, "DEVELOPMENT_DIAGNOSTICS.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=300)

    # Panel A: Clean & Adversarial Loss
    ax = axes[0, 0]
    ax.plot(log_c["global_step"], log_c["clean_loss"].rolling(10, min_periods=1).mean(),
            label="Model C Clean Loss (BCE)", color=COLORS["ModelC"], linewidth=2.0)
    ax.plot(log_d["global_step"], log_d["clean_loss"].rolling(10, min_periods=1).mean(),
            label="Model D Clean Loss (Fast-AT)", color=COLORS["ModelD"], linewidth=1.8)
    ax.plot(log_d["global_step"], log_d["adv_loss"].rolling(10, min_periods=1).mean(),
            label="Model D Adv Loss (1-step)", color=COLORS["ModelD"], linewidth=1.8, linestyle="--")
    ax.plot(log_e["global_step"], log_e["clean_loss"].rolling(10, min_periods=1).mean(),
            label="Model E Clean Loss (PGD-5)", color=COLORS["ModelE"], linewidth=2.0)
    ax.plot(log_e["global_step"], log_e["adv_loss"].rolling(10, min_periods=1).mean(),
            label="Model E Adv Loss (PGD-5)", color="#4a1486", linewidth=2.0, linestyle="--")
    ax.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("BCE-with-Logits Loss (10-Step MA)", fontsize=10, fontweight="bold")
    ax.set_title("A: Training Clean vs. Adversarial Loss (Models C, D, E)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Gradient Norms (Head & Backbone)
    ax = axes[0, 1]
    ax.plot(log_d["global_step"], log_d["head_grad_norm"].rolling(10, min_periods=1).mean(),
            label="Model D Head Grad", color=COLORS["ModelD"], linewidth=1.7)
    ax.plot(log_d["global_step"], log_d["backbone_grad_norm"].rolling(10, min_periods=1).mean(),
            label="Model D Backbone Grad", color="#fb6a4a", linewidth=1.7, linestyle="--")
    ax.plot(log_e["global_step"], log_e["head_grad_norm"].rolling(10, min_periods=1).mean(),
            label="Model E Head Grad", color=COLORS["ModelE"], linewidth=2.0)
    ax.plot(log_e["global_step"], log_e["backbone_grad_norm"].rolling(10, min_periods=1).mean(),
            label="Model E Backbone Grad", color="#4a1486", linewidth=2.0, linestyle="--")
    ax.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("Global L2 Gradient Norm", fontsize=10, fontweight="bold")
    ax.set_title("B: Head & Backbone Gradient Norms (10-Step MA)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel C: Logit Std & GAP Feature Variance
    ax = axes[1, 0]
    l1 = ax.plot(diag_c["global_step"], diag_c["dev_logit_std"], marker="o", color=COLORS["ModelC"], linewidth=1.8, label="Model C Logit Std")
    l2 = ax.plot(diag_d["global_step"], diag_d["dev_logit_std"], marker="s", color=COLORS["ModelD"], linewidth=1.8, label="Model D Logit Std")
    l3 = ax.plot(diag_e["global_step"], diag_e["dev_logit_std"], marker="D", color=COLORS["ModelE"], linewidth=2.2, label="Model E Logit Std")
    ax.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("Dev Logit Std (Left)", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.8)

    ax_r = ax.twinx()
    l4 = ax_r.plot(diag_d["global_step"], diag_d["dev_gap_feat_var"], linestyle="--", marker="v", color="#a50f15", linewidth=1.5, label="Model D GAP Var")
    l5 = ax_r.plot(diag_e["global_step"], diag_e["dev_gap_feat_var"], linestyle="--", marker="^", color="#4a1486", linewidth=1.8, label="Model E GAP Var")
    ax_r.set_ylabel("Mean GAP Feature Variance (Right)", fontsize=10, fontweight="bold")
    ax_r.set_ylim(0.0, 0.25)

    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=8)
    ax.set_title("C: Logit Spread & GAP Variance (Dev Slice N=128)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel D: Dev Clean vs PGD-10 ROC-AUC
    ax = axes[1, 1]
    ax.plot(diag_c["global_step"], diag_c["dev_clean_roc_auc"], marker="o", color=COLORS["ModelC"], linewidth=1.8, label="Model C Clean AUC")
    ax.plot(diag_d["global_step"], diag_d["dev_clean_roc_auc"], marker="s", color=COLORS["ModelD"], linewidth=1.8, label="Model D Clean AUC")
    ax.plot(diag_e["global_step"], diag_e["dev_clean_roc_auc"], marker="D", color=COLORS["ModelE"], linewidth=2.2, label="Model E Clean AUC")

    pc = diag_c.dropna(subset=["dev_pgd10_roc_auc"])
    pd_ = diag_d.dropna(subset=["dev_pgd10_roc_auc"])
    pe = diag_e.dropna(subset=["dev_pgd10_roc_auc"])
    ax.plot(pc["global_step"], pc["dev_pgd10_roc_auc"], marker="o", linestyle="--", color=COLORS["ModelC"], linewidth=1.8, label="Model C PGD-10 AUC")
    ax.plot(pd_["global_step"], pd_["dev_pgd10_roc_auc"], marker="s", linestyle="--", color=COLORS["ModelD"], linewidth=1.8, label="Model D PGD-10 AUC")
    ax.plot(pe["global_step"], pe["dev_pgd10_roc_auc"], marker="D", linestyle="--", color=COLORS["ModelE"], linewidth=2.2, label="Model E PGD-10 AUC")
    ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.1, label="Random Chance (0.50)")
    ax.set_xlabel("Optimizer Step", fontsize=10, fontweight="bold")
    ax.set_ylabel("Macro ROC-AUC", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("D: Development Clean vs. PGD-10 ROC-AUC Trajectory", fontsize=11.5, fontweight="bold")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_model_e_training_diagnostics.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def make_fig2():
    clean_df = pd.read_csv(os.path.join(STAGE3B_DIR, "CLEAN_EVALUATION.csv"))
    adv_df = pd.read_csv(os.path.join(STAGE3B_DIR, "ADVERSARIAL_EVALUATION.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=300)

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
    ax.axhline(0.50, color="red", linestyle="--", linewidth=1.0, label="Random Chance (0.50)")

    for bar in list(b1) + list(b2):
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, y + 0.026, f"{y:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[m] for m in MODELS], fontsize=8.5)
    ax.set_ylabel("Macro ROC-AUC (95% Patient Bootstrap CI)", fontsize=10.5, fontweight="bold")
    ax.set_title("A: Five-Model Clean Generalization Performance", fontsize=12, fontweight="bold")
    ax.set_ylim(0.40, 0.90)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    ax2 = axes[1]
    conds = ["CLEAN", "FGSM", "PGD10"]
    cond_labels = ["Clean", "White-Box FGSM\n(eps=4/255)", "White-Box PGD-10\n(eps=4/255, alpha=1/255)"]
    xc = np.arange(len(conds))

    for m in MODELS:
        vals = [adv_df[(adv_df["model_id"] == m) & (adv_df["condition"] == c)]["macro_roc_auc"].values[0] for c in conds]
        ax2.plot(xc, vals, marker="o", linewidth=2.2, markersize=7, color=COLORS[m], label=SHORT_NAMES[m].replace("\n", " "))
        offsets = {"ModelA": 8, "ModelB": -12, "ModelC": 16, "ModelD": -20, "ModelE": 0}
        for xi, yi in zip(xc, vals):
            if xi > 0:
                ax2.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(10 if xi == 1 else 0, offsets[m]),
                             ha="center", fontsize=7.5, fontweight="bold", color=COLORS[m])
            elif m == "ModelE":
                ax2.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, -14),
                             ha="center", fontsize=8, fontweight="bold", color=COLORS[m])

    ax2.axhline(0.50, color="gray", linestyle="--", linewidth=1.0, label="Random Chance (0.50)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cond_labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Macro ROC-AUC (Adversarial Subset N=500)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B: Five-Model White-Box Adversarial Robustness", fontsize=12, fontweight="bold")
    ax2.set_ylim(-0.04, 0.82)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_five_model_clean_and_adversarial_auc.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def make_fig3():
    pc_df = pd.read_csv(os.path.join(STAGE3B_DIR, "PER_CLASS_RESULTS.csv"))
    sub_df = pd.read_csv(os.path.join(STAGE3B_DIR, "SUBGROUP_RESULTS.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), dpi=300)

    # Panel A: Per-Class PGD-10 ROC-AUC on Subset N=500 across Models C, D, E
    ax = axes[0]
    adv_pc = pc_df[(pc_df["cohort"] == "Adversarial Subset (N=500)") & (pc_df["condition"] == "PGD10")]
    x = np.arange(len(CLASSES))
    w = 0.16
    for i, m in enumerate(MODELS):
        vals = [adv_pc[(adv_pc["model_id"] == m) & (adv_pc["pathology"] == c)]["roc_auc"].values[0] for c in CLASSES]
        offset = (i - 2.0) * w
        ax.bar(x + offset, vals, w, label=SHORT_NAMES[m].replace("\n", " "), color=COLORS[m], edgecolor="black", linewidth=0.4)
    ax.axhline(0.50, color="gray", linestyle="--", linewidth=1.0, label="Random Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" ", "\n") for c in CLASSES], fontsize=9)
    ax.set_ylabel("PGD-10 ROC-AUC", fontsize=10.5, fontweight="bold")
    ax.set_title("A: Per-Pathology PGD-10 ROC-AUC Across Models A–E", fontsize=12, fontweight="bold")
    ax.set_ylim(0.0, 0.55)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Panel B: Sex & Age Subgroup Clean vs PGD-10 ROC-AUC for Model D vs Model E
    ax2 = axes[1]
    groups = [("Sex", "Male"), ("Sex", "Female"), ("Age", "<40"), ("Age", "41-60"), ("Age", "61-75"), ("Age", ">75")]
    xg = np.arange(len(groups))
    wg = 0.20

    d_clean = [sub_df[(sub_df["model_id"] == "ModelD") & (sub_df["subgroup_type"] == st) & (sub_df["subgroup_value"] == sv)]["clean_roc_auc"].values[0] for st, sv in groups]
    e_clean = [sub_df[(sub_df["model_id"] == "ModelE") & (sub_df["subgroup_type"] == st) & (sub_df["subgroup_value"] == sv)]["clean_roc_auc"].values[0] for st, sv in groups]
    d_pgd = [sub_df[(sub_df["model_id"] == "ModelD") & (sub_df["subgroup_type"] == st) & (sub_df["subgroup_value"] == sv)]["pgd10_roc_auc"].values[0] for st, sv in groups]
    e_pgd = [sub_df[(sub_df["model_id"] == "ModelE") & (sub_df["subgroup_type"] == st) & (sub_df["subgroup_value"] == sv)]["pgd10_roc_auc"].values[0] for st, sv in groups]

    ax2.bar(xg - 1.5*wg, d_clean, wg, label="Model D Clean (Fast-AT)", color="#fc9272", edgecolor="black", linewidth=0.4)
    ax2.bar(xg - 0.5*wg, e_clean, wg, label="Model E Clean (PGD-5)", color="#bcbddc", edgecolor="black", linewidth=0.4)
    ax2.bar(xg + 0.5*wg, d_pgd, wg, label="Model D PGD-10", color=COLORS["ModelD"], edgecolor="black", linewidth=0.4)
    ax2.bar(xg + 1.5*wg, e_pgd, wg, label="Model E PGD-10", color=COLORS["ModelE"], edgecolor="black", linewidth=0.4)

    ax2.axhline(0.50, color="gray", linestyle="--", linewidth=1.0)
    ax2.set_xticks(xg)
    ax2.set_xticklabels([f"{st}\n{sv}" for st, sv in groups], fontsize=9)
    ax2.set_ylabel("Macro ROC-AUC", fontsize=10.5, fontweight="bold")
    ax2.set_title("B: Demographic Subgroups (Model D vs. Model E)", fontsize=12, fontweight="bold")
    ax2.set_ylim(0.0, 0.85)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_per_class_and_subgroup_robustness.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


def make_fig4():
    st_df = pd.read_csv(os.path.join(STAGE3B_DIR, "PAIRED_STATISTICAL_RESULTS.csv"))
    sub = st_df[st_df["metric"] == "Macro ROC-AUC"]

    key_comps = [
        ("Internal Core Test (N=2,002)", "CLEAN", "E_minus_D (PGD-5 vs Fast-AT, both unfrozen)", "Core Clean: E - D"),
        ("Internal Core Test (N=2,002)", "CLEAN", "E_minus_C (PGD-5 vs Standard BCE, both unfrozen)", "Core Clean: E - C"),
        ("CheXpert Expert Validation (N=202)", "CLEAN", "E_minus_D (PGD-5 vs Fast-AT, both unfrozen)", "Expert Clean: E - D"),
        ("CheXpert Expert Validation (N=202)", "CLEAN", "E_minus_C (PGD-5 vs Standard BCE, both unfrozen)", "Expert Clean: E - C"),
        ("Adversarial Subset (N=500)", "FGSM", "E_minus_D (PGD-5 vs Fast-AT, both unfrozen)", "FGSM: E - D"),
        ("Adversarial Subset (N=500)", "FGSM", "E_minus_C (PGD-5 vs Standard BCE, both unfrozen)", "FGSM: E - C"),
        ("Adversarial Subset (N=500)", "PGD10", "E_minus_D (PGD-5 vs Fast-AT, both unfrozen)", "PGD-10: E - D"),
        ("Adversarial Subset (N=500)", "PGD10", "E_minus_C (PGD-5 vs Standard BCE, both unfrozen)", "PGD-10: E - C"),
        ("Adversarial Subset (N=500)", "PGD10", "E_minus_B (Unfrozen PGD-5 vs Frozen Fast-AT)", "PGD-10: E - B"),
    ]

    labels, means, err_lo, err_hi, colors = [], [], [], [], []
    for cohort, cond, comp, lbl in key_comps:
        row = sub[(sub["cohort"] == cohort) & (sub["condition"] == cond) & (sub["comparison"] == comp)].iloc[0]
        m = row["mean_difference"]
        labels.append(lbl)
        means.append(m)
        err_lo.append(m - row["ci_95_lower"])
        err_hi.append(row["ci_95_upper"] - m)
        colors.append("#2ca02c" if m > 0 else "#d62728")

    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=300)
    y_pos = np.arange(len(labels))[::-1]
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    for yp, m, el, eh, col in zip(y_pos, means, err_lo, err_hi, colors):
        ax.errorbar(m, yp, xerr=[[el], [eh]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=7)
        ax.text(m, yp + 0.22, f"{m:+.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Paired Difference in Macro ROC-AUC (95% Patient-Clustered Bootstrap CI)", fontsize=10.5, fontweight="bold")
    ax.set_title("Model E Principal Comparisons (E vs. D, C, and B Across Cohorts)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_paired_bootstrap_comparisons.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All Stage 3B figures generated successfully.")
