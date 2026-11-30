#!/usr/bin/env python3
"""
FARMUR-CXR Stage 3C — Four Publication Figures for Epsilon-Sweep Analysis
===========================================================================
Generates 300-DPI PNG figures under `research_improvements/stage_3c_epsilon_sweep/figures/`:
  1. fig1_epsilon_robustness_curves.png    (FGSM & PGD-10 Macro ROC-AUC vs eps with 95% CIs)
  2. fig2_bce_loss_escalation.png          (FGSM & PGD-10 BCE Loss vs eps across Models A-E)
  3. fig3_paired_differences_forest.png    (Paired differences forest plot w/ 95% CIs & perm p)
  4. fig4_per_pathology_epsilon_heatmap.png (Per-pathology PGD-10 ROC-AUC heatmap vs eps)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE_3A_CORR_SCRIPTS = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_3a_corrected/scripts"
if STAGE_3A_CORR_SCRIPTS not in sys.path:
    sys.path.insert(0, STAGE_3A_CORR_SCRIPTS)

from model_utils import CLASSES

STAGE_3C_DIR = "research_improvements/stage_3c_epsilon_sweep"
MANIFESTS_DIR = os.path.join(STAGE_3C_DIR, "manifests")
FIG_DIR = os.path.join(STAGE_3C_DIR, "figures")

MODEL_ORDER = ["ModelA", "ModelB", "ModelC", "ModelD", "ModelE"]
MODEL_LABELS = {
    "ModelA": "Model A: Frozen BCE (B2-B)",
    "ModelB": "Model B: Frozen Fast-AT (Stage 2C)",
    "ModelC": "Model C: Unfrozen BCE (Stage 3A-P0)",
    "ModelD": "Model D: Unfrozen Fast-AT (Stage 3A-P0)",
    "ModelE": "Model E: Unfrozen PGD-5 Mixed (Stage 3B)",
}
MODEL_COLORS = {
    "ModelA": "#1f77b4",
    "ModelB": "#ff7f0e",
    "ModelC": "#2ca02c",
    "ModelD": "#9467bd",
    "ModelE": "#d62728",
}
MODEL_MARKERS = {
    "ModelA": "o",
    "ModelB": "s",
    "ModelC": "^",
    "ModelD": "D",
    "ModelE": "*",
}


def make_fig1(df_sweep: pd.DataFrame, single_cis: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    eps_x = [0, 1, 2, 4]
    eps_tags = ["eps0", "eps1_255", "eps2_255", "eps4_255"]
    eps_xticks = ["0\n(Clean)", "1/255", "2/255", "4/255"]

    for ax, atk, title in [
        (axes[0], "FGSM", "White-Box FGSM Robustness vs. $\\epsilon$"),
        (axes[1], "PGD10", "White-Box PGD-10 ($\\alpha=\\epsilon/4$) Robustness vs. $\\epsilon$"),
    ]:
        for m_id in MODEL_ORDER:
            means, yerr_lo, yerr_hi = [], [], []
            for tag in eps_tags:
                cond_lbl = "CLEAN@eps0" if tag == "eps0" else f"{atk}@{tag}"
                ci_info = single_cis[cond_lbl][m_id]["Macro ROC-AUC"]
                pt = ci_info["point"]
                means.append(pt)
                yerr_lo.append(max(0.0, pt - ci_info["ci_95_lower"]))
                yerr_hi.append(max(0.0, ci_info["ci_95_upper"] - pt))

            ax.errorbar(
                eps_x,
                means,
                yerr=[yerr_lo, yerr_hi],
                label=MODEL_LABELS[m_id],
                color=MODEL_COLORS[m_id],
                marker=MODEL_MARKERS[m_id],
                markersize=8 if m_id == "ModelE" else 6.5,
                linewidth=2.2 if m_id == "ModelE" else 1.7,
                capsize=3.5,
                alpha=0.92,
            )

        ax.axhline(0.50, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7, label="Random Chance (0.50)" if atk == "FGSM" else None)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(eps_x)
        ax.set_xticklabels(eps_xticks)
        ax.set_xlabel("Perturbation Budget $\\epsilon$ ($L_\\infty$, pixel scale $[0,1]$)", fontsize=10.5)
        ax.set_ylim(-0.02, 0.84)
        ax.grid(axis="both", linestyle=":", alpha=0.4)

    axes[0].set_ylabel("Macro ROC-AUC (95% Patient-Clustered Bootstrap CI)", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, fontsize=9.2)
    fig.suptitle(
        "FARMUR-CXR Stage 3C (Seed 42 Exploratory Comparison): Robustness Decay Across $\\epsilon$",
        fontsize=13, fontweight="bold", y=1.09,
    )
    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig1_epsilon_robustness_curves.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(df_sweep: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=False)
    eps_x = [0, 1, 2, 4]
    eps_tags = ["eps0", "eps1_255", "eps2_255", "eps4_255"]
    eps_xticks = ["0\n(Clean)", "1/255", "2/255", "4/255"]

    for ax, atk, title in [
        (axes[0], "FGSM", "FGSM BCE Loss Escalation vs. $\\epsilon$"),
        (axes[1], "PGD10", "PGD-10 ($\\alpha=\\epsilon/4$) BCE Loss Escalation vs. $\\epsilon$"),
    ]:
        for m_id in MODEL_ORDER:
            losses = []
            for tag in eps_tags:
                cond_lbl = "CLEAN@eps0" if tag == "eps0" else f"{atk}@{tag}"
                row = df_sweep[(df_sweep["model_id"] == m_id) & (df_sweep["condition"] == cond_lbl)]
                losses.append(float(row["bce_loss"].iloc[0]))

            ax.plot(
                eps_x,
                losses,
                label=MODEL_LABELS[m_id],
                color=MODEL_COLORS[m_id],
                marker=MODEL_MARKERS[m_id],
                markersize=8 if m_id == "ModelE" else 6.5,
                linewidth=2.2 if m_id == "ModelE" else 1.7,
                alpha=0.92,
            )

        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(eps_x)
        ax.set_xticklabels(eps_xticks)
        ax.set_xlabel("Perturbation Budget $\\epsilon$ ($L_\\infty$, pixel scale $[0,1]$)", fontsize=10.5)
        ax.set_ylabel("Mean BCE-with-Logits Loss (lower is better)", fontsize=10.5)
        ax.grid(axis="both", linestyle=":", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, fontsize=9.2)
    fig.suptitle(
        "FARMUR-CXR Stage 3C (Seed 42): Adversarial Loss Escalation Across Perturbation Budgets",
        fontsize=13, fontweight="bold", y=1.09,
    )
    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig2_bce_loss_escalation.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(df_stats: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    target_pairs = [
        ("E_minus_C (Unfrozen PGD-5 vs Unfrozen BCE)", "Model E - Model C (PGD-5 vs BCE)"),
        ("E_minus_D (Unfrozen PGD-5 vs Unfrozen Fast-AT)", "Model E - Model D (PGD-5 vs Fast-AT)"),
        ("E_minus_A (Unfrozen PGD-5 vs Frozen BCE)", "Model E - Model A (Unfrozen PGD-5 vs Frozen BCE)"),
        ("D_minus_C (Unfrozen Fast-AT vs Unfrozen BCE)", "Model D - Model C (Unfrozen Fast-AT vs BCE)"),
    ]
    conds = [
        ("CLEAN@eps0", "Clean\n(0)"),
        ("FGSM@eps1_255", "FGSM\n1/255"),
        ("PGD10@eps1_255", "PGD-10\n1/255"),
        ("FGSM@eps2_255", "FGSM\n2/255"),
        ("PGD10@eps2_255", "PGD-10\n2/255"),
        ("FGSM@eps4_255", "FGSM\n4/255"),
        ("PGD10@eps4_255", "PGD-10\n4/255"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), sharex=False)
    axes_flat = axes.flatten()

    for ax, (pair_full, pair_short) in zip(axes_flat, target_pairs):
        sub = df_stats[(df_stats["comparison"] == pair_full) & (df_stats["metric"] == "Macro ROC-AUC")]
        y_pos = np.arange(len(conds))[::-1]
        diffs, lo_errs, hi_errs, p_strs, colors = [], [], [], [], []
        for cond_lbl, _ in conds:
            r = sub[sub["condition"] == cond_lbl].iloc[0]
            d = float(r["point_difference"])
            lo = float(r["boot_ci_95_lower"])
            hi = float(r["boot_ci_95_upper"])
            p = float(r["perm_p_value_twosided"])
            diffs.append(d)
            lo_errs.append(max(0.0, d - lo))
            hi_errs.append(max(0.0, hi - d))
            p_strs.append(f"p={p:.4f}")
            colors.append("#2ca02c" if (d > 0 and p < 0.05) else ("#d62728" if (d < 0 and p < 0.05) else "#4c566a"))

        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
        for idx, (yp, d, le, he, col, ps) in enumerate(zip(y_pos, diffs, lo_errs, hi_errs, colors, p_strs)):
            ax.errorbar(d, yp, xerr=[[le], [he]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=4, markersize=6, zorder=3)
            ax.annotate(
                f"{d:+.3f} ({ps})",
                xy=(d + he + 0.004, yp),
                va="center",
                ha="left",
                fontsize=8.5,
                color=col,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=4,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([c[1] for c in conds])
        ax.set_title(pair_short, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Paired Difference in Macro ROC-AUC (95% Bootstrap CI; Patient Perm p)", fontsize=9.5)
        xmin = min([d - le for d, le in zip(diffs, lo_errs)] + [-0.05])
        xmax = max([d + he for d, he in zip(diffs, hi_errs)] + [0.05])
        span = max(0.08, xmax - xmin)
        ax.set_xlim(xmin - 0.08 * span, xmax + 0.42 * span)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle(
        "FARMUR-CXR Stage 3C (Seed 42): Paired Macro ROC-AUC Differences Across $\\epsilon$ (166 Patient Clusters)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig3_paired_differences_forest.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4(df_pc: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 9.5})
    eps_conds = [
        ("CLEAN@eps0", "0 (Clean)"),
        ("PGD10@eps1_255", "1/255"),
        ("PGD10@eps2_255", "2/255"),
        ("PGD10@eps4_255", "4/255"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 4.6), sharey=True)

    for ax, m_id in zip(axes, MODEL_ORDER):
        mat = np.zeros((len(CLASSES), len(eps_conds)), dtype=np.float64)
        for j, (cond_lbl, _) in enumerate(eps_conds):
            for i, cls in enumerate(CLASSES):
                r = df_pc[(df_pc["model_id"] == m_id) & (df_pc["condition"] == cond_lbl) & (df_pc["pathology"] == cls)]
                mat[i, j] = float(r["roc_auc"].iloc[0])

        im = ax.imshow(mat, vmin=0.0, vmax=0.85, cmap="RdYlBu", aspect="auto")
        for i in range(len(CLASSES)):
            for j in range(len(eps_conds)):
                val = mat[i, j]
                txt_col = "white" if (val < 0.22 or val > 0.72) else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")

        ax.set_xticks(np.arange(len(eps_conds)))
        ax.set_xticklabels([c[1] for c in eps_conds], rotation=20, ha="right")
        ax.set_title(m_id, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("PGD-10 $\\epsilon$", fontsize=9.5)

    axes[0].set_yticks(np.arange(len(CLASSES)))
    axes[0].set_yticklabels(CLASSES)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("ROC-AUC", fontsize=10)
    fig.suptitle(
        "FARMUR-CXR Stage 3C (Seed 42): Per-Pathology PGD-10 ROC-AUC Decay Across $\\epsilon$",
        fontsize=13, fontweight="bold", y=1.03,
    )
    out_path = os.path.join(FIG_DIR, "fig4_per_pathology_epsilon_heatmap.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    os.makedirs(FIG_DIR, exist_ok=True)
    df_sweep = pd.read_csv(os.path.join(STAGE_3C_DIR, "EPSILON_SWEEP_RESULTS.csv"))
    df_pc = pd.read_csv(os.path.join(STAGE_3C_DIR, "EPSILON_SWEEP_PER_CLASS.csv"))
    df_stats = pd.read_csv(os.path.join(STAGE_3C_DIR, "EPSILON_SWEEP_STATISTICS.csv"))
    with open(os.path.join(MANIFESTS_DIR, "stage3c_statistics_summary.json"), "r") as f:
        single_cis = json.load(f)["single_model_cis"]

    make_fig1(df_sweep, single_cis)
    make_fig2(df_sweep)
    make_fig3(df_stats)
    make_fig4(df_pc)
    print(f"[Saved] All 4 publication figures in {FIG_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
