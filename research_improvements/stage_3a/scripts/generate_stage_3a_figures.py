#!/usr/bin/env python3
"""
Generate publication-quality figures for Stage 3A: Partial Backbone Fine-Tuning Pilot.

Figures generated:
1. figures/fig1_clean_vs_adversarial_auc_stage3a.png
   - Panel A: Clean Macro ROC-AUC (Core Test N=2002 vs Expert Validation N=202).
   - Panel B: Adversarial Robustness Degradation (Clean -> FGSM -> PGD-10 on N=500 subset).
2. figures/fig2_loss_and_transition_tradeoffs.png
   - Panel A: Cross-Entropy Loss Escalation under Attack (Clean, FGSM, PGD-10).
   - Panel B: Training Loss Trajectories across 400 optimizer steps (Model C vs Model D saddle trap).
   - Panel C: Attack-Induced Decision Flips (TP->FN and TN->FP under PGD-10).
3. figures/fig3_demographic_subgroup_disparity.png
   - Panel A: Subgroup Macro ROC-AUC by Sex (Male vs Female).
   - Panel B: Subgroup Macro ROC-AUC by Age Tier (<40, 41-60, 61-75, >75).
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE_DIR = "/Users/aady/Documents/Minor antigrav/research_improvements/stage_3a"
FIGURES_DIR = os.path.join(STAGE_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Helvetica, Arial, DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

MODEL_COLORS = {
    'ModelA': '#1f77b4',  # Blue (Frozen BCE)
    'ModelB': '#ff7f0e',  # Orange (Frozen Fast-AT)
    'ModelC': '#2ca02c',  # Green (Unfrozen BCE)
    'ModelD': '#d62728',  # Red (Unfrozen Fast-AT)
}

MODEL_LABELS = {
    'ModelA': 'Model A (Frozen BCE)',
    'ModelB': 'Model B (Frozen Fast-AT)',
    'ModelC': 'Model C (Unfrozen BCE)',
    'ModelD': 'Model D (Unfrozen Fast-AT)',
}

def generate_figure_1():
    print("Generating Figure 1: Clean vs Adversarial AUC...")
    clean_df = pd.read_csv(os.path.join(STAGE_DIR, "CLEAN_EVALUATION.csv"))
    adv_df = pd.read_csv(os.path.join(STAGE_DIR, "ADVERSARIAL_EVALUATION.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Panel A: Clean AUC (Core Test vs Expert Validation)
    ax1 = axes[0]
    core_test = clean_df[clean_df['cohort'] == 'Internal Core Test (N=2,002)']
    expert_val = clean_df[clean_df['cohort'] == 'CheXpert Expert Validation (N=202)']

    models = ['ModelA', 'ModelB', 'ModelC', 'ModelD']
    x = np.arange(len(models))
    width = 0.35

    auc_core = [core_test[core_test['model_id'] == m]['macro_roc_auc'].values[0] for m in models]
    auc_expert = [expert_val[expert_val['model_id'] == m]['macro_roc_auc'].values[0] for m in models]

    bars1 = ax1.bar(x - width/2, auc_core, width, label='Core Test (N=2,002)', color='#4c72b0', alpha=0.9, edgecolor='black', linewidth=0.5)
    bars2 = ax1.bar(x + width/2, auc_expert, width, label='Expert Validation (N=202)', color='#55a868', alpha=0.9, edgecolor='black', linewidth=0.5)

    # Reference line at random guess
    ax1.axhline(0.5, color='red', linestyle='--', linewidth=1, label='Chance Baseline (0.50)')

    # Bar value labels
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.012, f'{yval:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    for bar in bars2:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.012, f'{yval:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax1.set_ylabel('Macro ROC-AUC', fontsize=11, fontweight='bold')
    ax1.set_title('A: Clean Generalization Performance', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15, ha='right', fontsize=9)
    ax1.set_ylim(0.4, 0.88)
    ax1.legend(loc='upper right', frameon=True, fontsize=9)
    ax1.grid(axis='y', linestyle=':', alpha=0.6)

    # Panel B: Adversarial Degradation Curves
    ax2 = axes[1]
    attacks = ['Clean', 'FGSM (eps=4/255)', 'PGD-10 (eps=4/255)']
    x_att = np.arange(len(attacks))

    for m in models:
        row = adv_df[adv_df['model_id'] == m].iloc[0]
        aucs = [row['clean_roc_auc'], row['fgsm_roc_auc'], row['pgd10_roc_auc']]
        ax2.plot(x_att, aucs, marker='o', linewidth=2.2, markersize=7, label=MODEL_LABELS[m], color=MODEL_COLORS[m])
        for xi, yi in zip(x_att, aucs):
            ax2.annotate(f'{yi:.3f}', (xi, yi), textcoords="offset points", xytext=(0, 7), ha='center', fontsize=8, fontweight='bold', color=MODEL_COLORS[m])

    ax2.axhline(0.5, color='gray', linestyle='--', linewidth=1, label='Chance (0.50)')
    ax2.set_ylabel('Macro ROC-AUC (Adversarial Subset N=500)', fontsize=11, fontweight='bold')
    ax2.set_title('B: White-Box Adversarial Vulnerability Profile', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xticks(x_att)
    ax2.set_xticklabels(attacks, fontsize=10, fontweight='bold')
    ax2.set_ylim(-0.02, 0.78)
    ax2.legend(loc='upper right', frameon=True, fontsize=9)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig1_clean_vs_adversarial_auc_stage3a.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def generate_figure_2():
    print("Generating Figure 2: Loss & Transition Dynamics...")
    adv_df = pd.read_csv(os.path.join(STAGE_DIR, "ADVERSARIAL_EVALUATION.csv"))

    # Load training logs
    log_c = pd.read_csv(os.path.join(STAGE_DIR, "manifests", "model_C_seed42_training_log.csv"))
    log_d = pd.read_csv(os.path.join(STAGE_DIR, "manifests", "model_D_seed42_training_log.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)

    # Panel A: Cross Entropy Loss Escalation under Attack
    ax1 = axes[0]
    models = ['ModelA', 'ModelB', 'ModelC', 'ModelD']
    x = np.arange(len(models))
    width = 0.25

    clean_losses = [adv_df[adv_df['model_id'] == m]['clean_loss'].values[0] for m in models]
    fgsm_losses = [adv_df[adv_df['model_id'] == m]['fgsm_loss'].values[0] for m in models]
    pgd10_losses = [adv_df[adv_df['model_id'] == m]['pgd10_loss'].values[0] for m in models]

    ax1.bar(x - width, clean_losses, width, label='Clean Loss', color='#4c72b0', alpha=0.9, edgecolor='black', linewidth=0.5)
    ax1.bar(x, fgsm_losses, width, label='FGSM Loss', color='#e1812c', alpha=0.9, edgecolor='black', linewidth=0.5)
    ax1.bar(x + width, pgd10_losses, width, label='PGD-10 Loss', color='#c44e52', alpha=0.9, edgecolor='black', linewidth=0.5)

    ax1.axhline(np.log(2.0), color='black', linestyle=':', linewidth=1.2, label='ln(2) = 0.69315 (Max Entropy)')

    ax1.set_ylabel('BCE Loss (5 Pathologies)', fontsize=11, fontweight='bold')
    ax1.set_title('A: Attack-Induced Loss Escalation', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15, ha='right', fontsize=9)
    ax1.set_ylim(0.55, 1.25)
    ax1.legend(loc='upper left', frameon=True, fontsize=8)
    ax1.grid(axis='y', linestyle=':', alpha=0.6)

    # Panel B: Training Loss Trajectories (Convergence vs Saddle Point Trap)
    ax2 = axes[1]
    ax2.plot(log_c['global_step'], log_c['total_loss'], label='Model C (Unfrozen BCE)', color=MODEL_COLORS['ModelC'], linewidth=2)
    ax2.plot(log_d['global_step'], log_d['total_loss'], label='Model D (Unfrozen Fast-AT)', color=MODEL_COLORS['ModelD'], linewidth=2)
    ax2.axhline(np.log(2.0), color='black', linestyle='--', linewidth=1.2, label='Minimax Saddle ln(2) = 0.693147')

    ax2.annotate('Catastrophic Representation Collapse\n(Logits -> 0, p -> 0.50)',
                 xy=(250, np.log(2.0)), xytext=(150, 0.76),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
                 fontsize=9, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#ffcccc", ec="red", lw=1))

    ax2.set_xlabel('Optimizer Step (Batch Size 16)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Batch Loss', fontsize=11, fontweight='bold')
    ax2.set_title('B: Training Optimization Trajectory', fontsize=12, fontweight='bold', pad=10)
    ax2.set_ylim(0.66, 0.85)
    ax2.legend(loc='upper right', frameon=True, fontsize=9)
    ax2.grid(True, linestyle=':', alpha=0.6)

    # Panel C: Decision Flips under PGD-10 (TP->FN vs TN->FP)
    ax3 = axes[2]
    # For Models A, B, D, optimal threshold predicted all 1s (sensitivity 1.0, specificity 0.0), so 0 flip transitions.
    # Model C had 158 TP->FN and 165 TN->FP flips.
    flips_data = {
        'TP -> FN (Missed Diagnosis)': [0, 0, 158, 0],
        'TN -> FP (False Alarm)': [0, 0, 165, 0]
    }
    x_c = np.arange(len(models))
    w_c = 0.35
    b1 = ax3.bar(x_c - w_c/2, flips_data['TP -> FN (Missed Diagnosis)'], w_c, label='TP -> FN (Missed Pathology)', color='#d95f02', alpha=0.9, edgecolor='black', linewidth=0.5)
    b2 = ax3.bar(x_c + w_c/2, flips_data['TN -> FP (False Alarm)'], w_c, label='TN -> FP (False Alarm)', color='#7570b3', alpha=0.9, edgecolor='black', linewidth=0.5)

    for bar in b1:
        yval = bar.get_height()
        if yval > 0:
            ax3.text(bar.get_x() + bar.get_width()/2.0, yval + 4, f'{yval}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar in b2:
        yval = bar.get_height()
        if yval > 0:
            ax3.text(bar.get_x() + bar.get_width()/2.0, yval + 4, f'{yval}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax3.text(0, 50, "Models A, B, D:\nZero flips due to\ndegenerate all-positive\noperating point", ha='center', fontsize=8, style='italic', bbox=dict(boxstyle="square,pad=0.3", fc="#f0f0f0", ec="#cccccc"))

    ax3.set_ylabel('Number of Pathologies Flipped (N=2,500)', fontsize=11, fontweight='bold')
    ax3.set_title('C: PGD-10 Attack Decision Shifts', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xticks(x_c)
    ax3.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15, ha='right', fontsize=9)
    ax3.set_ylim(0, 200)
    ax3.legend(loc='upper right', frameon=True, fontsize=9)
    ax3.grid(axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig2_loss_and_transition_tradeoffs.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def generate_figure_3():
    print("Generating Figure 3: Demographic Subgroup Disparities...")
    sub_df = pd.read_csv(os.path.join(STAGE_DIR, "SUBGROUP_RESULTS.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)

    # Panel A: Subgroup by Sex (Male vs Female)
    ax1 = axes[0]
    sex_df = sub_df[sub_df['subgroup_type'] == 'Sex']
    models = ['ModelA', 'ModelB', 'ModelC', 'ModelD']
    x = np.arange(len(models))
    width = 0.2

    # Male / Female under Clean and PGD-10
    m_clean = [sex_df[(sex_df['model_id'] == m) & (sex_df['subgroup_value'] == 'Male')]['clean_roc_auc'].values[0] for m in models]
    f_clean = [sex_df[(sex_df['model_id'] == m) & (sex_df['subgroup_value'] == 'Female')]['clean_roc_auc'].values[0] for m in models]
    m_pgd = [sex_df[(sex_df['model_id'] == m) & (sex_df['subgroup_value'] == 'Male')]['pgd10_roc_auc'].values[0] for m in models]
    f_pgd = [sex_df[(sex_df['model_id'] == m) & (sex_df['subgroup_value'] == 'Female')]['pgd10_roc_auc'].values[0] for m in models]

    ax1.bar(x - 1.5*width, m_clean, width, label='Male (Clean)', color='#1b9e77', alpha=0.9, edgecolor='black', linewidth=0.5)
    ax1.bar(x - 0.5*width, f_clean, width, label='Female (Clean)', color='#d95f02', alpha=0.9, edgecolor='black', linewidth=0.5)
    ax1.bar(x + 0.5*width, m_pgd, width, label='Male (PGD-10)', color='#7570b3', alpha=0.9, edgecolor='black', linewidth=0.5)
    ax1.bar(x + 1.5*width, f_pgd, width, label='Female (PGD-10)', color='#e7298a', alpha=0.9, edgecolor='black', linewidth=0.5)

    ax1.axhline(0.5, color='gray', linestyle='--', linewidth=1, label='Chance (0.50)')
    ax1.set_ylabel('Macro ROC-AUC', fontsize=11, fontweight='bold')
    ax1.set_title('A: Robustness Disparity Across Patient Sex', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15, ha='right', fontsize=9)
    ax1.set_ylim(0.0, 0.85)
    ax1.legend(loc='upper right', frameon=True, fontsize=8)
    ax1.grid(axis='y', linestyle=':', alpha=0.6)

    # Panel B: Subgroup by Age Tiers under PGD-10
    ax2 = axes[1]
    age_df = sub_df[sub_df['subgroup_type'] == 'Age']
    age_tiers = ['<40', '41-60', '61-75', '>75']
    x_age = np.arange(len(age_tiers))
    w_age = 0.18

    for i, m in enumerate(models):
        m_rows = age_df[age_df['model_id'] == m]
        pgd_aucs = [m_rows[m_rows['subgroup_value'] == tier]['pgd10_roc_auc'].values[0] for tier in age_tiers]
        offset = (i - 1.5) * w_age
        bars = ax2.bar(x_age + offset, pgd_aucs, w_age, label=MODEL_LABELS[m], color=MODEL_COLORS[m], alpha=0.9, edgecolor='black', linewidth=0.5)
        for b in bars:
            y = b.get_height()
            ax2.text(b.get_x() + b.get_width()/2.0, y + 0.008, f'{y:.2f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

    ax2.axhline(0.5, color='gray', linestyle='--', linewidth=1, label='Chance (0.50)')
    ax2.set_ylabel('PGD-10 Macro ROC-AUC', fontsize=11, fontweight='bold')
    ax2.set_title('B: Attacked Performance Across Age Cohorts', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xticks(x_age)
    ax2.set_xticklabels(age_tiers, fontsize=10, fontweight='bold')
    ax2.set_xlabel('Age Cohort (Years)', fontsize=11, fontweight='bold')
    ax2.set_ylim(0.0, 0.40)
    ax2.legend(loc='upper right', frameon=True, fontsize=8)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig3_demographic_subgroup_disparity.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

if __name__ == '__main__':
    generate_figure_1()
    generate_figure_2()
    generate_figure_3()
    print("All Stage 3A figures generated successfully.")
