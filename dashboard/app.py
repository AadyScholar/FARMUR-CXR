"""
FARMUR-CXR Research Dashboard
=============================
Interactive Visual Exploration of Robustness, Demographic Fairness,
and Clinical Metrics for Chest X-ray Classification.

Author: B.Tech Project FARMUR-CXR
Framework: Streamlit & Plotly
Theme: Dark Research Laboratory
"""

import sys
import os
import streamlit as st
import pandas as pd
import numpy as np

# Ensure dashboard directory and parent directory are in sys.path
dashboard_dir = os.path.dirname(os.path.abspath(__file__))
if dashboard_dir not in sys.path:
    sys.path.insert(0, dashboard_dir)
parent_dir = os.path.dirname(dashboard_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from styles import DARK_THEME_CSS
    from data_loader import (
        load_summary_metrics,
        load_predictions,
        load_saturation_audit,
        load_probability_distributions,
        get_per_class_dataframe,
        TARGET_CLASSES
    )
    from plots import (
        create_pathology_metrics_bar,
        create_confusion_matrix_heatmap,
        create_probability_boxplots,
        create_threshold_saturation_barchart,
        create_demographic_fairness_bar,
        create_individual_sample_gauge_bars
    )
except ImportError:
    from dashboard.styles import DARK_THEME_CSS
    from dashboard.data_loader import (
        load_summary_metrics,
        load_predictions,
        load_saturation_audit,
        load_probability_distributions,
        get_per_class_dataframe,
        TARGET_CLASSES
    )
    from dashboard.plots import (
        create_pathology_metrics_bar,
        create_confusion_matrix_heatmap,
        create_probability_boxplots,
        create_threshold_saturation_barchart,
        create_demographic_fairness_bar,
        create_individual_sample_gauge_bars
    )

# Page configuration
st.set_page_config(
    page_title="FARMUR-CXR Research Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom Dark Lab styling
st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data Loading & Validation
# ---------------------------------------------------------------------------
metrics_data, metrics_err = load_summary_metrics()
predictions_df, pred_err = load_predictions()
audit_data, audit_err = load_saturation_audit()
dist_df, dist_err = load_probability_distributions()

has_data_errors = any([metrics_err, pred_err, audit_err, dist_err])


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<h3 style='margin-bottom:2px; color:#f8fafc;'>🔬 FARMUR-CXR</h3>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.78rem; color:#94a3b8; margin-top:0;'>Medical AI Research Dashboard</p>", unsafe_allow_html=True)
    st.markdown("---")

    nav_selection = st.radio(
        "Navigation",
        options=[
            "Executive Overview",
            "Pathology Performance",
            "Prediction Saturation Audit",
            "Demographic Fairness",
            "Individual Prediction Explorer",
            "Experiment History"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown("<div style='font-size:0.8rem; color:#94a3b8;'><b>Current Baseline:</b> B1 (DenseNet-121)</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.8rem; color:#94a3b8;'><b>Validation Cohort:</b> 202 Frontal Images</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.8rem; color:#94a3b8;'><b>Threshold:</b> 0.5 (Experimental)</div>", unsafe_allow_html=True)
    st.markdown("<div style='margin-top:10px;'><span class='badge badge-completed'>Stage B1 Completed</span></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Error State Display
# ---------------------------------------------------------------------------
if has_data_errors:
    st.error("⚠️ One or more required result files could not be loaded:")
    for err in [metrics_err, pred_err, audit_err, dist_err]:
        if err:
            st.warning(f"• {err}")
    st.stop()


# ---------------------------------------------------------------------------
# SECTION A: EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------------
if nav_selection == "Executive Overview":
    st.markdown("## 🔬 Executive Research Overview")
    st.markdown(
        "**FARMUR-CXR** investigates two interrelated questions in clinical AI: "
        "**(1) Adversarial Robustness** against input perturbations, and "
        "**(2) Demographic Fairness** across sex and age subgroups for multi-label chest X-ray classification. "
        "This dashboard visualizes the reliable baseline evaluation (**Stage B1**) conducted on the CheXpert validation cohort."
    )

    overall = metrics_data["overall_summary"]

    # KPI Metric Cards Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Macro-F1 Score</div>
            <div class="metric-value">{overall['macro_f1']:.4f}</div>
            <div class="metric-subtitle">Thresh = 0.5 (Experimental)</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Macro ROC-AUC</div>
            <div class="metric-value">{overall['macro_roc_auc']:.4f}</div>
            <div class="metric-subtitle">Threshold-Independent</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Macro Soft-F1 Loss</div>
            <div class="metric-value">{overall['macro_soft_f1_loss']:.4f}</div>
            <div class="metric-subtitle">Exact B0 Objective</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Macro Precision</div>
            <div class="metric-value">{overall['macro_precision']:.4f}</div>
            <div class="metric-subtitle">All 5 Target Classes</div>
        </div>
        """, unsafe_allow_html=True)
    with c5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Macro Sensitivity</div>
            <div class="metric-value">{overall['macro_sensitivity']:.4f}</div>
            <div class="metric-subtitle">True Positive Recall</div>
        </div>
        """, unsafe_allow_html=True)
    with c6:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Macro Specificity</div>
            <div class="metric-value">{overall['macro_specificity']:.4f}</div>
            <div class="metric-subtitle">True Negative Rate</div>
        </div>
        """, unsafe_allow_html=True)

    # Scientific Callouts & Disclaimers
    st.markdown("""
    <div class="callout-box warning">
        <b>Scientific Integrity & Methodological Warning:</b><br>
        Direct numerical comparison between the original B0 baseline record (reported validation Macro-F1 of 0.56 / loss 0.45) 
        and Stage B1 metrics is <b>scientifically invalid</b>. The B0 numbers were evaluated on a single batch of 16 images 
        subjected to aggressive random augmentation (shear, zoom, rotation, shifts, flip). Stage B1 represents the 
        first genuine evaluation across all <b>202 frontal validation images</b> with deterministic, unaugmented preprocessing.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="callout-box">
        <b>Experimental Threshold Specification:</b><br>
        The classification threshold of <code>T = 0.5</code> is utilized strictly as an experimental reference point matching 
        B0 training definitions. It is <b>not clinically validated</b> or optimized for clinical screening sensitivity.
    </div>
    """, unsafe_allow_html=True)

    # High-level Class Performance Table
    st.markdown("### Evaluation Summary by Target Pathology (N = 202)")
    df_classes = get_per_class_dataframe(metrics_data)
    st.dataframe(
        df_classes[["Pathology", "Prevalence", "Precision", "Sensitivity (Recall)", "Specificity", "F1-Score", "ROC-AUC", "Status"]],
        use_container_width=True,
        hide_index=True
    )


# ---------------------------------------------------------------------------
# SECTION B: PATHOLOGY PERFORMANCE
# ---------------------------------------------------------------------------
elif nav_selection == "Pathology Performance":
    st.markdown("## 📊 Pathology-Specific Performance")
    st.markdown(
        "Multi-label performance evaluation across the five target pathologies in strict B0 ordering. "
        "Notice the fundamental bifurcation between actively discriminating classes and saturated classes."
    )

    df_classes = get_per_class_dataframe(metrics_data)

    # Comparative Metric Bar Chart
    fig_bar = create_pathology_metrics_bar(df_classes)
    st.plotly_chart(fig_bar, use_container_width=True)

    # Detailed Confusion Matrices
    st.markdown("### Confusion Matrices (Threshold = 0.5)")
    st.markdown(
        "Examine the 2x2 confusion outcomes. Notice that for Atelectasis, Edema, and Pleural Effusion, "
        "True Negatives ($TN$) and False Negatives ($FN$) are exactly zero because the model predicts positive for every case."
    )

    cm_cols = st.columns(5)
    for idx, cls in enumerate(TARGET_CLASSES):
        m = metrics_data["overall_summary"]["per_class"][cls]
        with cm_cols[idx]:
            status_color = "#f87171" if cls in ["Atelectasis", "Edema", "Pleural Effusion"] else "#34d399"
            status_text = "Saturated (1.0)" if cls in ["Atelectasis", "Edema", "Pleural Effusion"] else "Discriminating"
            st.markdown(f"<div style='text-align:center; font-weight:600; color:{status_color};'>{cls}<br><span style='font-size:0.75rem;'>{status_text}</span></div>", unsafe_allow_html=True)
            cm_fig = create_confusion_matrix_heatmap(m["tp"], m["fp"], m["tn"], m["fn"], cls)
            st.plotly_chart(cm_fig, use_container_width=True)

    # Deep-dive comparative insight table
    st.markdown("### Granular Clinical Metrics Table")
    st.dataframe(df_classes, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# SECTION C: PREDICTION SATURATION AUDIT
# ---------------------------------------------------------------------------
elif nav_selection == "Prediction Saturation Audit":
    st.markdown("## ⚠️ Prediction Saturation Audit (Stage B1.1)")
    st.markdown(
        "Diagnostic investigation into the mathematical and physical causes of prediction saturation "
        "observed in the baseline B0 DenseNet-121 model."
    )

    # Probability Distribution Box Plots
    st.markdown("### Predicted Probability Distributions across the Cohort (N = 202)")
    fig_box = create_probability_boxplots(predictions_df)
    st.plotly_chart(fig_box, use_container_width=True)

    # Threshold Proportion Breakdown
    st.markdown("### Distribution Proportions by Threshold Bins")
    fig_thresh = create_threshold_saturation_barchart(dist_df)
    st.plotly_chart(fig_thresh, use_container_width=True)

    # Statistical Percentiles Table
    st.markdown("### Statistical Percentiles & Range Audit")
    st.dataframe(dist_df, use_container_width=True, hide_index=True)

    # Diagnostic Root Cause & Mathematical Evidence
    st.markdown("### Root Cause Analysis & Empirical Evidence")
    
    audit_weights = audit_data["model_weights_and_gradient_audit"]
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class="callout-box danger">
            <b>Observed Phenomenon: Extreme Logit Saturation</b><br>
            • For <b>Atelectasis</b>, <b>Edema</b>, and <b>Pleural Effusion</b>, 100% of validation predictions are exactly <code>1.000000</code>.<br>
            • DenseNet-121 pooled features are non-negative ReLU activations ($\sum h_j \approx 375$).<br>
            • When dot-producted with positive kernel weights (mean $\sim +0.04$), pre-sigmoid logits reach <b>z = +20 to +28</b>.<br>
            • Since $\sigma(z) > 1 - 10^{-7}$ for $z > 16$, standard 32-bit floating point rounds outputs identically to 1.0.
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="callout-box warning">
            <b>Physical Proof in RMSprop Optimizer State:</b><br>
            • Inspection of the second-moment gradient accumulators ($v_t$) saved inside <code>FARMUR_CXR_B0.keras</code> reveals:
              <br>— <b>Cardiomegaly:</b> $v \sim 10^{-5}$ (Active learning)
              <br>— <b>Consolidation:</b> $v \sim 10^{-5}$ (Active learning)
              <br>— <b>Atelectasis:</b> $v = 1.53 \\times 10^{-18}$ (Near machine zero)
              <br>— <b>Edema:</b> $v = 5.79 \\times 10^{-18}$ (Near machine zero)
              <br>— <b>Pleural Effusion:</b> $v = 7.83 \\times 10^{-18}$ (Near machine zero)
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="callout-box">
        <b>Scientific Interpretation:</b><br>
        The extremely small RMSprop gradient accumulators ($10^{-17}$ to $10^{-18}$) and saturated logits ($z > 20$) are 
        <b>evidence consistent with gradient vanishing and possible optimization stagnation</b> during the 2 epochs of Kaggle training. 
        In sigmoid activation units, the derivative $\sigma'(z) = \hat{y}(1 - \hat{y})$ approaches zero as $\hat{y} \to 1.0$. 
        While this strongly suggests training stagnation on a flat loss plateau, further training experiments (Stage B1.2) 
        are necessary before treating the exact failure mechanism as conclusively proven.
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SECTION D: FAIRNESS ANALYSIS
# ---------------------------------------------------------------------------
elif nav_selection == "Demographic Fairness":
    st.markdown("## ⚖️ Demographic Fairness Analysis")
    st.markdown(
        "Evaluation of model performance across demographic subgroups (Sex and Age). "
        "Subgroup disparity gaps are reported alongside sample sizes and clinical prevalence."
    )

    demo = metrics_data["demographics_summary"]
    disparities = demo["disparities"]

    # Sex Subgroup Analysis
    st.markdown("### 1. Sex-Based Subgroup Evaluation")
    col_sex1, col_sex2 = st.columns([2, 1])
    with col_sex1:
        fig_sex = create_demographic_fairness_bar(demo["by_sex"], title="Performance by Sex (Female vs Male)")
        st.plotly_chart(fig_sex, use_container_width=True)
    with col_sex2:
        st.markdown(f"""
        <div class="metric-card" style="margin-top:20px;">
            <div class="metric-title">Sex Macro-F1 Gap</div>
            <div class="metric-value">{disparities.get('sex_macro_f1_gap', 0):.4f}</div>
            <div class="metric-subtitle">|Female (0.4370) - Male (0.4411)|</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Sex Macro-AUC Gap</div>
            <div class="metric-value">{disparities.get('sex_macro_auc_gap', 0):.4f}</div>
            <div class="metric-subtitle">|Female (0.5737) - Male (0.6278)|</div>
        </div>
        """, unsafe_allow_html=True)

    # Age Subgroup Analysis
    st.markdown("### 2. Age-Based Subgroup Evaluation")
    col_age1, col_age2 = st.columns([2, 1])
    with col_age1:
        fig_age = create_demographic_fairness_bar(demo["by_age_bin"], title="Performance by Age Bracket (<=40, 41-60, 61-75, >75)")
        st.plotly_chart(fig_age, use_container_width=True)
    with col_age2:
        st.markdown(f"""
        <div class="metric-card" style="margin-top:20px;">
            <div class="metric-title">Age Macro-F1 Gap</div>
            <div class="metric-value">{disparities.get('age_macro_f1_gap', 0):.4f}</div>
            <div class="metric-subtitle">Max - Min across age brackets</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Age Macro-AUC Gap</div>
            <div class="metric-value">{disparities.get('age_macro_auc_gap', 0):.4f}</div>
            <div class="metric-subtitle">Max - Min across age brackets</div>
        </div>
        """, unsafe_allow_html=True)

    # Detailed Subgroup Metrics Table
    st.markdown("### Subgroup Summary Table")
    age_rows = []
    for ab, data in demo["by_age_bin"].items():
        age_rows.append({
            "Subgroup": f"Age: {ab}",
            "Sample Size (n)": data["n_samples"],
            "Macro-F1": data["macro_f1"],
            "Macro-AUC": data["macro_roc_auc"],
            "Precision": data["macro_precision"],
            "Sensitivity": data["macro_sensitivity"],
            "Specificity": data["macro_specificity"]
        })
    for sex, data in demo["by_sex"].items():
        age_rows.append({
            "Subgroup": f"Sex: {sex}",
            "Sample Size (n)": data["n_samples"],
            "Macro-F1": data["macro_f1"],
            "Macro-AUC": data["macro_roc_auc"],
            "Precision": data["macro_precision"],
            "Sensitivity": data["macro_sensitivity"],
            "Specificity": data["macro_specificity"]
        })
    st.dataframe(pd.DataFrame(age_rows), use_container_width=True, hide_index=True)

    # Scientific Caution & Interpretation
    st.markdown("""
    <div class="callout-box warning">
        <b>Critical Epidemiological & Methodological Caveats:</b><br>
        1. <b>Prevalence & Collapse Influence:</b> The apparent Age Macro-F1 gap (0.2424) is <b>potentially influenced 
        by disease prevalence disparities and prediction saturation</b>. Older cohorts naturally have higher disease prevalence 
        (e.g., Atelectasis is 52% in >75 vs 14% in <=40). Because the model trivially outputs positive for saturated classes, 
        its F1 score is mathematically elevated on high-prevalence groups ($F_1 = \\frac{2TP}{2TP+FP+FN}$).<br>
        2. <b>Sample Size Limitations:</b> Subgroup sample sizes (e.g., n=29 for <=40) produce wider confidence intervals. 
        Observed performance gaps reflect empirical observations on $N=202$ and <b>do not establish algorithmic discrimination</b>.<br>
        3. <b>Unresolved Questions:</b> Whether genuine algorithmic bias exists independent of prevalence can only be determined 
        after retraining uncollapsed models and evaluating with calibrated thresholds.
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SECTION E: INDIVIDUAL PREDICTION EXPLORER
# ---------------------------------------------------------------------------
elif nav_selection == "Individual Prediction Explorer":
    st.markdown("## 🔍 Individual Validation Sample Explorer")
    st.markdown(
        "Inspect individual validation samples, comparing the model's continuous probability outputs "
        "against clinical ground truth labels. All processing is local; no clinical images or identifiers are transmitted."
    )

    # Privacy & Filter Controls
    c_f1, c_f2, c_f3 = st.columns(3)
    with c_f1:
        sex_filter = st.selectbox("Filter by Sex", options=["All", "Male", "Female"], index=0)
    with c_f2:
        age_filter = st.selectbox("Filter by Age Bracket", options=["All", "<=40", "41-60", "61-75", ">75"], index=0)
    with c_f3:
        pathology_filter = st.selectbox(
            "Filter by Positive Pathology",
            options=["All"] + TARGET_CLASSES,
            index=0
        )

    # Apply filters
    filtered_df = predictions_df.copy()
    if sex_filter != "All":
        filtered_df = filtered_df[filtered_df["Sex"] == sex_filter]
    if age_filter != "All":
        filtered_df = filtered_df[filtered_df["age_bin"] == age_filter]
    if pathology_filter != "All":
        filtered_df = filtered_df[filtered_df[f"true_{pathology_filter}"] == 1]

    st.markdown(f"<div style='font-size:0.85rem; color:#94a3b8; margin-bottom:10px;'>Filtered matching samples: <b>{len(filtered_df)}</b> / 202</div>", unsafe_allow_html=True)

    if len(filtered_df) == 0:
        st.warning("No validation samples match the selected filter combination.")
    else:
        # Sample selection by Anonymized Identifier (Privacy default)
        sample_options = filtered_df["anonymized_id"].tolist()
        selected_anonymized = st.selectbox("Select Anonymized Case", options=sample_options, index=0)

        selected_row = filtered_df[filtered_df["anonymized_id"] == selected_anonymized].iloc[0]

        # Case Dossier Cards
        d1, d2, d3, d4, d5 = st.columns(5)
        with d1:
            st.markdown(f"<div class='metric-card'><div class='metric-title'>Identifier</div><div style='font-size:1.1rem; font-weight:700;'>{selected_row['anonymized_id']}</div></div>", unsafe_allow_html=True)
        with d2:
            st.markdown(f"<div class='metric-card'><div class='metric-title'>Sex</div><div style='font-size:1.1rem; font-weight:700;'>{selected_row['Sex']}</div></div>", unsafe_allow_html=True)
        with d3:
            st.markdown(f"<div class='metric-card'><div class='metric-title'>Age</div><div style='font-size:1.1rem; font-weight:700;'>{selected_row['Age']} yrs ({selected_row['age_bin']})</div></div>", unsafe_allow_html=True)
        with d4:
            st.markdown(f"<div class='metric-card'><div class='metric-title'>View / Projection</div><div style='font-size:1.1rem; font-weight:700;'>{selected_row['Frontal/Lateral']} ({selected_row['AP/PA']})</div></div>", unsafe_allow_html=True)
        with d5:
            st.markdown(f"<div class='metric-card'><div class='metric-title'>Patient ID (Masked)</div><div style='font-size:1.1rem; font-weight:700;'>{selected_row['patient_id'][:4]}***</div></div>", unsafe_allow_html=True)

        # Gauge Chart
        st.markdown("### Model Predictions vs. Ground Truth")
        gauge_fig = create_individual_sample_gauge_bars(selected_row)
        st.plotly_chart(gauge_fig, use_container_width=True)

        # Tabular Breakdown for Selected Sample
        sample_table = []
        for cls in TARGET_CLASSES:
            prob = selected_row[f"prob_{cls}"]
            call = selected_row[f"pred_{cls}"]
            true = selected_row[f"true_{cls}"]
            if call == 1 and true == 1:
                eval_tag = "True Positive (TP)"
            elif call == 1 and true == 0:
                eval_tag = "False Positive (FP)"
            elif call == 0 and true == 0:
                eval_tag = "True Negative (TN)"
            else:
                eval_tag = "False Negative (FN)"
            sample_table.append({
                "Target Pathology": cls,
                "Ground Truth (0/1)": true,
                "Continuous Probability": f"{prob:.6f}",
                "Binarized Prediction (T=0.5)": call,
                "Clinical Outcome Status": eval_tag
            })
        st.dataframe(pd.DataFrame(sample_table), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# SECTION F: EXPERIMENT HISTORY & ROADMAP
# ---------------------------------------------------------------------------
elif nav_selection == "Experiment History":
    st.markdown("## 📜 Experiment History & Scientific Roadmap")
    st.markdown(
        "Traceable chronological log of all implemented stages, diagnostic audits, "
        "and future research directions for the FARMUR-CXR project."
    )

    roadmap_data = [
        {
            "Stage": "B0",
            "Title": "Original Kaggle Baseline",
            "Status": "COMPLETED",
            "Badge": "badge-completed",
            "Description": "DenseNet-121 initialized with ImageNet weights; frozen backbone; trained for 2 epochs on CheXpert with macro-soft-F1 loss and RMSprop (lr=0.001). Validation evaluated on 1 single augmented batch of 16 images.",
            "Key Outcome": "Reported validation Macro-F1 = 0.56, Loss = 0.45 (provenance reference only)."
        },
        {
            "Stage": "B1",
            "Title": "Reliable Baseline Evaluation",
            "Status": "COMPLETED",
            "Badge": "badge-completed",
            "Description": "Evaluated all 202 frontal validation images deterministically without data augmentation. Computed full per-class precision, sensitivity, specificity, F1, ROC-AUC, and demographic subgroup metrics.",
            "Key Outcome": "Macro-F1 = 0.4370, Macro-AUC = 0.6019. Established genuine benchmark."
        },
        {
            "Stage": "B1.1",
            "Title": "Prediction Saturation Audit",
            "Status": "COMPLETED",
            "Badge": "badge-completed",
            "Description": "Diagnostic investigation into output distributions. Discovered that Atelectasis, Edema, and Pleural Effusion are 100% collapsed to 1.000000 due to pre-sigmoid logits (+20 to +28) and vanishing gradients (RMSprop accumulators ~ 10^-17).",
            "Key Outcome": "Demonstrated that B0 learning was confined to Cardiomegaly and Consolidation."
        },
        {
            "Stage": "B1.2",
            "Title": "Training Mechanism Audit",
            "Status": "PENDING",
            "Badge": "badge-pending",
            "Description": "Investigate alternative loss functions (BCE with positive weighting vs Soft-F1) and backbone fine-tuning mechanisms to prevent logit collapse before proceeding to robustness.",
            "Key Outcome": "Formal hypothesis testing on training dynamics."
        },
        {
            "Stage": "B2",
            "Title": "Adversarial Robustness Evaluation",
            "Status": "NOT STARTED",
            "Badge": "badge-not-started",
            "Description": "Benchmark baseline models under white-box adversarial attacks (FGSM and PGD with L-infinity epsilon budgets) to measure diagnostic degradation.",
            "Key Outcome": "Adversarial vulnerability baseline."
        },
        {
            "Stage": "B3 / B4",
            "Title": "Robustness Enhancement & Fairness Interventions",
            "Status": "PROPOSED FUTURE DIRECTION",
            "Badge": "badge-not-started",
            "Description": "Proposed future research directions: Investigate adversarial training (TRADES / FARMUR-CXR) and group-margin constraints to improve clean accuracy while maintaining robustness and demographic equity.",
            "Key Outcome": "Proposed research goal (not approved for execution)."
        }
    ]

    for item in roadmap_data:
        st.markdown(f"""
        <div class="metric-card" style="margin-bottom:16px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div style="font-size:1.15rem; font-weight:700; color:#f8fafc;">
                    {item['Stage']}: {item['Title']}
                </div>
                <div>
                    <span class="badge {item['Badge']}">{item['Status']}</span>
                </div>
            </div>
            <div style="color:#94a3b8; font-size:0.88rem; margin:8px 0;">
                {item['Description']}
            </div>
            <div style="color:#38bdf8; font-size:0.83rem; font-weight:500;">
                <b>Key Finding / Objective:</b> {item['Key Outcome']}
            </div>
        </div>
        """, unsafe_allow_html=True)
