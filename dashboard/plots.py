"""
FARMUR-CXR Research Dashboard: Interactive Plotly Visualizations
================================================================
Scientific visualizations styled for dark research laboratory theme.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys

# Ensure dashboard directory is in sys.path for direct script execution
_dashboard_dir = os.path.dirname(os.path.abspath(__file__))
if _dashboard_dir not in sys.path:
    sys.path.insert(0, _dashboard_dir)

try:
    from styles import PLOTLY_TEMPLATE
except ImportError:
    from dashboard.styles import PLOTLY_TEMPLATE

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]


def create_pathology_metrics_bar(df_metrics: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Precision, Sensitivity, Specificity, F1, and AUC."""
    fig = go.Figure()

    metrics = [
        ("Precision", "#38bdf8"),
        ("Sensitivity (Recall)", "#34d399"),
        ("Specificity", "#818cf8"),
        ("F1-Score", "#fbbf24"),
        ("ROC-AUC", "#c084fc")
    ]

    for metric_name, color in metrics:
        fig.add_trace(go.Bar(
            name=metric_name,
            x=df_metrics["Pathology"],
            y=df_metrics[metric_name],
            marker_color=color,
            text=[f"{v:.3f}" if pd.notna(v) else "N/A" for v in df_metrics[metric_name]],
            textposition="auto"
        ))

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        barmode="group",
        title={"text": "Pathology Performance Metrics (Threshold = 0.5)", "font": {"size": 15, "color": "#f8fafc"}},
        yaxis={"title": "Metric Value", "range": [0, 1.05]},
        xaxis={"title": "Target Pathology"},
        height=380,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    return fig


def create_confusion_matrix_heatmap(tp: int, fp: int, tn: int, fn: int, title: str) -> go.Figure:
    """Renders a styled 2x2 confusion matrix heatmap."""
    total = tp + fp + tn + fn
    z = [[tn, fp], [fn, tp]]
    
    # Custom annotations
    annotations = [
        f"True Neg (TN)<br><b>{tn}</b> ({tn/total*100:.1f}%)",
        f"False Pos (FP)<br><b>{fp}</b> ({fp/total*100:.1f}%)",
        f"False Neg (FN)<br><b>{fn}</b> ({fn/total*100:.1f}%)",
        f"True Pos (TP)<br><b>{tp}</b> ({tp/total*100:.1f}%)"
    ]
    text_matrix = [[annotations[0], annotations[1]], [annotations[2], annotations[3]]]

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=["Pred Negative (0)", "Pred Positive (1)"],
        y=["True Negative (0)", "True Positive (1)"],
        text=text_matrix,
        texttemplate="%{text}",
        textfont={"size": 12, "color": "#f8fafc"},
        colorscale=[[0, "#0f172a"], [0.5, "#1e3a8a"], [1, "#0284c7"]],
        showscale=False
    ))

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title={"text": f"Confusion Matrix: {title}", "font": {"size": 13, "color": "#f8fafc"}},
        yaxis={"autorange": "reversed"},
        height=260,
        margin={"t": 35, "b": 35, "l": 50, "r": 20}
    )
    return fig


def create_probability_boxplots(df_predictions: pd.DataFrame) -> go.Figure:
    """Renders probability distribution box plots for each target pathology."""
    fig = go.Figure()

    colors = {
        "Atelectasis": "#f87171",
        "Cardiomegaly": "#38bdf8",
        "Consolidation": "#34d399",
        "Edema": "#f87171",
        "Pleural Effusion": "#f87171"
    }

    for cls in TARGET_CLASSES:
        col = f"prob_{cls}"
        fig.add_trace(go.Box(
            y=df_predictions[col],
            name=cls,
            marker_color=colors.get(cls, "#38bdf8"),
            boxpoints="outliers",
            jitter=0.2
        ))

    # Add reference threshold line
    fig.add_hline(y=0.5, line_dash="dash", line_color="#fbbf24", annotation_text="Threshold (0.5)", annotation_position="top right")

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title={"text": "Predicted Probability Distributions by Pathology", "font": {"size": 15, "color": "#f8fafc"}},
        yaxis={"title": "Predicted Probability", "range": [-0.05, 1.05]},
        xaxis={"title": "Pathology"},
        height=360,
        showlegend=False
    )
    return fig


def create_threshold_saturation_barchart(df_dist: pd.DataFrame) -> go.Figure:
    """Bar chart illustrating percentage of predictions above 0.5, 0.9, 0.99 and below 0.1."""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="> 0.5 (Positive Call)",
        x=df_dist["Pathology"],
        y=df_dist["Pct_gt_0.5"],
        marker_color="#38bdf8"
    ))
    fig.add_trace(go.Bar(
        name="> 0.90 (High Confidence)",
        x=df_dist["Pathology"],
        y=df_dist["Pct_gt_0.9"],
        marker_color="#fbbf24"
    ))
    fig.add_trace(go.Bar(
        name="> 0.99 (Saturated)",
        x=df_dist["Pathology"],
        y=df_dist["Pct_gt_0.99"],
        marker_color="#f87171"
    ))
    fig.add_trace(go.Bar(
        name="< 0.10 (Negative Cluster)",
        x=df_dist["Pathology"],
        y=df_dist["Pct_lt_0.1"],
        marker_color="#94a3b8"
    ))

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        barmode="group",
        title={"text": "Prediction Distribution Proportions (% of Cohort)", "font": {"size": 15, "color": "#f8fafc"}},
        yaxis={"title": "Percentage of Predictions (%)", "range": [0, 105]},
        height=340,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    return fig


def create_demographic_fairness_bar(demo_data: Dict[str, Any], title: str = "Subgroup Performance Comparison") -> go.Figure:
    """Grouped bar chart for demographic subgroup Macro-F1 and Macro-AUC."""
    groups = list(demo_data.keys())
    macro_f1s = [demo_data[g]["macro_f1"] for g in groups]
    macro_aucs = [demo_data[g]["macro_roc_auc"] if demo_data[g]["macro_roc_auc"] is not None else 0 for g in groups]
    sample_sizes = [demo_data[g]["n_samples"] for g in groups]

    labels_with_n = [f"{g} (n={n})" for g, n in zip(groups, sample_sizes)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Macro-F1",
        x=labels_with_n,
        y=macro_f1s,
        marker_color="#38bdf8",
        text=[f"{v:.3f}" for v in macro_f1s],
        textposition="auto"
    ))
    fig.add_trace(go.Bar(
        name="Macro-AUC",
        x=labels_with_n,
        y=macro_aucs,
        marker_color="#818cf8",
        text=[f"{v:.3f}" if v > 0 else "N/A" for v in macro_aucs],
        textposition="auto"
    ))

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        barmode="group",
        title={"text": title, "font": {"size": 15, "color": "#f8fafc"}},
        yaxis={"title": "Score", "range": [0, 1.05]},
        height=320,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    return fig


def create_individual_sample_gauge_bars(sample_row: pd.Series) -> go.Figure:
    """Horizontal bar chart showing the 5 predicted probabilities vs 0.5 threshold for a single sample."""
    probs = [sample_row[f"prob_{cls}"] for cls in TARGET_CLASSES]
    trues = [sample_row[f"true_{cls}"] for cls in TARGET_CLASSES]

    # Color code bar by match/ground truth
    colors = []
    for p, t in zip(probs, trues):
        call = 1 if p >= 0.5 else 0
        if call == 1 and t == 1:
            colors.append("#34d399")  # True Positive (Green)
        elif call == 1 and t == 0:
            colors.append("#f87171")  # False Positive (Red)
        elif call == 0 and t == 0:
            colors.append("#38bdf8")  # True Negative (Blue)
        else:
            colors.append("#fbbf24")  # False Negative (Amber)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=probs,
        y=TARGET_CLASSES,
        orientation="h",
        marker_color=colors,
        text=[f"Prob: {p:.4f} | True: {t}" for p, t in zip(probs, trues)],
        textposition="inside",
        textfont={"color": "#f8fafc", "size": 11}
    ))

    # Add 0.5 decision threshold
    fig.add_vline(x=0.5, line_dash="dash", line_color="#cbd5e1", annotation_text="0.5 Decision Boundary", annotation_position="top")

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title={"text": "Predicted Probabilities vs. Ground Truth", "font": {"size": 14, "color": "#f8fafc"}},
        xaxis={"title": "Predicted Probability", "range": [0, 1.05]},
        yaxis={"autorange": "reversed"},
        height=280,
        margin={"t": 35, "b": 35, "l": 110, "r": 20}
    )
    return fig
