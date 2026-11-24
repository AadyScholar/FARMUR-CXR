"""
FARMUR-CXR Research Dashboard: Styles & Visual Theme
====================================================
Dark navy / charcoal research-lab aesthetic with subtle medical-blue accents.
"""

DARK_THEME_CSS = """
<style>
    /* Global Container Adjustments */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Top Bar / Header */
    header[data-testid="stHeader"] {
        background-color: #0b0f19;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6 {
        color: #f8fafc;
        font-weight: 600;
        letter-spacing: -0.02em;
    }
    
    /* Scientific Metric Card */
    .metric-card {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    }
    .metric-card:hover {
        border-color: #38bdf8;
        transition: border-color 0.2s ease-in-out;
    }
    .metric-title {
        color: #94a3b8;
        font-size: 0.82rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 1.85rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }
    .metric-subtitle {
        color: #64748b;
        font-size: 0.78rem;
        margin-top: 4px;
    }

    /* Status Badges */
    .badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }
    .badge-completed {
        background-color: rgba(52, 211, 153, 0.15);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.3);
    }
    .badge-pending {
        background-color: rgba(251, 191, 36, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.3);
    }
    .badge-not-started {
        background-color: rgba(148, 163, 184, 0.15);
        color: #94a3b8;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .badge-saturated {
        background-color: rgba(248, 113, 113, 0.15);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.3);
    }
    .badge-active {
        background-color: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    
    /* Callout & Scientific Notice Boxes */
    .callout-box {
        background-color: #0f172a;
        border-left: 4px solid #38bdf8;
        border-radius: 4px;
        padding: 14px 18px;
        margin: 16px 0;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #cbd5e1;
    }
    .callout-box.warning {
        border-left-color: #fbbf24;
        background-color: rgba(251, 191, 36, 0.06);
    }
    .callout-box.danger {
        border-left-color: #f87171;
        background-color: rgba(248, 113, 113, 0.06);
    }
    
    /* Monospace Data Tag */
    .data-tag {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        background-color: #1e293b;
        color: #38bdf8;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.8rem;
    }
</style>
"""

PLOTLY_TEMPLATE = {
    "layout": {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": "#cbd5e1", "family": "-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif"},
        "xaxis": {
            "gridcolor": "#1e293b",
            "linecolor": "#334155",
            "zerolinecolor": "#1e293b",
            "tickfont": {"color": "#94a3b8", "size": 11}
        },
        "yaxis": {
            "gridcolor": "#1e293b",
            "linecolor": "#334155",
            "zerolinecolor": "#1e293b",
            "tickfont": {"color": "#94a3b8", "size": 11}
        },
        "colorway": ["#38bdf8", "#34d399", "#818cf8", "#fbbf24", "#f87171", "#c084fc"],
        "legend": {
            "bgcolor": "rgba(17, 24, 39, 0.7)",
            "bordercolor": "#1f2937",
            "borderwidth": 1,
            "font": {"color": "#e2e8f0"}
        },
        "margin": {"t": 40, "b": 40, "l": 40, "r": 20}
    }
}
