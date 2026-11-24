"""
FARMUR-CXR Research Dashboard: Data Loaders
===========================================
Safe, cached data loaders for project result files.
"""

import os
import json
from typing import Tuple, Optional, Dict, Any
import pandas as pd
import streamlit as st

# Default file paths relative to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

METRICS_JSON_PATH = os.path.join(RESULTS_DIR, "b1_summary_metrics.json")
PREDICTIONS_CSV_PATH = os.path.join(RESULTS_DIR, "b1_predictions.csv")
AUDIT_JSON_PATH = os.path.join(RESULTS_DIR, "b1_1_saturation_audit.json")
PROB_DIST_CSV_PATH = os.path.join(RESULTS_DIR, "b1_1_probability_distributions.csv")

TARGET_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]


@st.cache_data(show_spinner=False)
def load_summary_metrics(filepath: str = METRICS_JSON_PATH) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Loads and validates b1_summary_metrics.json."""
    if not os.path.exists(filepath):
        return None, f"Summary metrics file not found at: {filepath}"
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "overall_summary" not in data or "per_class" not in data["overall_summary"]:
            return None, "Malformed metrics JSON: missing 'overall_summary' or 'per_class' keys."
        return data, None
    except Exception as e:
        return None, f"Error parsing metrics JSON ({filepath}): {str(e)}"


@st.cache_data(show_spinner=False)
def load_predictions(filepath: str = PREDICTIONS_CSV_PATH) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Loads and validates b1_predictions.csv."""
    if not os.path.exists(filepath):
        return None, f"Predictions CSV not found at: {filepath}"
    try:
        df = pd.read_csv(filepath)
        required_cols = ["Path", "Sex", "Age", "age_bin"]
        for cls in TARGET_CLASSES:
            required_cols.extend([f"true_{cls}", f"prob_{cls}", f"pred_{cls}"])
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            return None, f"Malformed predictions CSV: missing required columns {missing}"
        
        # Add anonymized sample identifier for privacy
        df["anonymized_id"] = [f"Sample #{i+1:03d}" for i in range(len(df))]
        return df, None
    except Exception as e:
        return None, f"Error parsing predictions CSV ({filepath}): {str(e)}"


@st.cache_data(show_spinner=False)
def load_saturation_audit(filepath: str = AUDIT_JSON_PATH) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Loads and validates b1_1_saturation_audit.json."""
    if not os.path.exists(filepath):
        return None, f"Saturation audit file not found at: {filepath}"
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "model_weights_and_gradient_audit" not in data:
            return None, "Malformed audit JSON: missing 'model_weights_and_gradient_audit' key."
        return data, None
    except Exception as e:
        return None, f"Error parsing audit JSON ({filepath}): {str(e)}"


@st.cache_data(show_spinner=False)
def load_probability_distributions(filepath: str = PROB_DIST_CSV_PATH) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Loads and validates b1_1_probability_distributions.csv."""
    if not os.path.exists(filepath):
        return None, f"Probability distributions CSV not found at: {filepath}"
    try:
        df = pd.read_csv(filepath)
        if "Pathology" not in df.columns or "Mean" not in df.columns:
            return None, "Malformed distributions CSV: missing 'Pathology' or 'Mean' columns."
        return df, None
    except Exception as e:
        return None, f"Error parsing distributions CSV ({filepath}): {str(e)}"


def get_per_class_dataframe(metrics_json: Dict[str, Any]) -> pd.DataFrame:
    """Extracts a tabular per-class metric dataframe from the metrics JSON."""
    per_class = metrics_json["overall_summary"]["per_class"]
    rows = []
    for cls in TARGET_CLASSES:
        if cls in per_class:
            m = per_class[cls]
            rows.append({
                "Pathology": cls,
                "Prevalence": m.get("prevalence", 0.0),
                "Precision": m.get("precision", 0.0),
                "Sensitivity (Recall)": m.get("sensitivity_recall", 0.0),
                "Specificity": m.get("specificity", 0.0),
                "F1-Score": m.get("f1_score", 0.0),
                "ROC-AUC": m.get("roc_auc"),
                "TP": m.get("tp", 0),
                "FP": m.get("fp", 0),
                "TN": m.get("tn", 0),
                "FN": m.get("fn", 0),
                "Status": "Saturated (1.0)" if cls in ["Atelectasis", "Edema", "Pleural Effusion"] else "Active"
            })
    return pd.DataFrame(rows)
