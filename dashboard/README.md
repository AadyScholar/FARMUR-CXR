# FARMUR-CXR Research Dashboard

Interactive visual research dashboard for exploring diagnostic performance, adversarial robustness, and demographic fairness in medical AI for multi-label chest X-ray classification.

---

## 1. Overview & Architecture

The dashboard is designed for university research demonstrations, presenting empirical findings from the **FARMUR-CXR** project on the CheXpert validation dataset ($N = 202$ frontal X-rays).

### Directory Structure

```
dashboard/
├── app.py              # Main Streamlit application with multi-section sidebar routing
├── data_loader.py      # Cached data loaders with defensive schema validation
├── plots.py            # Scientific Plotly visualization builders (Dark Lab theme)
├── styles.py           # Custom CSS styling (dark navy / charcoal research theme)
└── README.md           # Documentation and launch instructions
```

---

## 2. Dashboard Sections

1. **Executive Overview:** High-level research summary, cohort KPIs (Macro-F1, Macro-AUC, Macro Precision, Sensitivity, Specificity), and explicit scientific warnings regarding the non-comparability of B0's 16-image augmented result.
2. **Pathology Performance:** Granular multi-label analysis of all 5 target diseases, interactive confusion matrix heatmaps, and clear distinction between active and collapsed classes.
3. **Prediction Saturation Audit:** Distribution box plots, threshold percentiles, and root-cause analysis documenting pre-sigmoid logit saturation ($z > 20$) and RMSprop gradient vanishing ($v_t \sim 10^{-17}$).
4. **Demographic Fairness:** Male vs. Female performance, age-bracket breakdown ($\le 40, 41\text{--}60, 61\text{--}75, >75$), and epidemiological discussion of how prevalence differences interact with collapsed predictions.
5. **Individual Prediction Explorer:** Local, anonymized case-by-case inspector with demographic filtering, probability gauges, and ground truth comparisons.
6. **Experiment History & Roadmap:** Formal chronological tracking of stages B0, B1, B1.1, B1.2, B2, and proposed future directions (B3/B4).

---

## 3. How to Launch the Dashboard

From the project root directory (`/Users/aady/Documents/Minor antigrav`), activate the virtual environment and run:

```bash
# Option 1: Direct execution using the project's virtual environment
.venv/bin/streamlit run dashboard/app.py

# Option 2: After activating the virtual environment
source .venv/bin/activate
streamlit run dashboard/app.py
```

The application will open automatically in your browser at `http://localhost:8501`.

---

## 4. Scientific Integrity & Privacy Principles

- **No Hardcoded Metrics:** All numbers, distributions, and confusion matrices are dynamically parsed from the versioned files in `results/`.
- **Read-Only Operation:** The dashboard never writes to or alters any model checkpoints, weights, or existing results.
- **Privacy by Default:** Patient identifiers are anonymized (`Sample #001` ... `Sample #202`), and all processing remains strictly local.
