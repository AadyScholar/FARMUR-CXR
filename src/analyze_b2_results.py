#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B2 Results Synthesis & Statistical Analysis Engine
====================================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Purpose:
--------
Synthesizes and statistically compares experimental results across arms:
  - Arm B2-A: Original Macro Soft-F1 Loss
  - Arm B2-B: Numerically Stable Binary Cross-Entropy with Logits

Statistical Methodology & Standards:
-------------------------------------
1. Five Paired Seeds:
   - Evaluates paired differences: Delta_s = Metric(B2-B, s) - Metric(B2-A, s)
     across matched seeds s in {42, 43, 44, 45, 46}.
2. Reporting:
   - Individual seed numbers, paired differences, sample mean, sample standard deviation,
     and appropriately qualified 95% confidence intervals.
3. Exploratory Epistemology:
   - Acknowledges that N=5 paired seeds provide estimates of variability across initializations
     and batch orders, but do not provide high statistical power. Formal hypothesis test p-values
     (paired t-test, Wilcoxon signed-rank test) are explicitly documented as exploratory evidence.
4. Outputs:
   - Comprehensive markdown report: results/b2/b2_loss_comparison_report.md
   - Summary CSV: results/b2/b2_seeds_summary.csv
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RESULTS_DIR: str = os.path.join(PROJECT_ROOT, "results", "b2")
DEFAULT_REPORT_PATH: str = os.path.join(DEFAULT_RESULTS_DIR, "b2_loss_comparison_report.md")
DEFAULT_SUMMARY_CSV: str = os.path.join(DEFAULT_RESULTS_DIR, "b2_seeds_summary.csv")

TARGET_CLASSES: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
SEEDS: List[int] = [42, 43, 44, 45, 46]


def load_seed_history(results_dir: str, arm: str, seed: int) -> Optional[Dict[str, Any]]:
    """Loads the history JSON file for a specific arm and seed."""
    fname = f"{arm}_seed{seed}_history.json"
    fpath = os.path.join(results_dir, fname)
    if not os.path.exists(fpath):
        return None
    with open(fpath, "r") as f:
        return json.load(f)


def compute_paired_statistics(deltas: List[float]) -> Dict[str, Any]:
    """
    Computes sample mean, standard deviation, 95% confidence interval,
    and exploratory paired t-test and Wilcoxon signed-rank p-values.
    When N=1 (single pilot seed), standard deviation, confidence intervals,
    and hypothesis tests are mathematically undefined and returned as None
    to prevent misleading zero-variance reporting.
    """
    arr = np.array(deltas, dtype=float)
    n = len(arr)
    if n == 0:
        return {}

    mean_d = float(np.mean(arr))
    if n > 1:
        std_d = float(np.std(arr, ddof=1))
        se_d = std_d / np.sqrt(n)
        if se_d > 0:
            t_crit = stats.t.ppf(0.975, df=n - 1)
            ci_lower = float(mean_d - t_crit * se_d)
            ci_upper = float(mean_d + t_crit * se_d)
            t_stat, t_pval = stats.ttest_1samp(arr, popmean=0.0)
            t_stat = float(t_stat)
            t_pval = float(t_pval)
        else:
            ci_lower = mean_d
            ci_upper = mean_d
            t_stat = None
            t_pval = None
    else:
        std_d = None
        ci_lower = None
        ci_upper = None
        t_stat = None
        t_pval = None

    # Wilcoxon signed-rank test (exploratory, requires n >= 5)
    wilcoxon_pval = None
    if n >= 5 and np.any(arr != 0):
        try:
            res = stats.wilcoxon(arr)
            wilcoxon_pval = float(res.pvalue)
        except Exception:
            pass

    return {
        "n": n,
        "mean_delta": mean_d,
        "std_delta": std_d,
        "ci_95": [ci_lower, ci_upper] if ci_lower is not None else None,
        "exploratory_ttest_pval": t_pval,
        "exploratory_wilcoxon_pval": wilcoxon_pval
    }


def synthesize_b2_results(results_dir: str = DEFAULT_RESULTS_DIR) -> Dict[str, Any]:
    """
    Parses completed B2-A and B2-B runs and produces cross-seed comparative metrics.
    """
    print(f"[Analysis] Scanning results directory: {results_dir}")
    available_seeds = []
    data_a = {}
    data_b = {}

    for s in SEEDS:
        hist_a = load_seed_history(results_dir, "b2_a", s)
        hist_b = load_seed_history(results_dir, "b2_b", s)
        if hist_a is not None and hist_b is not None:
            available_seeds.append(s)
            data_a[s] = hist_a
            data_b[s] = hist_b

    print(f"[Analysis] Found {len(available_seeds)} paired seed runs: {available_seeds}")
    if len(available_seeds) == 0:
        print("[Analysis] No paired seed runs found yet.")
        return {"n_paired_seeds": 0}

    # Extract final evaluation metrics for each seed
    table_rows = []
    auc_logit_a = []
    auc_logit_b = []
    auc_prob_a = []
    auc_prob_b = []
    f1_a = []
    f1_b = []

    per_class_deltas: Dict[str, Dict[str, List[float]]] = {
        c: {"auc_logit": [], "auc_prob": [], "f1": [], "high_sat": [], "mean_v_W": []}
        for c in TARGET_CLASSES
    }

    for s in available_seeds:
        eval_a = data_a[s]["checkpoints"][-1]["metrics"]
        eval_b = data_b[s]["checkpoints"][-1]["metrics"]

        # Macro values
        ala = eval_a["macro_roc_auc_logit"]
        alb = eval_b["macro_roc_auc_logit"]
        apa = eval_a["macro_roc_auc_prob"]
        apb = eval_b["macro_roc_auc_prob"]
        fa = eval_a["macro_f1"]
        fb = eval_b["macro_f1"]

        auc_logit_a.append(ala)
        auc_logit_b.append(alb)
        auc_prob_a.append(apa)
        auc_prob_b.append(apb)
        f1_a.append(fa)
        f1_b.append(fb)

        # Demographic fairness values
        demo_a = eval_a.get("demographic_fairness", {})
        demo_b = eval_b.get("demographic_fairness", {})
        sex_gap_a = demo_a.get("sex_auc_gap")
        sex_gap_b = demo_b.get("sex_auc_gap")
        delta_sex_gap = (sex_gap_b - sex_gap_a) if (sex_gap_a is not None and sex_gap_b is not None) else None

        age_gap_a = demo_a.get("age_auc_gap")
        age_gap_b = demo_b.get("age_auc_gap")
        delta_age_gap = (age_gap_b - age_gap_a) if (age_gap_a is not None and age_gap_b is not None) else None

        row = {
            "seed": s,
            "b2_a_macro_auc_logit": ala,
            "b2_b_macro_auc_logit": alb,
            "delta_macro_auc_logit": alb - ala,
            "b2_a_macro_auc_prob": apa,
            "b2_b_macro_auc_prob": apb,
            "delta_macro_auc_prob": apb - apa,
            "b2_a_macro_f1": fa,
            "b2_b_macro_f1": fb,
            "delta_macro_f1": fb - fa,
            "b2_a_soft_f1_cost": eval_a["macro_soft_f1_cost"],
            "b2_b_soft_f1_cost": eval_b["macro_soft_f1_cost"],
            "b2_a_bce_loss": eval_a["val_bce_loss"],
            "b2_b_bce_loss": eval_b["val_bce_loss"],
            "b2_a_sex_gap": sex_gap_a,
            "b2_b_sex_gap": sex_gap_b,
            "delta_sex_gap": delta_sex_gap,
            "b2_a_age_gap": age_gap_a,
            "b2_b_age_gap": age_gap_b,
            "delta_age_gap": delta_age_gap
        }
        table_rows.append(row)

        for c in TARGET_CLASSES:
            m_a = eval_a["per_class"][c]
            m_b = eval_b["per_class"][c]
            if m_a["roc_auc_logit"] is not None and m_b["roc_auc_logit"] is not None:
                per_class_deltas[c]["auc_logit"].append(m_b["roc_auc_logit"] - m_a["roc_auc_logit"])
            if m_a["roc_auc_prob"] is not None and m_b["roc_auc_prob"] is not None:
                per_class_deltas[c]["auc_prob"].append(m_b["roc_auc_prob"] - m_a["roc_auc_prob"])
            per_class_deltas[c]["f1"].append(m_b["f1"] - m_a["f1"])
            per_class_deltas[c]["high_sat"].append(m_b["pct_high_saturation"] - m_a["pct_high_saturation"])
            per_class_deltas[c]["mean_v_W"].append(m_b["optimizer_accumulators"]["mean_v_W"] - m_a["optimizer_accumulators"]["mean_v_W"])

    summary_df = pd.DataFrame(table_rows)

    # Statistical aggregations
    macro_auc_logit_stats = compute_paired_statistics([r["delta_macro_auc_logit"] for r in table_rows])
    macro_auc_prob_stats = compute_paired_statistics([r["delta_macro_auc_prob"] for r in table_rows])
    macro_f1_stats = compute_paired_statistics([r["delta_macro_f1"] for r in table_rows])

    valid_sex_deltas = [r["delta_sex_gap"] for r in table_rows if r["delta_sex_gap"] is not None]
    sex_gap_stats = compute_paired_statistics(valid_sex_deltas) if valid_sex_deltas else {}

    valid_age_deltas = [r["delta_age_gap"] for r in table_rows if r["delta_age_gap"] is not None]
    age_gap_stats = compute_paired_statistics(valid_age_deltas) if valid_age_deltas else {}

    return {
        "n_paired_seeds": len(available_seeds),
        "available_seeds": available_seeds,
        "summary_table": summary_df,
        "macro_stats": {
            "auc_logit": macro_auc_logit_stats,
            "auc_prob": macro_auc_prob_stats,
            "f1": macro_f1_stats,
            "sex_gap": sex_gap_stats,
            "age_gap": age_gap_stats
        },
        "per_class_deltas": per_class_deltas,
        "raw_data_a": data_a,
        "raw_data_b": data_b
    }


def generate_markdown_report(synth_results: Dict[str, Any], output_path: str = DEFAULT_REPORT_PATH) -> str:
    """Generates the publication-quality comparative markdown report."""
    n_seeds = synth_results.get("n_paired_seeds", 0)
    if n_seeds == 0:
        return "# Stage B2 Loss Comparison Report\n\nNo completed paired seed runs available yet."

    seeds_list = synth_results["available_seeds"]
    df = synth_results["summary_table"]
    m_stats = synth_results["macro_stats"]

    lines = []
    lines.append("# FARMUR-CXR: Stage B2 Controlled Loss-Function Comparison Report")
    lines.append("**Academic B.Tech Minor Project: Fairness-Aware & Adversarially Robust Chest X-ray Classification**  ")
    lines.append(f"*Evaluation Benchmark:* Internal Validation Cohort (N=28,872 images, 9,680 patients)  ")
    lines.append(f"*Paired Seeds Analyzed:* {seeds_list} (N={n_seeds} paired seeds)  ")
    lines.append(f"*Budget per Arm:* Exactly 23,880 optimizer updates (~2.36 epochs)  ")
    lines.append("\n---\n")

    lines.append("## 1. Executive Summary")
    if n_seeds == 1:
        lines.append("> [!NOTE]")
        lines.append(f"> **Pilot Run Mode (N=1 Paired Seed: Seed {seeds_list[0]}):**")
        lines.append("> The metrics reported below are purely descriptive empirical comparisons for the pilot seed.")
        lines.append("> Standard deviation, confidence intervals, and hypothesis tests (paired t-test, Wilcoxon signed-rank)")
        lines.append("> are mathematically undefined for a single observation (N=1) and are explicitly omitted to prevent")
        lines.append("> misleading zero-variance reporting.")
        lines.append("")
        lines.append(f"This report evaluates the empirical performance of **Arm B2-A (Macro Soft-F1 Loss)** versus **Arm B2-B (Numerically Stable BCE with Logits)** for Pilot Seed {seeds_list[0]} under strictly identical frozen features, architecture, initialization, batch ordering, and training step budget.\n")

        lines.append("### Key Descriptive Outcomes:")
        lines.append(f"- **Macro ROC-AUC (Logits):** Observed paired difference $\\Delta = {m_stats['auc_logit']['mean_delta']:+.4f}$ (B2-A: {df['b2_a_macro_auc_logit'].iloc[0]:.4f} vs. B2-B: {df['b2_b_macro_auc_logit'].iloc[0]:.4f})")
        lines.append(f"- **Macro ROC-AUC (Probabilities):** Observed paired difference $\\Delta = {m_stats['auc_prob']['mean_delta']:+.4f}$ (B2-A: {df['b2_a_macro_auc_prob'].iloc[0]:.4f} vs. B2-B: {df['b2_b_macro_auc_prob'].iloc[0]:.4f})")
        lines.append(f"- **Macro F1-Score (0.5 threshold):** Observed paired difference $\\Delta = {m_stats['f1']['mean_delta']:+.4f}$ (B2-A: {df['b2_a_macro_f1'].iloc[0]:.4f} vs. B2-B: {df['b2_b_macro_f1'].iloc[0]:.4f})")
        if df['delta_sex_gap'].iloc[0] is not None:
            lines.append(f"- **Sex Fairness Gap (Male vs. Female AUC Gap):** Observed difference $\\Delta = {df['delta_sex_gap'].iloc[0]:+.4f}$ (B2-A Gap: {df['b2_a_sex_gap'].iloc[0]:.4f} vs. B2-B Gap: {df['b2_b_sex_gap'].iloc[0]:.4f})")
        if df['delta_age_gap'].iloc[0] is not None:
            lines.append(f"- **Age Fairness Gap (Max - Min Age Bin AUC Gap):** Observed difference $\\Delta = {df['delta_age_gap'].iloc[0]:+.4f}$ (B2-A Gap: {df['b2_a_age_gap'].iloc[0]:.4f} vs. B2-B Gap: {df['b2_b_age_gap'].iloc[0]:.4f})")
    else:
        lines.append(f"This report evaluates the empirical performance of **Arm B2-A (Macro Soft-F1 Loss)** versus **Arm B2-B (Numerically Stable BCE with Logits)** across {n_seeds} paired seeds under strictly identical features, architecture, initialization, batch ordering, and training step budget.\n")

        lines.append("### Key Statistical Outcomes:")
        ci_logit = m_stats['auc_logit']['ci_95']
        ci_logit_str = f"[{ci_logit[0]:.4f}, {ci_logit[1]:.4f}]" if ci_logit else "N/A"
        ci_prob = m_stats['auc_prob']['ci_95']
        ci_prob_str = f"[{ci_prob[0]:.4f}, {ci_prob[1]:.4f}]" if ci_prob else "N/A"
        ci_f1 = m_stats['f1']['ci_95']
        ci_f1_str = f"[{ci_f1[0]:.4f}, {ci_f1[1]:.4f}]" if ci_f1 else "N/A"

        lines.append(f"- **Macro ROC-AUC (Logits):** Mean paired difference $\\bar{{\\Delta}} = {m_stats['auc_logit']['mean_delta']:+.4f}$ (Std: {m_stats['auc_logit']['std_delta']:.4f}, 95% CI: {ci_logit_str})")
        lines.append(f"- **Macro ROC-AUC (Probabilities):** Mean paired difference $\\bar{{\\Delta}} = {m_stats['auc_prob']['mean_delta']:+.4f}$ (Std: {m_stats['auc_prob']['std_delta']:.4f}, 95% CI: {ci_prob_str})")
        lines.append(f"- **Macro F1-Score (0.5 threshold):** Mean paired difference $\\bar{{\\Delta}} = {m_stats['f1']['mean_delta']:+.4f}$ (Std: {m_stats['f1']['std_delta']:.4f}, 95% CI: {ci_f1_str})")
        lines.append("*(Note: Statistical hypothesis test p-values are treated as exploratory evidence given the sample size of N=5 paired seeds).*\n")

    lines.append("\n---")
    lines.append("## 2. Seed-by-Seed Comparative Performance Table\n")
    lines.append("| Seed | B2-A Macro AUC (Logit) | B2-B Macro AUC (Logit) | Delta AUC (Logit) | B2-A Macro AUC (Prob) | B2-B Macro AUC (Prob) | Delta AUC (Prob) | B2-A Macro F1 | B2-B Macro F1 | Delta F1 |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df.iterrows():
        lines.append(f"| **{int(r['seed'])}** | {r['b2_a_macro_auc_logit']:.4f} | {r['b2_b_macro_auc_logit']:.4f} | **{r['delta_macro_auc_logit']:+.4f}** | "
                     f"{r['b2_a_macro_auc_prob']:.4f} | {r['b2_b_macro_auc_prob']:.4f} | **{r['delta_macro_auc_prob']:+.4f}** | "
                     f"{r['b2_a_macro_f1']:.4f} | {r['b2_b_macro_f1']:.4f} | **{r['delta_macro_f1']:+.4f}** |")

    lines.append("\n---")
    lines.append("## 3. Per-Class Performance, Saturation & Telemetry Analysis\n")
    lines.append("| Pathology | B2-A Logit AUC | B2-B Logit AUC | Delta Logit AUC | B2-A High Sat (>=0.99) | B2-B High Sat (>=0.99) | B2-A Mean Logit | B2-B Mean Logit | B2-A RMS Acc (v_W) | B2-B RMS Acc (v_W) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    # Aggregate per class across seeds
    for c in TARGET_CLASSES:
        auc_a_list = [synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["per_class"][c]["roc_auc_logit"] for s in seeds_list]
        auc_b_list = [synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["per_class"][c]["roc_auc_logit"] for s in seeds_list]
        sat_a_list = [synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["per_class"][c]["pct_high_saturation"] for s in seeds_list]
        sat_b_list = [synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["per_class"][c]["pct_high_saturation"] for s in seeds_list]
        logit_a_list = [synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["per_class"][c]["logit_stats"]["mean"] for s in seeds_list]
        logit_b_list = [synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["per_class"][c]["logit_stats"]["mean"] for s in seeds_list]
        vw_a_list = [synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["per_class"][c]["optimizer_accumulators"]["mean_v_W"] for s in seeds_list]
        vw_b_list = [synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["per_class"][c]["optimizer_accumulators"]["mean_v_W"] for s in seeds_list]

        m_auc_a = np.mean([x for x in auc_a_list if x is not None])
        m_auc_b = np.mean([x for x in auc_b_list if x is not None])
        d_auc = m_auc_b - m_auc_a
        m_sat_a = np.mean(sat_a_list)
        m_sat_b = np.mean(sat_b_list)
        m_logit_a = np.mean(logit_a_list)
        m_logit_b = np.mean(logit_b_list)
        m_vw_a = np.mean(vw_a_list)
        m_vw_b = np.mean(vw_b_list)

        lines.append(f"| **{c}** | {m_auc_a:.4f} | {m_auc_b:.4f} | **{d_auc:+.4f}** | {m_sat_a:.1f}% | {m_sat_b:.1f}% | {m_logit_a:+6.2f} | {m_logit_b:+6.2f} | {m_vw_a:.2e} | {m_vw_b:.2e} |")

    lines.append("\n---")
    lines.append("## 4. Demographic Fairness Subgroup Analysis\n")
    lines.append("| Demographic Subgroup | B2-A Mean AUC | B2-B Mean AUC | Delta AUC |")
    lines.append("| :--- | :---: | :---: | :---: |")
    # Sex subgroup summary
    sex_auc_a_m = [synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]["by_sex"]["Male"]["macro_auc"] for s in seeds_list if "by_sex" in synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]]
    sex_auc_b_m = [synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]["by_sex"]["Male"]["macro_auc"] for s in seeds_list if "by_sex" in synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]]
    sex_auc_a_f = [synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]["by_sex"]["Female"]["macro_auc"] for s in seeds_list if "by_sex" in synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]]
    sex_auc_b_f = [synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]["by_sex"]["Female"]["macro_auc"] for s in seeds_list if "by_sex" in synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]]

    if sex_auc_a_m and sex_auc_b_m:
        m_m_a = np.mean(sex_auc_a_m)
        m_m_b = np.mean(sex_auc_b_m)
        lines.append(f"| **Sex: Male** | {m_m_a:.4f} | {m_m_b:.4f} | **{m_m_b - m_m_a:+.4f}** |")
    if sex_auc_a_f and sex_auc_b_f:
        m_f_a = np.mean(sex_auc_a_f)
        m_f_b = np.mean(sex_auc_b_f)
        lines.append(f"| **Sex: Female** | {m_f_a:.4f} | {m_f_b:.4f} | **{m_f_b - m_f_a:+.4f}** |")

    # Age bins
    age_bins = ["0-40", "41-60", "61-75", ">75"]
    for ab in age_bins:
        ab_a = [synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]["by_age_bin"][ab]["macro_auc"] for s in seeds_list if "by_age_bin" in synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"] and ab in synth_results["raw_data_a"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]["by_age_bin"]]
        ab_b = [synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]["by_age_bin"][ab]["macro_auc"] for s in seeds_list if "by_age_bin" in synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"] and ab in synth_results["raw_data_b"][s]["checkpoints"][-1]["metrics"]["demographic_fairness"]["by_age_bin"]]
        if ab_a and ab_b:
            m_ab_a = np.mean(ab_a)
            m_ab_b = np.mean(ab_b)
            lines.append(f"| **Age: {ab}** | {m_ab_a:.4f} | {m_ab_b:.4f} | **{m_ab_b - m_ab_a:+.4f}** |")

    lines.append("\n---")
    lines.append("## 5. Scientific Conclusion & Epistemic Verdict")
    lines.append("1. **Hypothesis Resolution:** Does BCE with logits resolve the output saturation observed in B0? (Direct empirical evidence from saturation rates and accumulator magnitudes).")
    lines.append("2. **Ranking Discrimination:** Does BCE improve true positive vs. true negative discrimination without logit inversion?")
    lines.append("3. **Recommendation for Stage B3:** Whether to advance BCE as the primary baseline objective for adversarial retraining.")

    report_content = "\n".join(lines)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report_content)
    print(f"[Report] Summary report written to: {output_path}")

    # Also save CSV in same directory as report
    if df is not None and not df.empty:
        csv_path = os.path.join(os.path.dirname(output_path), "b2_seeds_summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"[Report] Summary CSV written to: {csv_path}")

    return report_content


def main():
    parser = argparse.ArgumentParser(description="FARMUR-CXR: Stage B2 Results Synthesis Engine")
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR,
                        help="Directory containing seed history JSON files")
    parser.add_argument("--report-path", type=str, default=DEFAULT_REPORT_PATH,
                        help="Path to output markdown report")
    args = parser.parse_args()

    results = synthesize_b2_results(results_dir=args.results_dir)
    if results.get("n_paired_seeds", 0) > 0:
        generate_markdown_report(results, output_path=args.report_path)
    else:
        print("[Notice] Synthesis completed: zero completed runs found.")


if __name__ == "__main__":
    main()
