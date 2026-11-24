#!/usr/bin/env python3
"""
FARMUR-CXR: Patient-Level Train/Validation Split Generator
=========================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Purpose:
--------
Create a deterministic, patient-level train / internal-validation split
manifest across all 191,027 frontal training images in CheXpert Small.

Methodology & Scientific Guardrails:
------------------------------------
1. Patient-Level Grouping:
   - Patient ID is extracted from image path via regex: r"(patient\d+)".
   - All images from a given patient are assigned strictly to ONE split.
   - Zero patient overlap between train and internal-validation cohorts.
2. Deterministic Reproducibility:
   - Fixed random seed: 42 (np.random.default_rng(seed=42)).
3. Split Proportions:
   - Default: 85% train / 15% internal validation.
   - 85% of unique patients -> Train (~54,853 patients, ~162k images)
   - 15% of unique patients -> Internal Val (~9,681 patients, ~28.6k images)
4. Label Policy:
   - Exact B0 mixed policy for prevalence verification:
     - Atelectasis, Cardiomegaly: 1.0, -1.0 -> 1; 0.0/missing -> 0
     - Consolidation, Edema, Pleural Effusion: 1.0 -> 1; -1.0, 0.0/missing -> 0
5. Outputs:
   - Manifest JSON: data/splits/b2_patient_split_manifest.json
   - Alignment CSV: data/splits/b2_train_val_split.csv
"""

import os
import sys
import re
import json
import argparse
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

DEFAULT_TRAIN_CSV: str = "/Users/aady/Downloads/archive/train.csv"
DEFAULT_OUTPUT_DIR: str = "/Users/aady/Documents/Minor antigrav/data/splits"

TARGET_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
UNCERTAIN_AS_ONE: List[str] = ["Atelectasis", "Cardiomegaly"]


def extract_patient_id(path_str: str) -> str:
    match = re.search(r"(patient\d+)", str(path_str))
    return match.group(1) if match else "unknown"


def generate_patient_split(
    train_csv: str = DEFAULT_TRAIN_CSV,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, Any]:
    print("==================================================================")
    print("   FARMUR-CXR: PATIENT-LEVEL TRAIN/VAL SPLIT GENERATION (B2)     ")
    print("==================================================================")
    print(f"Random Seed:      {seed}")
    print(f"Validation Ratio: {val_ratio * 100:.1f}% patients")
    print(f"Train Ratio:      {(1.0 - val_ratio) * 100:.1f}% patients")
    print(f"Input CSV:        {train_csv}")

    # 1. Load CSV and Filter Frontal Images
    print("\n[1/4] Reading and filtering frontal images from dataset...")
    df = pd.read_csv(train_csv)
    frontal_mask = df["Frontal/Lateral"].astype(str).str.lower() == "frontal"
    df_frontal = df[frontal_mask].copy().reset_index(drop=True)
    n_frontal = len(df_frontal)
    print(f"      Total Frontal Images: {n_frontal:,} (expected 191,027)")
    assert n_frontal == 191027, f"Expected 191,027 frontal images, found {n_frontal}"

    # Extract Patient IDs
    df_frontal["patient_id"] = df_frontal["Path"].apply(extract_patient_id)
    assert not (df_frontal["patient_id"] == "unknown").any(), "Found images with unresolved patient_id!"

    # 2. Extract Unique Patients and Shuffle with Fixed Seed
    print("\n[2/4] Partitioning unique patients deterministically...")
    unique_patients = df_frontal["patient_id"].unique()
    n_unique_patients = len(unique_patients)
    print(f"      Unique Patients: {n_unique_patients:,}")

    rng = np.random.default_rng(seed=seed)
    shuffled_patients = rng.permutation(unique_patients)

    n_val_patients = int(np.round(n_unique_patients * val_ratio))
    n_train_patients = n_unique_patients - n_val_patients

    val_patient_set = set(shuffled_patients[:n_val_patients])
    train_patient_set = set(shuffled_patients[n_val_patients:])

    # Verify Strict Disjointness
    overlap = train_patient_set.intersection(val_patient_set)
    assert len(overlap) == 0, f"Critical error: {len(overlap)} overlapping patients detected!"
    print(f"      Train Patients: {len(train_patient_set):,} ({(len(train_patient_set)/n_unique_patients)*100:.2f}%)")
    print(f"      Val Patients:   {len(val_patient_set):,} ({(len(val_patient_set)/n_unique_patients)*100:.2f}%)")
    print("      Disjointness Check: PASSED (0 overlapping patients)")

    # 3. Map Split to Image Rows & Compute Binary Labels
    print("\n[3/4] Assigning splits and computing binary ground truth labels...")
    df_frontal["split"] = df_frontal["patient_id"].apply(
        lambda pid: "val" if pid in val_patient_set else "train"
    )

    # Apply exact B0 label policy for statistics
    for cls in TARGET_LABELS:
        raw_vals = df_frontal[cls].fillna(0.0).astype(float)
        if cls in UNCERTAIN_AS_ONE:
            binary = raw_vals.apply(lambda x: 1 if (x == 1.0 or x == -1.0) else 0)
        else:
            binary = raw_vals.apply(lambda x: 1 if x == 1.0 else 0)
        df_frontal[f"label_{cls}"] = binary.astype(int)

    train_df = df_frontal[df_frontal["split"] == "train"]
    val_df = df_frontal[df_frontal["split"] == "val"]

    print(f"      Train Images: {len(train_df):,} ({(len(train_df)/n_frontal)*100:.2f}%)")
    print(f"      Val Images:   {len(val_df):,} ({(len(val_df)/n_frontal)*100:.2f}%)")

    # Prevalence Breakdown
    prevalence_stats = {}
    print("\n      Label Prevalence Comparison (Train vs. Internal Val):")
    print("      " + "-" * 62)
    print(f"      {'Pathology':<18} | {'Train Prev':<12} | {'Val Prev':<12} | {'Delta':<8}")
    print("      " + "-" * 62)
    for cls in TARGET_LABELS:
        train_p = float(train_df[f"label_{cls}"].mean())
        val_p = float(val_df[f"label_{cls}"].mean())
        delta = val_p - train_p
        prevalence_stats[cls] = {
            "train_positives": int(train_df[f"label_{cls}"].sum()),
            "train_prevalence": round(train_p, 4),
            "val_positives": int(val_df[f"label_{cls}"].sum()),
            "val_prevalence": round(val_p, 4),
            "prevalence_delta": round(delta, 4)
        }
        print(f"      {cls:<18} | {train_p*100:<11.2f}% | {val_p*100:<11.2f}% | {delta*100:+6.2f}%")
    print("      " + "-" * 62)

    # 4. Save Artifacts
    print("\n[4/4] Writing split manifest and row alignment table...")
    os.makedirs(output_dir, exist_ok=True)

    manifest = {
        "manifest_id": "b2_patient_split_manifest",
        "description": "Deterministic patient-level train/internal-validation split for CheXpert frontal training images",
        "random_seed": seed,
        "split_ratio": {
            "train_patient_ratio": round(1.0 - val_ratio, 4),
            "val_patient_ratio": round(val_ratio, 4)
        },
        "counts": {
            "total_frontal_images": n_frontal,
            "train_images": len(train_df),
            "val_images": len(val_df),
            "total_unique_patients": n_unique_patients,
            "train_patients": len(train_patient_set),
            "val_patients": len(val_patient_set)
        },
        "disjointness_verified": True,
        "overlapping_patients": 0,
        "label_policy": "B0 mixed (Atelectasis/Cardiomegaly uncertain->1; Consolidation/Edema/Effusion uncertain->0)",
        "prevalence_statistics": prevalence_stats
    }

    manifest_path = os.path.join(output_dir, "b2_patient_split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"      Saved manifest to: {manifest_path}")

    # Save alignment table with minimal required columns for feature extraction
    alignment_cols = ["Path", "patient_id", "split"] + [f"label_{cls}" for cls in TARGET_LABELS]
    split_csv_path = os.path.join(output_dir, "b2_train_val_split.csv")
    df_frontal[alignment_cols].to_csv(split_csv_path, index=True, index_label="sample_index")
    print(f"      Saved split assignments to: {split_csv_path}")

    print("\n[Status] Patient-level split successfully generated and verified.\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Patient-level train/val split generator")
    parser.add_argument("--train-csv", type=str, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_patient_split(
        train_csv=args.train_csv,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed
    )
