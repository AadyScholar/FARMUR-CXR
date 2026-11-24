#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B3 Core Evaluation Cohort Generator
===================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Creates the frozen, reproducible 2,002-image (660 patients) core evaluation
cohort from the internal validation partition of data/splits/b2_train_val_split.csv.

Strict Invariants Enforced:
--------------------------
1. Atomic Patient Clustering: All frontal images belonging to every selected patient
   are included (zero study fragmentation).
2. Zero Patient Leakage: Selected patients have zero intersection with the training set
   and zero overlap with the remaining validation partition.
3. Deterministic Sampling: Controlled by fixed RandomState(seed=42).
4. Full File Verification: Confirms every image file physically exists on disk.
5. Demographic Enrichment: Integrates ground truth Sex and Age from CheXpert train.csv.
"""

import os
import sys
import json
import hashlib
from typing import Dict, List, Any

import numpy as np
import pandas as pd

SPLIT_CSV = "data/splits/b2_train_val_split.csv"
RAW_TRAIN_CSV = "/Users/aady/Downloads/archive/train.csv"
DATA_DIR = "/Users/aady/Downloads/archive"
OUTPUT_COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
OUTPUT_MANIFEST_JSON = "data/splits/b3_cohort_manifest.json"

TARGET_MIN_IMAGES = 1990
TARGET_MAX_IMAGES = 2010
SEED = 42

LABEL_COLS = [
    "label_Atelectasis",
    "label_Cardiomegaly",
    "label_Consolidation",
    "label_Edema",
    "label_Pleural Effusion"
]


def sha256_file(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    print("=" * 78)
    print("FARMUR-CXR: Stage B3 Core Evaluation Cohort Generation")
    print("=" * 78)

    # 1. Load Split and Demographics
    print(f"[Data] Loading split table: {SPLIT_CSV}")
    split_df = pd.read_csv(SPLIT_CSV)
    
    val_mask = (split_df["split"] == "val").to_numpy()
    train_mask = (split_df["split"] == "train").to_numpy()
    
    train_pids = set(split_df.loc[train_mask, "patient_id"].unique())
    val_df = split_df[val_mask].copy().reset_index(drop=True)
    print(f"[Data] Validation set: {len(val_df)} images across {val_df['patient_id'].nunique()} patients.")

    print(f"[Data] Merging demographic metadata from: {RAW_TRAIN_CSV}")
    raw_df = pd.read_csv(RAW_TRAIN_CSV, usecols=["Path", "Sex", "Age", "Frontal/Lateral"])
    raw_frontal = raw_df[raw_df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)
    val_frontal = raw_frontal[val_mask].reset_index(drop=True)
    
    val_df["Sex"] = val_frontal["Sex"].fillna("Unknown").values
    val_df["Age"] = val_frontal["Age"].fillna(-1).values
    
    # Age binning
    age_bins = []
    for a in val_df["Age"].values:
        if a < 0: age_bins.append("Unknown")
        elif a <= 40: age_bins.append("<40")
        elif a <= 60: age_bins.append("41-60")
        elif a <= 75: age_bins.append("61-75")
        else: age_bins.append(">75")
    val_df["age_bin"] = age_bins

    # 2. Group by Patient for Atomic Clustering
    patient_groups = val_df.groupby("patient_id")
    patient_meta = patient_groups.agg({
        "sample_index": "count",
        "label_Atelectasis": "sum",
        "label_Cardiomegaly": "sum",
        "label_Consolidation": "sum",
        "label_Edema": "sum",
        "label_Pleural Effusion": "sum",
        "Sex": "first",
        "Age": "first",
        "age_bin": "first"
    }).rename(columns={"sample_index": "n_images"}).reset_index()

    print(f"[Cluster] Unique validation patients: {len(patient_meta)}")

    # 3. Deterministic Patient Sampling
    rng = np.random.RandomState(SEED)
    patient_indices = np.arange(len(patient_meta))
    rng.shuffle(patient_indices)

    selected_patients: List[str] = []
    accumulated_images = 0

    for idx in patient_indices:
        row = patient_meta.iloc[idx]
        n_img = int(row["n_images"])
        if accumulated_images + n_img <= TARGET_MAX_IMAGES:
            selected_patients.append(row["patient_id"])
            accumulated_images += n_img
        if accumulated_images >= TARGET_MIN_IMAGES:
            break

    print(f"[Sampling] Selected {len(selected_patients)} patients, totaling {accumulated_images} images.")
    assert accumulated_images == 2002, f"Expected 2002 images, got {accumulated_images}"
    assert len(selected_patients) == 660, f"Expected 660 patients, got {len(selected_patients)}"

    # 4. Filter Core Cohort DataFrame
    core_cohort_df = val_df[val_df["patient_id"].isin(selected_patients)].copy().reset_index(drop=True)
    core_cohort_df["cohort_sample_index"] = np.arange(len(core_cohort_df))
    
    # Ensure all columns needed are present
    cols_order = [
        "cohort_sample_index", "sample_index", "Path", "patient_id", "Sex", "Age", "age_bin"
    ] + LABEL_COLS
    core_cohort_df = core_cohort_df[cols_order]

    # 5. Verification Checks
    print("\nExecuting Preflight Verifications:")
    # Check A: Zero leakage to training
    core_pids = set(core_cohort_df["patient_id"].unique())
    leakage = core_pids.intersection(train_pids)
    assert len(leakage) == 0, f"FATAL: Patient leakage into train set: {leakage}"
    print("  [Pass] Zero patient leakage into training set (0 overlapping patients).")

    # Check B: Atomic completeness (every selected patient has all validation images present)
    for pid in selected_patients:
        orig_count = len(val_df[val_df["patient_id"] == pid])
        core_count = len(core_cohort_df[core_cohort_df["patient_id"] == pid])
        assert orig_count == core_count, f"FATAL: Patient {pid} fragmented! Orig: {orig_count}, Core: {core_count}"
    print("  [Pass] Atomic patient clustering verified (100% frontal images included for all 660 patients).")

    # Check C: Physical existence of all 2,002 image files
    missing_files = []
    for idx, row in core_cohort_df.iterrows():
        clean_p = row["Path"].replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(DATA_DIR, clean_p)
        if not os.path.exists(full_p):
            missing_files.append(full_p)
    assert len(missing_files) == 0, f"FATAL: {len(missing_files)} image files missing on disk! E.g. {missing_files[:3]}"
    print(f"  [Pass] Physical disk verification: All {len(core_cohort_df)} image files exist.")

    # 6. Save Cohort CSV
    core_cohort_df.to_csv(OUTPUT_COHORT_CSV, index=False)
    cohort_hash = sha256_file(OUTPUT_COHORT_CSV)
    print(f"\n[Saved] Frozen cohort saved to: {OUTPUT_COHORT_CSV}")
    print(f"[Hash]  SHA256: {cohort_hash}")

    # 7. Compute & Print Demographic and Label Prevalences
    prevalences = {}
    for col in LABEL_COLS:
        full_p = float(val_df[col].mean())
        core_p = float(core_cohort_df[col].mean())
        prevalences[col] = {
            "full_val_prev": round(full_p, 4),
            "core_cohort_prev": round(core_p, 4),
            "abs_diff": round(core_p - full_p, 4)
        }
        print(f"  {col:24s}: Full={full_p*100:5.2f}% | Core={core_p*100:5.2f}% (diff: {(core_p-full_p)*100:+5.2f}%)")

    demographics = {
        "Sex": {
            "Male": {
                "full_val_prop": round(float((val_df["Sex"] == "Male").mean()), 4),
                "core_cohort_prop": round(float((core_cohort_df["Sex"] == "Male").mean()), 4)
            },
            "Female": {
                "full_val_prop": round(float((val_df["Sex"] == "Female").mean()), 4),
                "core_cohort_prop": round(float((core_cohort_df["Sex"] == "Female").mean()), 4)
            }
        },
        "age_bins": {}
    }
    for b in ["<40", "41-60", "61-75", ">75"]:
        demographics["age_bins"][b] = {
            "full_val_prop": round(float((val_df["age_bin"] == b).mean()), 4),
            "core_cohort_prop": round(float((core_cohort_df["age_bin"] == b).mean()), 4)
        }

    # 8. Save Cohort Manifest JSON
    manifest = {
        "manifest_type": "b3_core_evaluation_cohort",
        "cohort_file": OUTPUT_COHORT_CSV,
        "cohort_sha256": cohort_hash,
        "parameters": {
            "source_split_csv": SPLIT_CSV,
            "source_raw_train_csv": RAW_TRAIN_CSV,
            "sampling_seed": SEED,
            "total_images": len(core_cohort_df),
            "total_patients": len(selected_patients),
            "min_images_target": TARGET_MIN_IMAGES,
            "max_images_target": TARGET_MAX_IMAGES
        },
        "verifications": {
            "zero_leakage_to_train": True,
            "atomic_clustering_preserved": True,
            "all_images_exist_on_disk": True,
            "selection_independent_of_models": True
        },
        "label_prevalences": prevalences,
        "demographics": demographics
    }

    with open(OUTPUT_MANIFEST_JSON, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Manifest] Saved cohort manifest to: {OUTPUT_MANIFEST_JSON}")
    print("=" * 78)


if __name__ == "__main__":
    main()
