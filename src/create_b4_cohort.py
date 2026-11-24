#!/usr/bin/env python3
"""
FARMUR-CXR: Stage B4 Training Cohort Generator (N = 3,200 Images)
================================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Objective:
----------
Creates the frozen, reproducible 3,200-image training cohort from the
training partition of data/splits/b2_train_val_split.csv.

Strict Invariants Enforced:
--------------------------
1. Atomic Patient Clustering: All frontal images belonging to every selected patient
   are included (zero study fragmentation).
2. Zero Patient Leakage: Selected patients have ZERO intersection with the internal
   validation partition and ZERO overlap with the B3 2,002-image evaluation cohort.
3. Deterministic Sampling: Controlled by fixed RandomState(seed=42).
4. Full File Verification: Confirms every image physically exists on disk.
5. Demographic Enrichment: Integrates ground-truth Sex and Age from CheXpert train.csv.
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
B3_COHORT_CSV = "data/splits/b3_core_cohort_2002.csv"
OUTPUT_COHORT_CSV = "data/splits/b4_train_cohort_3200.csv"
OUTPUT_MANIFEST_JSON = "data/splits/b4_cohort_manifest.json"

TARGET_IMAGES = 3200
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
    print("FARMUR-CXR: Stage B4 Training Cohort Generation (N = 3,200)")
    print("=" * 78)

    # 1. Load Split and Filter Train Partition
    print(f"[Data] Loading split table: {SPLIT_CSV}")
    split_df = pd.read_csv(SPLIT_CSV)
    
    val_mask = (split_df["split"] == "val").to_numpy()
    train_mask = (split_df["split"] == "train").to_numpy()
    
    val_pids = set(split_df.loc[val_mask, "patient_id"].unique())
    train_df = split_df[train_mask].copy().reset_index(drop=True)
    print(f"[Data] Training set: {len(train_df)} images across {train_df['patient_id'].nunique()} patients.")

    # Check B3 Cohort Patients
    b3_df = pd.read_csv(B3_COHORT_CSV)
    b3_pids = set(b3_df["patient_id"].unique())
    print(f"[Data] B3 validation cohort: {len(b3_df)} images across {len(b3_pids)} patients.")

    # 2. Merge Demographic Metadata
    print(f"[Data] Merging demographic metadata from: {RAW_TRAIN_CSV}")
    raw_df = pd.read_csv(RAW_TRAIN_CSV, usecols=["Path", "Sex", "Age", "Frontal/Lateral"])
    raw_frontal = raw_df[raw_df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)
    train_frontal = raw_frontal[train_mask].reset_index(drop=True)
    
    train_df["Sex"] = train_frontal["Sex"].fillna("Unknown").values
    train_df["Age"] = train_frontal["Age"].fillna(-1).values
    
    age_bins = []
    for a in train_df["Age"].values:
        if a < 0: age_bins.append("Unknown")
        elif a <= 40: age_bins.append("<40")
        elif a <= 60: age_bins.append("41-60")
        elif a <= 75: age_bins.append("61-75")
        else: age_bins.append(">75")
    train_df["age_bin"] = age_bins

    # 3. Group by Patient for Atomic Clustering
    patient_groups = train_df.groupby("patient_id")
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

    print(f"[Cluster] Unique training patients: {len(patient_meta)}")

    # 4. Deterministic Patient Sampling
    rng = np.random.RandomState(SEED)
    shuffled_indices = rng.permutation(len(patient_meta))

    selected_patients: List[str] = []
    accumulated_images = 0

    for idx in shuffled_indices:
        row = patient_meta.iloc[idx]
        n_img = int(row["n_images"])
        if accumulated_images + n_img <= TARGET_IMAGES:
            selected_patients.append(row["patient_id"])
            accumulated_images += n_img
        if accumulated_images == TARGET_IMAGES:
            break

    print(f"[Sampling] Selected {len(selected_patients)} patients, totaling {accumulated_images} images.")
    assert accumulated_images == TARGET_IMAGES, f"Expected {TARGET_IMAGES} images, got {accumulated_images}"

    # 5. Filter B4 Training DataFrame
    b4_cohort_df = train_df[train_df["patient_id"].isin(selected_patients)].copy().reset_index(drop=True)
    b4_cohort_df["cohort_sample_index"] = np.arange(len(b4_cohort_df))
    
    cols_order = [
        "cohort_sample_index", "sample_index", "Path", "patient_id", "Sex", "Age", "age_bin"
    ] + LABEL_COLS
    b4_cohort_df = b4_cohort_df[cols_order]

    # 6. Verification Checks
    print("\nExecuting Preflight Verifications:")
    # Check A: Zero leakage to validation partitions
    b4_pids = set(b4_cohort_df["patient_id"].unique())
    leakage_val = b4_pids.intersection(val_pids)
    leakage_b3 = b4_pids.intersection(b3_pids)
    assert len(leakage_val) == 0, f"FATAL: Patient leakage into validation partition: {leakage_val}"
    assert len(leakage_b3) == 0, f"FATAL: Patient leakage into B3 evaluation cohort: {leakage_b3}"
    print("  [Pass] Zero patient leakage into validation partition (0 overlapping patients).")
    print("  [Pass] Zero patient overlap with B3 2,002-image evaluation cohort (0 overlapping patients).")

    # Check B: Atomic completeness (every selected patient has all images included)
    for pid in selected_patients:
        orig_count = len(train_df[train_df["patient_id"] == pid])
        b4_count = len(b4_cohort_df[b4_cohort_df["patient_id"] == pid])
        assert orig_count == b4_count, f"FATAL: Patient {pid} fragmented! Orig: {orig_count}, B4: {b4_count}"
    print(f"  [Pass] Atomic patient clustering verified (100% frontal images included for all {len(selected_patients)} patients).")

    # Check C: Physical existence of all 3,200 image files
    missing_files = []
    for idx, row in b4_cohort_df.iterrows():
        clean_p = row["Path"].replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(DATA_DIR, clean_p)
        if not os.path.exists(full_p):
            missing_files.append(full_p)
    assert len(missing_files) == 0, f"FATAL: {len(missing_files)} image files missing on disk!"
    print(f"  [Pass] Physical disk verification: All {len(b4_cohort_df)} image files physically exist.")

    # 7. Save Cohort CSV
    os.makedirs(os.path.dirname(OUTPUT_COHORT_CSV), exist_ok=True)
    b4_cohort_df.to_csv(OUTPUT_COHORT_CSV, index=False)
    cohort_hash = sha256_file(OUTPUT_COHORT_CSV)
    print(f"\n[Saved] Frozen B4 training cohort saved to: {OUTPUT_COHORT_CSV}")
    print(f"[Hash]  SHA256: {cohort_hash}")

    # 8. Compute Prevalence & Demographics
    prevalences = {}
    for col in LABEL_COLS:
        full_p = float(train_df[col].mean())
        b4_p = float(b4_cohort_df[col].mean())
        prevalences[col] = {
            "full_train_prev": round(full_p, 4),
            "b4_cohort_prev": round(b4_p, 4),
            "abs_diff": round(b4_p - full_p, 4)
        }

    manifest_data = {
        "manifest_type": "b4_train_cohort_3200",
        "cohort_file": OUTPUT_COHORT_CSV,
        "cohort_sha256": cohort_hash,
        "parameters": {
            "source_split_csv": SPLIT_CSV,
            "sampling_seed": SEED,
            "total_images": len(b4_cohort_df),
            "total_patients": int(b4_cohort_df["patient_id"].nunique()),
            "batch_size": 16,
            "total_batches": len(b4_cohort_df) // 16
        },
        "verifications": {
            "zero_leakage_to_val": True,
            "zero_overlap_with_b3_cohort": True,
            "atomic_clustering_preserved": True,
            "all_images_exist_on_disk": True
        },
        "label_prevalences": prevalences,
        "demographics": {
            "Sex": {
                "Male": int((b4_cohort_df["Sex"] == "Male").sum()),
                "Female": int((b4_cohort_df["Sex"] == "Female").sum())
            },
            "age_bins": {
                "<40": int((b4_cohort_df["age_bin"] == "<40").sum()),
                "41-60": int((b4_cohort_df["age_bin"] == "41-60").sum()),
                "61-75": int((b4_cohort_df["age_bin"] == "61-75").sum()),
                ">75": int((b4_cohort_df["age_bin"] == ">75").sum())
            }
        }
    }

    with open(OUTPUT_MANIFEST_JSON, "w") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"[Saved] Manifest written to: {OUTPUT_MANIFEST_JSON}")


if __name__ == "__main__":
    main()
