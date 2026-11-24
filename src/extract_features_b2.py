#!/usr/bin/env python3
"""
FARMUR-CXR: Chunked, Resumable Feature Extraction Engine (Stage B2)
==================================================================
Academic B.Tech Project: Fairness-Aware and Adversarially Robust
Multi-label Classification for Chest X-ray Images.

Purpose:
--------
Pre-computes and caches frozen DenseNet-121 global-average-pooled features
(1024-d, float32) across all 191,027 frontal training images in CheXpert Small.

Key Architecture & Safety Guardrails:
--------------------------------------
1. Strict Safety Gate:
   - Defaults to DRY-RUN mode.
   - Full extraction requires explicit confirmation flag: --execute.
2. Exact Preprocessing (Bit-Identical to B0 / B1-R):
   - RGB (3 channels), 224 x 224 spatial dimensions.
   - Nearest-Neighbor interpolation (Image.Resampling.NEAREST).
   - Rescale: exactly 1 / 255.0.
   - Zero data augmentation.
3. Feature Extractor:
   - Baseline B0 DenseNet-121 backbone ending at global_average_pooling2d.
   - Output shape: (N, 1024), float32.
4. Storage & Chunking:
   - HDF5 container: data/features/b2_densenet121_features.h5
   - Datasets:
     * 'features': float32, (191027, 1024), chunked (1024, 1024)
     * 'labels': int8, (191027, 5), chunked (1024, 5)
     * 'patient_ids': variable-length UTF-8 strings
     * 'image_paths': variable-length UTF-8 strings
     * 'split': variable-length UTF-8 strings ('train' vs 'val')
   - Chunk Size: default 2,500 samples (~77 total chunks).
5. Atomic Manifest Updates:
   - Writes to temporary JSON manifest and executes atomic os.replace.
   - Preserves previous valid manifest if write fails.
6. Strong Read-Back & Resume Validation:
   - Flushes HDF5, reads back slice from disk, and asserts bitwise match.
   - Computes SHA256 of read-back byte buffer per chunk before committing to manifest.
   - On restart, validates every completed chunk (checksums, non-zero L2 norms,
     finite values, label alignment) before resuming. Fails loudly on any mismatch.
7. Reproducibility & Telemetry:
   - Embeds source train.csv SHA256, split CSV SHA256, manifest SHA256, model SHA256,
     all software package versions, and exact preprocessing settings in both the
     manifest and HDF5 root attributes.
8. Resource Monitoring:
   - Periodic RSS monitoring with an advisory warning at 2,048 MB (clarified as a
     software threshold, not a hard OS memory limit).
"""

import os
import sys
import time
import json
import hashlib
import resource
import argparse
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
from PIL import Image
import h5py

import tf_keras as keras
import tensorflow as tf

# ---------------------------------------------------------------------------
# Default Configurations
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH: str = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
EXPECTED_MODEL_SHA256: str = "57be0e1788950e496a24625cdc13982baaf01eb9a86f50821732e75e891eba4b"

DEFAULT_TRAIN_CSV: str = "/Users/aady/Downloads/archive/train.csv"
DEFAULT_SPLIT_CSV: str = "/Users/aady/Documents/Minor antigrav/data/splits/b2_train_val_split.csv"
DEFAULT_SPLIT_MANIFEST: str = "/Users/aady/Documents/Minor antigrav/data/splits/b2_patient_split_manifest.json"
DEFAULT_DATA_DIR: str = "/Users/aady/Downloads/archive"
DEFAULT_FEATURES_DIR: str = "/Users/aady/Documents/Minor antigrav/data/features"
DEFAULT_H5_PATH: str = "/Users/aady/Documents/Minor antigrav/data/features/b2_densenet121_features.h5"
DEFAULT_MANIFEST_PATH: str = "/Users/aady/Documents/Minor antigrav/data/features/b2_feature_cache_manifest.json"

IMG_SIZE: Tuple[int, int] = (224, 224)
BATCH_SIZE: int = 16
CHUNK_SIZE: int = 2500
TOTAL_FRONTAL_IMAGES: int = 191027
FEATURE_DIM: int = 1024
ADVISORY_MEMORY_LIMIT_MB: float = 2048.0

TARGET_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]


# ---------------------------------------------------------------------------
# Preprocessing & Hash Helpers
# ---------------------------------------------------------------------------
def load_image_nearest(image_path: str) -> np.ndarray:
    """Deterministic image preprocessor strictly matching B0/B1-R."""
    with Image.open(image_path) as img:
        img_rgb = img.convert("RGB")
        img_resized = img_rgb.resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
        img_arr = np.asarray(img_resized, dtype=np.float32)
        img_rescaled = img_arr / 255.0
    return img_rescaled


def compute_file_sha256(file_path: str) -> str:
    """Computes SHA256 checksum of a file on disk."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found for hash calculation: {file_path}")
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()


def collect_reproducibility_metadata(
    source_train_csv: str,
    split_csv: str,
    split_manifest_path: str,
    model_path: str
) -> Dict[str, Any]:
    """Collects comprehensive cryptographic, software, and configuration metadata."""
    print("[Metadata] Computing cryptographic checksums for reproducibility...")
    return {
        "source_files_sha256": {
            "source_train_csv": compute_file_sha256(source_train_csv),
            "split_table_csv": compute_file_sha256(split_csv),
            "patient_split_manifest_json": compute_file_sha256(split_manifest_path),
            "b0_model_keras": compute_file_sha256(model_path)
        },
        "software_versions": {
            "python": sys.version.split()[0],
            "tensorflow": tf.__version__,
            "tf_keras": keras.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": Image.__version__,
            "h5py": h5py.__version__
        },
        "preprocessing_specification": {
            "image_size": list(IMG_SIZE),
            "color_mode": "RGB",
            "interpolation": "nearest",
            "rescaling": "1 / 255.0",
            "data_augmentation": False,
            "batch_size": BATCH_SIZE,
            "chunk_size": CHUNK_SIZE
        },
        "dataset_and_split_specification": {
            "target_labels": TARGET_LABELS,
            "label_policy": "B0 mixed (Atelectasis/Cardiomegaly uncertain->1; Consolidation/Edema/Effusion uncertain->0)",
            "patient_split_seed": 42,
            "split_proportions": {"train": 0.85, "val": 0.15},
            "feature_dimension": FEATURE_DIM,
            "total_frontal_images": TOTAL_FRONTAL_IMAGES
        },
        "transactional_disclaimer": (
            "HDF5 is not a transactional (ACID) database. Safe resumption relies on external "
            "atomic manifest updates and bitwise read-back verification of each completed chunk."
        )
    }


# ---------------------------------------------------------------------------
# Feature Extractor Construction
# ---------------------------------------------------------------------------
def build_feature_extractor(model_path: str) -> keras.Model:
    """Loads B0 model, verifies architecture and checksum, returns GAP model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    actual_sha = compute_file_sha256(model_path)
    if actual_sha != EXPECTED_MODEL_SHA256:
        raise ValueError(
            f"Checkpoint SHA256 mismatch!\nExpected: {EXPECTED_MODEL_SHA256}\nActual:   {actual_sha}"
        )
    print(f"[Verification] Checkpoint verified: SHA256 matches expected ({actual_sha[:16]}...)")

    model = keras.models.load_model(model_path, compile=False)
    gap_layer = model.get_layer("global_average_pooling2d")
    feature_model = keras.models.Model(inputs=model.input, outputs=gap_layer.output)

    assert feature_model.output_shape == (None, FEATURE_DIM), (
        f"Output shape mismatch! Expected (None, {FEATURE_DIM}), got {feature_model.output_shape}"
    )
    return feature_model


# ---------------------------------------------------------------------------
# HDF5 Cache Manager with Strong Validation & Atomic Writes
# ---------------------------------------------------------------------------
class FeatureCacheManager:
    """
    Manages chunked HDF5 feature storage, atomic manifest updates,
    read-back verification, and strong resume validation.
    """

    def __init__(
        self,
        h5_path: str,
        manifest_path: str,
        total_samples: int,
        feature_dim: int = FEATURE_DIM,
        chunk_size: int = CHUNK_SIZE,
        reproducibility_meta: Optional[Dict[str, Any]] = None
    ):
        self.h5_path = h5_path
        self.manifest_path = manifest_path
        self.total_samples = total_samples
        self.feature_dim = feature_dim
        self.chunk_size = chunk_size
        self.reproducibility_meta = reproducibility_meta or {}
        self.manifest = self._load_or_create_manifest()

    def _load_or_create_manifest(self) -> Dict[str, Any]:
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            print(f"[Manifest] Loaded existing manifest: {manifest['completed_samples']}/{self.total_samples} samples completed.")
            # Merge updated reproducibility metadata if present
            if self.reproducibility_meta and "reproducibility_metadata" not in manifest:
                manifest["reproducibility_metadata"] = self.reproducibility_meta
                self._save_manifest_atomic(manifest)
            return manifest
        else:
            manifest = {
                "manifest_id": "b2_feature_cache_manifest",
                "h5_path": self.h5_path,
                "total_samples": self.total_samples,
                "feature_dim": self.feature_dim,
                "chunk_size": self.chunk_size,
                "n_chunks_total": int(np.ceil(self.total_samples / self.chunk_size)),
                "completed_chunks": [],
                "completed_samples": 0,
                "last_completed_index": -1,
                "status": "pending",
                "start_time": None,
                "last_update_time": None,
                "reproducibility_metadata": self.reproducibility_meta,
                "chunk_integrity_records": {}
            }
            self._save_manifest_atomic(manifest)
            print(f"[Manifest] Initialized fresh manifest for {self.total_samples:,} samples ({manifest['n_chunks_total']} chunks).")
            return manifest

    def _save_manifest_atomic(self, manifest: Optional[Dict[str, Any]] = None):
        """
        Atomically saves the manifest using a temporary file and os.replace.
        Preserves the previous valid manifest if writing fails.
        """
        if manifest is None:
            manifest = self.manifest
        manifest["last_update_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")

        manifest_dir = os.path.dirname(self.manifest_path)
        os.makedirs(manifest_dir, exist_ok=True)
        tmp_path = self.manifest_path + ".tmp"

        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
            f.flush()
            os.fsync(f.fileno())  # Ensure data is flushed to physical storage

        os.replace(tmp_path, self.manifest_path)

    def initialize_hdf5_storage(self, split_df: pd.DataFrame):
        """Creates or opens the HDF5 file with pre-allocated datasets and root metadata."""
        os.makedirs(os.path.dirname(self.h5_path), exist_ok=True)
        is_new = not os.path.exists(self.h5_path)

        with h5py.File(self.h5_path, "a") as f:
            if is_new:
                print(f"[HDF5] Creating new pre-allocated dataset container: {self.h5_path}")
                f.create_dataset(
                    "features",
                    shape=(self.total_samples, self.feature_dim),
                    dtype="float32",
                    chunks=(min(1024, self.chunk_size), self.feature_dim)
                )
                f.create_dataset(
                    "labels",
                    shape=(self.total_samples, len(TARGET_LABELS)),
                    dtype="int8",
                    chunks=(min(1024, self.chunk_size), len(TARGET_LABELS))
                )

                dt_str = h5py.string_dtype(encoding="utf-8")
                f.create_dataset("patient_ids", data=split_df["patient_id"].to_numpy(), dtype=dt_str)
                f.create_dataset("image_paths", data=split_df["Path"].to_numpy(), dtype=dt_str)
                f.create_dataset("split", data=split_df["split"].to_numpy(), dtype=dt_str)

                # Pre-fill ground truth labels
                label_cols = [f"label_{cls}" for cls in TARGET_LABELS]
                f["labels"][:] = split_df[label_cols].to_numpy(dtype=np.int8)

                # Root attributes for reproducibility
                f.attrs["total_samples"] = self.total_samples
                f.attrs["feature_dim"] = self.feature_dim
                f.attrs["target_labels"] = TARGET_LABELS
                f.attrs["label_policy"] = "mixed (Atelectasis/Cardiomegaly uncertain->1; Others uncertain->0)"
                f.attrs["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                f.attrs["transactional_notice"] = (
                    "HDF5 is non-transactional. Resumption validates chunk integrity hashes against manifest."
                )
                if self.reproducibility_meta:
                    f.attrs["reproducibility_json"] = json.dumps(self.reproducibility_meta)

                f.flush()
                print("[HDF5] Pre-allocated datasets and embedded reproducibility metadata successfully.")
            else:
                print(f"[HDF5] Re-opened existing dataset container: {self.h5_path}")
                assert "features" in f and "labels" in f, "Existing HDF5 missing expected datasets!"

    def validate_and_get_resume_chunk(self, split_df: pd.DataFrame) -> int:
        """
        Strong Resume Validation:
        Does NOT trust completed_chunks blindly. Validates every completed chunk:
        - Checks HDF5 file structural integrity.
        - Verifies non-NaN, non-Inf, and non-zero L2 norms for every vector.
        - Verifies chunk SHA256 checksum against recorded manifest hash.
        - Verifies label alignment against the split CSV.
        If any chunk fails validation, STOPS immediately and reports the exact failure.
        """
        completed = self.manifest.get("completed_chunks", [])
        if not completed:
            return 0

        if not os.path.exists(self.h5_path):
            raise RuntimeError(
                f"Resume validation failed: Manifest records {len(completed)} completed chunks, "
                f"but HDF5 file does not exist at {self.h5_path}!"
            )

        print(f"\n[Resume Validation] Performing cryptographic integrity audit on {len(completed)} completed chunk(s)...")

        try:
            with h5py.File(self.h5_path, "r") as f:
                if "features" not in f or "labels" not in f:
                    raise RuntimeError("HDF5 file is structurally inconsistent: missing 'features' or 'labels' dataset!")

                label_cols = [f"label_{cls}" for cls in TARGET_LABELS]

                for c_idx in sorted(completed):
                    rec_key = str(c_idx)
                    if rec_key not in self.manifest.get("chunk_integrity_records", {}):
                        raise RuntimeError(
                            f"Resume validation FAILED for chunk {c_idx}: Missing integrity record in manifest!"
                        )

                    rec = self.manifest["chunk_integrity_records"][rec_key]
                    start_idx = rec["start_index"]
                    end_idx = rec["end_index"]
                    recorded_sha = rec.get("chunk_sha256")

                    if not recorded_sha:
                        raise RuntimeError(
                            f"Resume validation FAILED for chunk {c_idx}: Missing recorded SHA256 checksum!"
                        )

                    # Read slice from disk
                    feats_slice = f["features"][start_idx:end_idx]
                    labels_slice = f["labels"][start_idx:end_idx]

                    # 1. Finite values check
                    if np.isnan(feats_slice).any():
                        raise RuntimeError(f"Resume validation FAILED for chunk {c_idx}: NaN detected in HDF5 features!")
                    if np.isinf(feats_slice).any():
                        raise RuntimeError(f"Resume validation FAILED for chunk {c_idx}: Inf detected in HDF5 features!")

                    # 2. Non-zero L2 norm check
                    l2_norms = np.linalg.norm(feats_slice, axis=1)
                    if (l2_norms == 0).any():
                        raise RuntimeError(
                            f"Resume validation FAILED for chunk {c_idx}: Zero-norm feature vector detected in HDF5!"
                        )

                    # 3. Checksum verification
                    actual_sha = hashlib.sha256(feats_slice.tobytes()).hexdigest()
                    if actual_sha != recorded_sha:
                        raise RuntimeError(
                            f"Resume validation FAILED for chunk {c_idx}: Checksum mismatch!\n"
                            f"  Expected: {recorded_sha}\n"
                            f"  Actual:   {actual_sha}\n"
                            f"  Slice: [{start_idx}:{end_idx}]"
                        )

                    # 4. Label alignment verification
                    expected_labels = split_df[label_cols].iloc[start_idx:end_idx].to_numpy(dtype=np.int8)
                    if not np.array_equal(labels_slice, expected_labels):
                        raise RuntimeError(
                            f"Resume validation FAILED for chunk {c_idx}: Label alignment mismatch against split CSV!"
                        )

            print(f"[Resume Validation] PASSED: All {len(completed)} completed chunks validated successfully (100% hash and alignment match).")

        except Exception as e:
            print(f"\n[CRITICAL RESUME ERROR] {str(e)}")
            print("Preserving all existing HDF5 and manifest files intact for inspection. Halting execution.")
            raise

        # Check contiguous chunks from 0
        n_chunks = self.manifest["n_chunks_total"]
        completed_set = set(completed)
        for c_idx in range(n_chunks):
            if c_idx not in completed_set:
                return c_idx
        return n_chunks

    def write_chunk(
        self,
        chunk_idx: int,
        start_idx: int,
        end_idx: int,
        features: np.ndarray,
        expected_labels: np.ndarray
    ):
        """
        Writes and validates a chunk of features:
        1. Pre-write numerical integrity verification.
        2. Writes to HDF5 and flushes to disk.
        3. READ-BACK VERIFICATION: re-reads slice from HDF5 to confirm disk write bit-identity.
        4. Computes SHA256 of read-back byte array.
        5. Atomically commits chunk to manifest only AFTER read-back verification succeeds.
        """
        n_chunk_samples = end_idx - start_idx
        assert features.shape == (n_chunk_samples, self.feature_dim), (
            f"Chunk shape error: expected ({n_chunk_samples}, {self.feature_dim}), got {features.shape}"
        )

        # 1. Pre-write checks
        if np.isnan(features).any():
            raise ValueError(f"NaN detected in chunk {chunk_idx} features before write!")
        if np.isinf(features).any():
            raise ValueError(f"Inf detected in chunk {chunk_idx} features before write!")
        l2_norms = np.linalg.norm(features, axis=1)
        if (l2_norms == 0).any():
            raise ValueError(f"Zero-norm feature vector detected in chunk {chunk_idx} before write!")

        # 2. Write to HDF5 and flush
        with h5py.File(self.h5_path, "r+") as f:
            f["features"][start_idx:end_idx] = features
            stored_labels = f["labels"][start_idx:end_idx]
            assert np.array_equal(stored_labels, expected_labels), (
                f"Label alignment mismatch in chunk {chunk_idx}!"
            )
            f.flush()

        # 3. Read-back verification (do not trust memory buffer alone)
        with h5py.File(self.h5_path, "r") as f:
            readback_features = f["features"][start_idx:end_idx]
            if not np.array_equal(readback_features, features):
                raise RuntimeError(
                    f"Read-back data corruption in chunk {chunk_idx}: HDF5 slice does not match memory tensor!"
                )
            if np.isnan(readback_features).any() or np.isinf(readback_features).any():
                raise RuntimeError(
                    f"Read-back data error in chunk {chunk_idx}: NaN/Inf detected in HDF5 on disk!"
                )

        # 4. Compute chunk SHA256 from verified read-back byte buffer
        chunk_sha256 = hashlib.sha256(readback_features.tobytes()).hexdigest()

        # 5. Record chunk integrity record
        chunk_record = {
            "chunk_index": chunk_idx,
            "start_index": start_idx,
            "end_index": end_idx,
            "n_samples": n_chunk_samples,
            "chunk_sha256": chunk_sha256,
            "mean_l2_norm": round(float(np.mean(l2_norms)), 4),
            "min_feature_val": round(float(np.min(features)), 4),
            "max_feature_val": round(float(np.max(features)), 4),
            "committed_at": time.strftime("%Y-%m-%dT%H:%M:%S")
        }

        # 6. Update Manifest atomically only AFTER verification passes
        self.manifest["completed_chunks"].append(chunk_idx)
        self.manifest["completed_samples"] = end_idx
        self.manifest["last_completed_index"] = end_idx - 1
        self.manifest["chunk_integrity_records"][str(chunk_idx)] = chunk_record

        if end_idx >= self.total_samples:
            self.manifest["status"] = "complete"
        else:
            self.manifest["status"] = "in_progress"

        self._save_manifest_atomic()


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_feature_extraction(
    model_path: str = DEFAULT_MODEL_PATH,
    split_csv: str = DEFAULT_SPLIT_CSV,
    split_manifest_path: str = DEFAULT_SPLIT_MANIFEST,
    source_train_csv: str = DEFAULT_TRAIN_CSV,
    data_dir: str = DEFAULT_DATA_DIR,
    output_dir: str = DEFAULT_FEATURES_DIR,
    batch_size: int = BATCH_SIZE,
    chunk_size: int = CHUNK_SIZE,
    max_chunks: Optional[int] = None,
    execute: bool = False
):
    print("==================================================================")
    print("   FARMUR-CXR: CHUNKED FEATURE EXTRACTION PIPELINE (STAGE B2)    ")
    print("==================================================================")
    print(f"Model Checkpoint:  {model_path}")
    print(f"Split Table:       {split_csv}")
    print(f"Batch Size:        {batch_size}")
    print(f"Chunk Size:        {chunk_size}")
    print(f"Execution Mode:    {'LIVE EXECUTION' if execute else 'SAFETY DRY-RUN (Inspection Only)'}")
    print("==================================================================")

    # Safety Gate
    if not execute:
        print("\n[SAFETY NOTICE] Running in DRY-RUN mode.")
        print("  To protect compute resources, the pipeline will inspect all files, verify")
        print("  architecture, check alignment, and display the execution plan without")
        print("  performing full feature extraction.")
        print("  Pass '--execute' only when explicitly approved.\n")

    # 1. Verify Split Manifest and Alignment Table
    if not os.path.exists(split_csv):
        raise FileNotFoundError(
            f"Split table not found at: {split_csv}\n"
            f"Please run 'src/prepare_patient_split.py' first."
        )

    print("\n[1/4] Loading patient split alignment table...")
    split_df = pd.read_csv(split_csv)
    n_samples = len(split_df)
    assert n_samples == TOTAL_FRONTAL_IMAGES, f"Expected {TOTAL_FRONTAL_IMAGES} samples, got {n_samples}"
    print(f"      Verified {n_samples:,} frontal image rows.")
    print(f"      Train: {(split_df['split'] == 'train').sum():,} | Internal Val: {(split_df['split'] == 'val').sum():,}")

    resolved_paths: List[str] = []
    for rel_p in split_df["Path"]:
        clean_p = rel_p.replace("CheXpert-v1.0-small/", "")
        full_p = os.path.join(data_dir, clean_p)
        resolved_paths.append(full_p)
    split_df["full_path"] = resolved_paths

    # 2. Verify Baseline B0 Model
    print("\n[2/4] Verifying B0 model and feature extractor...")
    feature_model = build_feature_extractor(model_path)

    # 3. Collect Reproducibility Telemetry
    reproducibility_meta = collect_reproducibility_metadata(
        source_train_csv=source_train_csv,
        split_csv=split_csv,
        split_manifest_path=split_manifest_path,
        model_path=model_path
    )

    # 4. Initialize HDF5 Storage & Transaction Manifest
    print("\n[3/4] Initializing HDF5 storage manager and verifying resume state...")
    h5_path = os.path.join(output_dir, "b2_densenet121_features.h5")
    manifest_path = os.path.join(output_dir, "b2_feature_cache_manifest.json")

    cache_mgr = FeatureCacheManager(
        h5_path=h5_path,
        manifest_path=manifest_path,
        total_samples=n_samples,
        feature_dim=FEATURE_DIM,
        chunk_size=chunk_size,
        reproducibility_meta=reproducibility_meta
    )

    if execute:
        cache_mgr.initialize_hdf5_storage(split_df)

    resume_chunk = cache_mgr.validate_and_get_resume_chunk(split_df)
    n_chunks_total = cache_mgr.manifest["n_chunks_total"]
    print(f"      Total Chunks: {n_chunks_total} | Resume Chunk: {resume_chunk}")

    if not execute:
        print("\n[DRY-RUN COMPLETE] Pipeline verified successfully.")
        print(f"  - Model integrity: VERIFIED (SHA256 matches)")
        print(f"  - Alignment table: VERIFIED ({n_samples:,} samples)")
        print(f"  - Target HDF5 path: {h5_path}")
        print(f"  - Target manifest path: {manifest_path}")
        print(f"  - Source train.csv SHA256: {reproducibility_meta['source_files_sha256']['source_train_csv'][:16]}...")
        print(f"  - Split CSV SHA256:       {reproducibility_meta['source_files_sha256']['split_table_csv'][:16]}...")
        print("  - To run live extraction: python src/extract_features_b2.py --execute\n")
        return

    # 5. Live Chunked Extraction Loop
    if resume_chunk >= n_chunks_total:
        print("\n[Complete] All chunks have already been extracted and validated!")
        return

    print(f"\n[4/4] Starting chunked extraction from chunk {resume_chunk} of {n_chunks_total}...")
    t_global_start = time.perf_counter()
    chunks_processed_this_run = 0

    label_cols = [f"label_{cls}" for cls in TARGET_LABELS]

    for c_idx in range(resume_chunk, n_chunks_total):
        if max_chunks is not None and chunks_processed_this_run >= max_chunks:
            print(f"[Limit] Reached max_chunks limit ({max_chunks}). Stopping safely.")
            break

        c_start = c_idx * chunk_size
        c_end = min(c_start + chunk_size, n_samples)
        c_samples = c_end - c_start

        print(f"\n--- Chunk {c_idx + 1:2d}/{n_chunks_total} (Samples {c_start:,} to {c_end:,} | N={c_samples}) ---")
        t_chunk_start = time.perf_counter()

        chunk_features_list = []
        chunk_slice_df = split_df.iloc[c_start:c_end]
        expected_labels = chunk_slice_df[label_cols].to_numpy(dtype=np.int8)

        # Batch loop within chunk
        for b_start in range(0, c_samples, batch_size):
            b_end = min(b_start + batch_size, c_samples)
            batch_paths = chunk_slice_df["full_path"].iloc[b_start:b_end]

            # Preprocess
            batch_imgs = np.stack([load_image_nearest(p) for p in batch_paths], axis=0)

            # Forward pass
            batch_feats = feature_model(batch_imgs, training=False).numpy()
            chunk_features_list.append(batch_feats)

        chunk_features = np.concatenate(chunk_features_list, axis=0)
        t_chunk_end = time.perf_counter()
        chunk_elapsed = t_chunk_end - t_chunk_start
        chunk_fps = c_samples / chunk_elapsed

        # Commit chunk with read-back verification and atomic manifest update
        cache_mgr.write_chunk(c_idx, c_start, c_end, chunk_features, expected_labels)

        chunks_processed_this_run += 1
        overall_progress = (c_end / n_samples) * 100.0

        # Memory RSS monitoring
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        if rss_mb > ADVISORY_MEMORY_LIMIT_MB:
            print(
                f"\n[RESOURCE ADVISORY WARNING] Process RSS ({rss_mb:.1f} MB) has exceeded "
                f"{ADVISORY_MEMORY_LIMIT_MB:.0f} MB advisory threshold.\n"
                f"Note: This is an internal software monitoring threshold, not a hard operating-system memory limit.\n"
            )

        # Progress telemetry
        elapsed_total = time.perf_counter() - t_global_start
        rate_samples_per_sec = (c_end - (resume_chunk * chunk_size)) / elapsed_total
        rem_samples = n_samples - c_end
        rem_seconds = rem_samples / rate_samples_per_sec if rate_samples_per_sec > 0 else 0
        rem_hours = rem_seconds / 3600.0

        print(
            f"    Committed Chunk {c_idx + 1} | Time: {chunk_elapsed:.1f}s ({chunk_fps:.1f} img/s) | "
            f"Progress: {overall_progress:.2f}% | RSS: {rss_mb:.1f} MB | ETA: {rem_hours:.2f}h"
        )

    print("\n[Status] Feature extraction run completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage B2 Chunked Feature Extractor")
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--split-csv", type=str, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--split-manifest", type=str, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--source-train-csv", type=str, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--max-chunks", type=int, default=None, help="Optional limit on chunks to process")
    parser.add_argument("--execute", action="store_true", help="Explicit confirmation to execute extraction")
    args = parser.parse_args()

    run_feature_extraction(
        model_path=args.model_path,
        split_csv=args.split_csv,
        split_manifest_path=args.split_manifest,
        source_train_csv=args.source_train_csv,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        max_chunks=args.max_chunks,
        execute=args.execute
    )
