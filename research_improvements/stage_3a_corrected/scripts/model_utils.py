#!/usr/bin/env python3
"""
FARMUR-CXR: Stage 3A-P0 Shared Architecture, Validation, and Metrics Module
===========================================================================
Provides the verified linear-logit DenseNet-121 builder (matching Stage 2B),
structural assertions preventing double-sigmoid bugs, deterministic image
preprocessing, and evaluation metrics.
"""

import os
import hashlib
from typing import Dict, List, Optional, Tuple, Any

import h5py
import numpy as np
from PIL import Image
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    confusion_matrix,
    brier_score_loss
)

import tensorflow as tf
import tf_keras as keras

# ---------------------------------------------------------------------------
# Authoritative Paths & Constants
# ---------------------------------------------------------------------------
MODEL_B0_PATH = "/Users/aady/Documents/Suvasini Mam Project/Project minor/FARMUR_CXR_B0_Backup/FARMUR_CXR_B0.keras"
CKPT_A = "checkpoints/b2/b2_b_seed42_step23880.weights.h5"
CKPT_B = "checkpoints/b4_corrected/b4_corrected_seed42_final.weights.h5"
DATA_DIR = "/Users/aady/Downloads/archive"

TRAIN_COHORT_CSV = "data/splits/b4_train_cohort_3200.csv"
DEV_CALIB_CSV = "data/splits/dev_calibration_1000.csv"
CORE_TEST_CSV = "data/splits/b3_core_cohort_2002.csv"
SUBSET_500_CSV = "data/splits/b3_core_subset_500.csv"
EXPERT_VALID_CSV = "/Users/aady/Downloads/archive/valid.csv"

CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion"
]
LABEL_COLS = [f"label_{c}" for c in CLASSES]

UNFROZEN_CONV_NAMES = [
    "conv5_block15_1_conv",
    "conv5_block15_2_conv",
    "conv5_block16_1_conv",
    "conv5_block16_2_conv"
]

STAGE2C_THRESHOLDS = {
    "ModelA": [0.24, 0.12, 0.075, 0.21, 0.345],
    "ModelB": [0.23, 0.22, 0.09, 0.295, 0.27]
}
UNIV_05_THRESHOLDS = [0.50, 0.50, 0.50, 0.50, 0.50]

EPS_VAL = 4.0 / 255.0
FASTAT_ALPHA = 5.0 / 255.0
PGD_ALPHA = 1.0 / 255.0
IMG_SIZE = (224, 224)


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def load_image(path: str, data_dir: str = DATA_DIR) -> np.ndarray:
    clean_p = path.replace("CheXpert-v1.0-small/", "")
    full_p = os.path.join(data_dir, clean_p)
    with Image.open(full_p) as img:
        img_rgb = img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.NEAREST)
        arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    return arr


def load_image_batch(paths: List[str], data_dir: str = DATA_DIR) -> np.ndarray:
    return np.stack([load_image(p, data_dir=data_dir) for p in paths], axis=0)


def assert_true_linear_logit_model(model: keras.Model) -> None:
    """
    Structurally validates that `model` outputs unbounded linear logits directly
    from `global_average_pooling2d` with NO sigmoid or non-linear activation.
    Raises ValueError if violated.
    """
    if not model.layers:
        raise ValueError("Model has no layers.")

    last_layer = model.layers[-1]
    if not isinstance(last_layer, keras.layers.Dense):
        raise ValueError(
            f"Final layer '{last_layer.name}' is {type(last_layer).__name__}, expected keras.layers.Dense."
        )

    act_fn = getattr(last_layer, "activation", None)
    cfg_act = last_layer.get_config().get("activation", None)
    if act_fn is not keras.activations.linear or cfg_act != "linear":
        act_name = getattr(act_fn, "__name__", str(act_fn))
        raise ValueError(
            f"Final layer '{last_layer.name}' has non-linear activation '{act_name}' "
            f"(config='{cfg_act}'); expected linear logits (activation=None / 'linear')."
        )

    # Trace inbound layer path from global_average_pooling2d to model.output
    try:
        gap_layer = model.get_layer("global_average_pooling2d")
    except ValueError as exc:
        raise ValueError("Model missing 'global_average_pooling2d' layer.") from exc

    # Verify last_layer directly consumes gap_layer output
    inbound_nodes = getattr(last_layer, "_inbound_nodes", [])
    if not inbound_nodes:
        raise ValueError(f"Final layer '{last_layer.name}' has no inbound nodes.")
    inbound_tensors = inbound_nodes[0].input_tensors
    if not isinstance(inbound_tensors, (list, tuple)):
        inbound_tensors = [inbound_tensors]
    if gap_layer.output not in inbound_tensors:
        raise ValueError(
            f"Final layer '{last_layer.name}' does not directly consume "
            f"'global_average_pooling2d' output; intermediate layers detected."
        )

    # Ensure output tensor reference matches last_layer.output and has shape (None, 5)
    if model.output is not last_layer.output:
        raise ValueError("Model output tensor does not match final linear Dense layer output.")
    if tuple(model.output.shape) != (None, 5):
        raise ValueError(f"Unexpected output shape {model.output.shape}, expected (None, 5).")


def build_corrected_model(
    unfreeze_backbone: bool,
    init_head_ckpt: Optional[str] = None,
    full_weights_ckpt: Optional[str] = None,
    model_name: str = "densenet121_linear_head"
) -> Tuple[keras.Model, List[tf.Variable], List[tf.Variable]]:
    """
    Constructs DenseNet-121 with a linear classification head attached to
    `global_average_pooling2d`, matching Stage 2B's verified architecture.
    """
    base_model = keras.models.load_model(MODEL_B0_PATH, compile=False)
    for layer in base_model.layers:
        layer.trainable = False

    gap_output = base_model.get_layer("global_average_pooling2d").output
    linear_head = keras.layers.Dense(5, activation=None, name="linear_head")
    logits_output = linear_head(gap_output)
    model = keras.models.Model(inputs=base_model.input, outputs=logits_output, name=model_name)

    if init_head_ckpt is not None and full_weights_ckpt is not None:
        raise ValueError("Specify at most one of init_head_ckpt or full_weights_ckpt.")

    if init_head_ckpt is not None:
        with h5py.File(init_head_ckpt, "r") as f:
            W_init = f["layers/dense/vars/0"][:]
            b_init = f["layers/dense/vars/1"][:]
        linear_head.set_weights([W_init, b_init])

    if full_weights_ckpt is not None:
        model.load_weights(full_weights_ckpt)

    # Set trainability policy
    for layer in model.layers:
        layer.trainable = False

    if unfreeze_backbone:
        target_names = set(UNFROZEN_CONV_NAMES + ["linear_head"])
    else:
        target_names = {"linear_head"}

    found_names = set()
    for layer in model.layers:
        if layer.name in target_names:
            layer.trainable = True
            found_names.add(layer.name)

    missing = target_names - found_names
    if missing:
        raise ValueError(f"Expected trainable layers not found in model: {sorted(missing)}")

    # Verify all BatchNormalization layers remain strictly frozen
    bn_layers = [l for l in model.layers if isinstance(l, keras.layers.BatchNormalization)]
    assert len(bn_layers) == 121, f"Expected 121 BatchNorm layers, found {len(bn_layers)}"
    for bn in bn_layers:
        assert bn.trainable is False, f"BatchNorm layer {bn.name} is trainable!"

    assert_true_linear_logit_model(model)

    conv_vars = [w for w in model.trainable_weights if "linear_head" not in w.name]
    head_vars = [w for w in model.trainable_weights if "linear_head" in w.name]

    n_trainable_params = sum(int(np.prod(v.shape)) for v in model.trainable_weights)
    expected_params = 328709 if unfreeze_backbone else 5125
    assert n_trainable_params == expected_params, (
        f"Expected {expected_params} trainable params, got {n_trainable_params}"
    )
    assert len(head_vars) == 2, f"Expected 2 head variables, got {len(head_vars)}"
    if unfreeze_backbone:
        assert len(conv_vars) == 4, f"Expected 4 conv kernel variables, got {len(conv_vars)}"
    else:
        assert len(conv_vars) == 0, f"Expected 0 conv variables when frozen, got {len(conv_vars)}"

    return model, conv_vars, head_vars


def build_gap_and_logit_model(model: keras.Model) -> keras.Model:
    """
    Returns a 2-output diagnostic model [gap_output, logits_output] sharing the
    exact weights of `model` for monitoring GAP feature variance during training.
    """
    gap_tensor = model.get_layer("global_average_pooling2d").output
    return keras.models.Model(
        inputs=model.input,
        outputs=[gap_tensor, model.output],
        name=f"{model.name}_diag"
    )


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Computes Macro Expected Calibration Error across all classes (Stage 2B/2E exact)."""
    ece_per_class = []
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    for c in range(targets.shape[1]):
        p_c = probs[:, c]
        y_c = targets[:, c]
        ece_c = 0.0
        for b in range(n_bins):
            bin_lower = bin_boundaries[b]
            bin_upper = bin_boundaries[b + 1]
            if b == n_bins - 1:
                in_bin = (p_c >= bin_lower) & (p_c <= bin_upper)
            else:
                in_bin = (p_c >= bin_lower) & (p_c < bin_upper)
            prop_in_bin = float(np.mean(in_bin))
            if prop_in_bin > 0.0:
                acc_in_bin = float(np.mean(y_c[in_bin]))
                conf_in_bin = float(np.mean(p_c[in_bin]))
                ece_c += abs(acc_in_bin - conf_in_bin) * prop_in_bin
        ece_per_class.append(ece_c)
    return float(np.mean(ece_per_class))


def evaluate_predictions(
    probs: np.ndarray,
    targets: np.ndarray,
    thresholds: List[float]
) -> Dict[str, Any]:
    """Computes macro and per-class metrics matching Stage 2B/2C/2E conventions."""
    n_classes = targets.shape[1]
    per_auc, per_ap, per_f1, per_sens, per_spec, per_pos_rate, per_brier = [], [], [], [], [], [], []
    per_class = {}

    for c in range(n_classes):
        yc = targets[:, c]
        pc = probs[:, c]
        th = thresholds[c]
        pred_bin = (pc >= th).astype(int)

        if len(np.unique(yc)) > 1:
            auc = float(roc_auc_score(yc, pc))
            ap = float(average_precision_score(yc, pc))
        else:
            auc = 0.5
            ap = 0.0

        f1 = float(f1_score(yc, pred_bin, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(yc, pred_bin, labels=[0, 1]).ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        pos_rate = float(np.mean(pred_bin))
        brier = float(brier_score_loss(yc, pc))

        per_auc.append(auc)
        per_ap.append(ap)
        per_f1.append(f1)
        per_sens.append(sens)
        per_spec.append(spec)
        per_pos_rate.append(pos_rate)
        per_brier.append(brier)

        per_class[CLASSES[c]] = {
            "roc_auc": auc,
            "pr_auc": ap,
            "f1": f1,
            "sensitivity": sens,
            "specificity": spec,
            "pos_rate": pos_rate,
            "brier": brier,
            "threshold": float(th)
        }

    ece = compute_ece(probs, targets, n_bins=10)
    return {
        "macro_roc_auc": float(np.mean(per_auc)),
        "macro_pr_auc": float(np.mean(per_ap)),
        "macro_f1": float(np.mean(per_f1)),
        "macro_sensitivity": float(np.mean(per_sens)),
        "macro_specificity": float(np.mean(per_spec)),
        "macro_pos_rate": float(np.mean(per_pos_rate)),
        "macro_brier": float(np.mean(per_brier)),
        "macro_ece": float(ece),
        "per_class": per_class
    }


def find_f1_thresholds(y_true: np.ndarray, probs: np.ndarray) -> List[float]:
    """Selects per-class F1-optimal thresholds on grid [0.01, 0.99] (197 steps, Stage 2C)."""
    grid = np.linspace(0.01, 0.99, 197)
    best_thresholds = []
    for c in range(y_true.shape[1]):
        yc = y_true[:, c]
        pc = probs[:, c]
        best_f1 = -1.0
        best_t = 0.50
        for t in grid:
            pred = (pc >= t).astype(int)
            f1 = f1_score(yc, pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        best_thresholds.append(round(best_t, 4))
    return best_thresholds
