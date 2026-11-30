#!/usr/bin/env python3
"""
FARMUR-CXR: Shared Architecture, Non-Bypassable Contract Validation & Metrics
=============================================================================
Provides:
- Canonical DenseNet-121 linear-logit builder (`build_corrected_model`)
- Canonical 5-model loader (`load_verified_stage_model`)
- Non-bypassable model/loss/inference contract validator (`validate_model_contract`)
- Validated loss & probability wrappers (`validated_bce_with_logits`, `validated_logits_to_probs`)
- Deterministic image preprocessing & full-precision evaluation metrics
"""

import os
import hashlib
import tempfile
from typing import Dict, List, Optional, Tuple, Any

import h5py
import numpy as np
import pandas as pd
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
CKPT_C = "research_improvements/stage_3a_corrected/checkpoints/model_C_corrected_seed42_final.weights.h5"
CKPT_D = "research_improvements/stage_3a_corrected/checkpoints/model_D_corrected_seed42_final.weights.h5"
CKPT_E = "research_improvements/stage_3b/checkpoints/model_E_seed42_selected.weights.h5"
DATA_DIR = "/Users/aady/Downloads/archive"

TRAIN_COHORT_CSV = "data/splits/b4_train_cohort_3200.csv"
DEV_CALIB_CSV = "data/splits/dev_calibration_1000.csv"
CORE_TEST_CSV = "data/splits/b3_core_cohort_2002.csv"
SUBSET_500_CSV = "data/splits/b3_core_subset_500.csv"
EXPERT_VALID_CSV = "/Users/aady/Downloads/archive/valid.csv"

STAGE_2B_CLEAN_MANIFEST = "research_improvements/stage_2b/manifests/clean_predictions.csv"
STAGE_2E_EXPERT_MANIFEST = "research_improvements/stage_2e/manifests/expert_validation_sample_predictions.csv"
STAGE3B_THRESHOLDS_JSON = "research_improvements/stage_3b/manifests/dev_thresholds_stage3b.json"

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

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "ModelA": {
        "display_name": "Frozen DenseNet-121 + BCE (B2-B Baseline)",
        "unfreeze_backbone": False,
        "init_head_ckpt": CKPT_A,
        "full_weights_ckpt": None,
        "allowed_trainable_names": ["linear_head"],
    },
    "ModelB": {
        "display_name": "Frozen DenseNet-121 + Fast-AT (Stage 2B/2C)",
        "unfreeze_backbone": False,
        "init_head_ckpt": CKPT_B,
        "full_weights_ckpt": None,
        "allowed_trainable_names": ["linear_head"],
    },
    "ModelC": {
        "display_name": "Unfrozen DenseNet-121 + BCE (Stage 3A-P0)",
        "unfreeze_backbone": True,
        "init_head_ckpt": None,
        "full_weights_ckpt": CKPT_C,
        "allowed_trainable_names": list(UNFROZEN_CONV_NAMES) + ["linear_head"],
    },
    "ModelD": {
        "display_name": "Unfrozen DenseNet-121 + Fast-AT (Stage 3A-P0)",
        "unfreeze_backbone": True,
        "init_head_ckpt": None,
        "full_weights_ckpt": CKPT_D,
        "allowed_trainable_names": list(UNFROZEN_CONV_NAMES) + ["linear_head"],
    },
    "ModelE": {
        "display_name": "Unfrozen DenseNet-121 + PGD-5 Mixed BCE (Stage 3B Step 100)",
        "unfreeze_backbone": True,
        "init_head_ckpt": None,
        "full_weights_ckpt": CKPT_E,
        "allowed_trainable_names": list(UNFROZEN_CONV_NAMES) + ["linear_head"],
    },
}

_DEFAULT_PROBE_CACHE: Optional[Tuple[np.ndarray, np.ndarray]] = None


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


def _get_default_probe(n_samples: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Loads and caches a fixed real chest X-ray probe slice for contract validation."""
    global _DEFAULT_PROBE_CACHE
    if _DEFAULT_PROBE_CACHE is not None and len(_DEFAULT_PROBE_CACHE[0]) >= n_samples:
        return _DEFAULT_PROBE_CACHE[0][:n_samples], _DEFAULT_PROBE_CACHE[1][:n_samples]

    df = pd.read_csv(CORE_TEST_CSV).iloc[:n_samples]
    x_probe = load_image_batch(df["Path"].tolist())
    y_probe = df[LABEL_COLS].values.astype(np.float32)
    _DEFAULT_PROBE_CACHE = (x_probe, y_probe)
    return x_probe, y_probe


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
    if not any(t is gap_layer.output for t in inbound_tensors):
        raise ValueError(
            f"Final layer '{last_layer.name}' does not directly consume "
            f"'global_average_pooling2d' output; intermediate layers detected."
        )

    # Verify no layer downstream of GAP has sigmoid or softmax activation
    gap_idx = model.layers.index(gap_layer)
    for lyr in model.layers[gap_idx + 1:]:
        if hasattr(lyr, "activation"):
            la = getattr(lyr, "activation", None)
            if la in (keras.activations.sigmoid, keras.activations.softmax):
                raise ValueError(
                    f"Non-linear probability activation '{getattr(la, '__name__', la)}' "
                    f"detected downstream of GAP in layer '{lyr.name}'."
                )

    # Ensure output tensor reference matches last_layer.output and has shape (None, 5)
    if model.output is not last_layer.output:
        raise ValueError("Model output tensor does not match final linear Dense layer output.")
    if tuple(model.output.shape) != (None, 5):
        raise ValueError(f"Unexpected output shape {model.output.shape}, expected (None, 5).")


def detect_double_sigmoid_probs(
    probs: np.ndarray,
    raw_logits: Optional[np.ndarray] = None
) -> None:
    """
    Guards against double-sigmoid probability compression (e.g. applying sigmoid
    twice puts all predictions into [0.5, 0.731059]). Raises ValueError on violation.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(probs_arr)):
        raise ValueError("Non-finite probability values detected.")
    if float(np.min(probs_arr)) < -1e-7 or float(np.max(probs_arr)) > 1.0 + 1e-7:
        raise ValueError(
            f"Probabilities outside [0, 1]: min={probs_arr.min():.6f}, max={probs_arr.max():.6f}."
        )

    if raw_logits is not None:
        lg64 = np.asarray(raw_logits, dtype=np.float64)
        single_sig = 1.0 / (1.0 + np.exp(-np.clip(lg64, -60.0, 60.0)))
        double_sig = 1.0 / (1.0 + np.exp(-np.clip(single_sig, -60.0, 60.0)))
        diff_single = float(np.max(np.abs(probs_arr - single_sig)))
        diff_double = float(np.max(np.abs(probs_arr - double_sig)))
        if diff_double < 1e-4 and diff_single > 1e-3:
            raise ValueError(
                f"Double-sigmoid compression detected! probs match sigmoid(sigmoid(logits)) "
                f"(diff_double={diff_double:.6e}, diff_single={diff_single:.6e})."
            )
    elif float(np.min(probs_arr)) >= 0.499 and probs_arr.size >= 10:
        raise ValueError(
            f"Suspicious probability floor (min={probs_arr.min():.6f} >= 0.499) consistent with double-sigmoid."
        )


def _check_historical_equivalence(model: keras.Model, reference_model_id: str) -> Tuple[float, float]:
    """
    Verifies exact numerical alignment for ModelA / ModelB against Stage 2B Core Test
    and Stage 2E Expert Validation manifests (first 16 images each).
    """
    if reference_model_id not in ("ModelA", "ModelB"):
        raise ValueError(f"Unsupported reference_model_id '{reference_model_id}'; expected 'ModelA' or 'ModelB'.")

    df_2b = pd.read_csv(STAGE_2B_CLEAN_MANIFEST).iloc[:16]
    x_2b = tf.constant(load_image_batch(df_2b["Path"].tolist()), dtype=tf.float32)
    lg_2b = model(x_2b, training=False).numpy().astype(np.float64)
    pr_2b = 1.0 / (1.0 + np.exp(-np.clip(lg_2b, -60.0, 60.0)))

    prefix_2b = "model_a" if reference_model_id == "ModelA" else "model_b"
    ref_probs_2b = np.column_stack([df_2b[f"{prefix_2b}_{c}_prob"].values for c in CLASSES]).astype(np.float64)
    ref_logits_2b = np.column_stack([df_2b[f"{prefix_2b}_{c}_logit"].values for c in CLASSES]).astype(np.float64)
    max_prob_diff_2b = float(np.max(np.abs(pr_2b - ref_probs_2b)))
    max_logit_diff_2b = float(np.max(np.abs(lg_2b - ref_logits_2b)))

    if max_prob_diff_2b > 1e-5 or max_logit_diff_2b > 1e-4:
        raise ValueError(
            f"Stage 2B equivalence failed for {reference_model_id}: "
            f"max_prob_diff={max_prob_diff_2b:.6e}, max_logit_diff={max_logit_diff_2b:.6e}"
        )

    df_2e = pd.read_csv(STAGE_2E_EXPERT_MANIFEST).iloc[:16]
    x_2e = tf.constant(load_image_batch(df_2e["Path"].tolist()), dtype=tf.float32)
    lg_2e = model(x_2e, training=False).numpy().astype(np.float64)
    pr_2e = 1.0 / (1.0 + np.exp(-np.clip(lg_2e, -60.0, 60.0)))

    prefix_2e = "base_seed42" if reference_model_id == "ModelA" else "fastat_seed42"
    ref_probs_2e = np.column_stack([df_2e[f"{prefix_2e}_prob_{c}"].values for c in CLASSES]).astype(np.float64)
    max_prob_diff_2e = float(np.max(np.abs(pr_2e - ref_probs_2e)))

    if max_prob_diff_2e > 1e-4:
        raise ValueError(
            f"Stage 2E equivalence failed for {reference_model_id}: "
            f"max_prob_diff={max_prob_diff_2e:.6e}"
        )

    return max_prob_diff_2b, max_prob_diff_2e


def validate_model_contract(
    model: keras.Model,
    x_probe: Optional[np.ndarray],
    y_probe: Optional[np.ndarray],
    stage_label: str,
    allowed_trainable_names: List[str],
    reference_model_id: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    verify_save_reload: bool = False,
) -> Dict[str, Any]:
    """
    Non-bypassable validation contract enforced on every built/loaded/trained/evaluated model.

    Verifies:
      A. Structural Head: final Dense(5, activation=None) directly consuming GAP, no hidden sigmoid/softmax.
      B. Loss Contract: TF sigmoid_cross_entropy_with_logits matches softplus(z) - y*z (<= 1e-6) and differs from double-sigmoid BCE.
      C. Logit Range & Inference: unbounded raw logits (min < 0 on CXR probe), single sigmoid in [0, 1], no double-sigmoid.
      D. Freezing & Gradients: exact trainable layer allowlist, all 121 BN layers frozen & zero running-stat delta,
         finite non-zero input and parameter gradients, frozen conv invariance.
      E. Optional checkpoint save/reload identity (<= 1e-6) and Stage 2B/2E manifest equivalence for ModelA/ModelB.
    Marks `model._farmur_contract_validated = True` only after all checks pass.
    """
    model._farmur_contract_validated = False

    if x_probe is None or y_probe is None:
        x_probe, y_probe = _get_default_probe(n_samples=8)

    x_probe_np = np.asarray(x_probe, dtype=np.float32)
    y_probe_np = np.asarray(y_probe, dtype=np.float32)

    # Check A: Structural Head Check
    assert_true_linear_logit_model(model)

    # Snapshot BN running stats & frozen conv kernels before probe forward/grad passes
    bn_layers = [l for l in model.layers if isinstance(l, keras.layers.BatchNormalization)]
    if len(bn_layers) != 121:
        raise ValueError(f"Expected 121 BatchNormalization layers, found {len(bn_layers)}.")
    for bn in bn_layers:
        if bn.trainable:
            raise ValueError(f"BatchNormalization layer '{bn.name}' is trainable; all 121 BN layers must be frozen.")

    actual_trainable_names = {l.name for l in model.layers if l.trainable}
    expected_trainable_names = set(allowed_trainable_names)
    if actual_trainable_names != expected_trainable_names:
        raise ValueError(
            f"Trainable layer mismatch in '{stage_label}': "
            f"expected={sorted(expected_trainable_names)}, actual={sorted(actual_trainable_names)}"
        )

    bn_mean_pre = [bn.moving_mean.numpy().copy() for bn in bn_layers]
    bn_var_pre = [bn.moving_variance.numpy().copy() for bn in bn_layers]

    # Check B & C & D: Forward, Loss, Inference, Input/Weight Gradients
    x_tf = tf.constant(x_probe_np, dtype=tf.float32)
    y_tf = tf.constant(y_probe_np, dtype=tf.float32)

    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x_tf)
        logits_tf = model(x_tf, training=False)
        per_elem_bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_tf, logits=logits_tf)
        loss_tf = tf.reduce_mean(per_elem_bce)

    input_grad = tape.gradient(loss_tf, x_tf)
    weight_grads = tape.gradient(loss_tf, model.trainable_weights) if model.trainable_weights else []
    del tape

    logits_np = logits_tf.numpy().astype(np.float64)
    if not np.all(np.isfinite(logits_np)):
        raise ValueError(f"Non-finite logits produced during contract validation ({stage_label}).")

    # Check B: Exact mathematical BCE-with-logits identity & double-sigmoid mismatch
    manual_bce = tf.reduce_mean(tf.math.softplus(logits_tf) - y_tf * logits_tf).numpy()
    loss_val = float(loss_tf.numpy())
    bce_formula_diff = abs(loss_val - float(manual_bce))
    if not np.isfinite(loss_val) or bce_formula_diff > 1e-6:
        raise ValueError(
            f"Loss formula mismatch ({stage_label}): tf_bce={loss_val:.6f}, manual={manual_bce:.6f}, diff={bce_formula_diff:.6e}"
        )

    prob_as_logit_bce = float(tf.reduce_mean(
        tf.nn.sigmoid_cross_entropy_with_logits(labels=y_tf, logits=tf.nn.sigmoid(logits_tf))
    ).numpy())
    if abs(loss_val - prob_as_logit_bce) < 0.01:
        raise ValueError(
            f"Loss matches passing sigmoid probabilities into logits-loss ({loss_val:.6f} vs {prob_as_logit_bce:.6f}); "
            f"model output does not behave like true linear logits."
        )

    # Check C: Unbounded Logits & Single-Sigmoid Inference
    logit_min = float(np.min(logits_np))
    logit_max = float(np.max(logits_np))
    logit_std = float(np.std(logits_np))
    if logit_min >= 0.0:
        raise ValueError(
            f"Invalid logit lower bound in '{stage_label}': min_logit={logit_min:.6f} >= 0.0 "
            f"(bounded [0, 1] or non-negative activation suspected)."
        )
    if logit_std <= 1e-4:
        raise ValueError(f"Degenerate near-constant logits in '{stage_label}': std={logit_std:.6e}.")

    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -60.0, 60.0)))
    tf_probs_np = tf.nn.sigmoid(logits_tf).numpy().astype(np.float64)
    if float(np.max(np.abs(probs_np - tf_probs_np))) > 1e-6:
        raise ValueError("Mismatch between float64 sigmoid and TensorFlow sigmoid.")
    detect_double_sigmoid_probs(probs_np, raw_logits=logits_np)

    # Check D: BN invariance & Gradient checks
    max_bn_delta = 0.0
    for bn, m0, v0 in zip(bn_layers, bn_mean_pre, bn_var_pre):
        d_m = float(np.max(np.abs(bn.moving_mean.numpy() - m0)))
        d_v = float(np.max(np.abs(bn.moving_variance.numpy() - v0)))
        max_bn_delta = max(max_bn_delta, d_m, d_v)
    if max_bn_delta != 0.0:
        raise ValueError(f"BatchNormalization running statistics mutated during forward pass: delta={max_bn_delta}.")

    if input_grad is None:
        raise ValueError("Input gradient dx is None.")
    input_grad_np = input_grad.numpy()
    if not np.all(np.isfinite(input_grad_np)):
        raise ValueError("Non-finite input gradients detected.")
    input_grad_norm = float(np.linalg.norm(input_grad_np))
    if input_grad_norm <= 0.0:
        raise ValueError("Zero input gradient norm detected; gradient signal blocked.")

    if len(model.trainable_weights) > 0:
        if any(g is None for g in weight_grads):
            missing_w = [w.name for w, g in zip(model.trainable_weights, weight_grads) if g is None]
            raise ValueError(f"None gradients for trainable parameters: {missing_w}")
        weight_grad_norm = float(np.sqrt(sum(float(np.sum(np.square(g.numpy()))) for g in weight_grads)))
        if not np.isfinite(weight_grad_norm) or weight_grad_norm <= 0.0:
            raise ValueError(f"Invalid trainable parameter gradient norm: {weight_grad_norm}")
    else:
        weight_grad_norm = 0.0

    # Check E: Optional save/reload identity & historical manifest equivalence
    reload_max_diff = 0.0
    if verify_save_reload:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_ckpt = os.path.join(tmpdir, "contract_reload.weights.h5")
            model.save_weights(tmp_ckpt)
            reloaded = keras.models.clone_model(model)
            reloaded.set_weights(model.get_weights())
            reloaded.load_weights(tmp_ckpt)
            lg_reload = reloaded(x_tf, training=False).numpy().astype(np.float64)
            reload_max_diff = float(np.max(np.abs(logits_np - lg_reload)))
            if reload_max_diff > 1e-6:
                raise ValueError(f"Checkpoint save/reload logit diff={reload_max_diff:.6e} > 1e-6.")

    max_2b_diff, max_2e_diff = None, None
    if reference_model_id in ("ModelA", "ModelB"):
        max_2b_diff, max_2e_diff = _check_historical_equivalence(model, reference_model_id)

    n_trainable_params = int(sum(int(np.prod(v.shape)) for v in model.trainable_weights))
    n_total_params = int(model.count_params())

    audit = {
        "stage_label": stage_label,
        "model_name": model.name,
        "reference_model_id": reference_model_id,
        "checkpoint_path": checkpoint_path,
        "final_layer_name": model.layers[-1].name,
        "final_layer_activation": "linear",
        "trainable_layers": sorted(actual_trainable_names),
        "n_trainable_params": n_trainable_params,
        "n_total_params": n_total_params,
        "n_frozen_bn_layers": len(bn_layers),
        "max_bn_delta": max_bn_delta,
        "probe_loss": round(loss_val, 8),
        "bce_formula_diff": float(bce_formula_diff),
        "logit_min": round(logit_min, 6),
        "logit_max": round(logit_max, 6),
        "logit_std": round(logit_std, 6),
        "prob_min": round(float(np.min(probs_np)), 6),
        "prob_max": round(float(np.max(probs_np)), 6),
        "input_grad_norm": round(input_grad_norm, 6),
        "weight_grad_norm": round(weight_grad_norm, 6),
        "reload_max_diff": reload_max_diff if verify_save_reload else None,
        "stage2b_max_prob_diff": max_2b_diff,
        "stage2e_max_prob_diff": max_2e_diff,
        "status": "PASS",
    }

    model._farmur_contract_validated = True
    model._farmur_contract_audit = audit
    return audit


def _ensure_contract_validated(model: Optional[keras.Model], caller: str) -> None:
    if model is not None:
        if not getattr(model, "_farmur_contract_validated", False):
            raise ValueError(
                f"{caller} refused unvalidated model '{getattr(model, 'name', model)}'. "
                f"Call validate_model_contract(...) or build_corrected_model(...) first."
            )
        assert_true_linear_logit_model(model)


def validated_bce_with_logits(
    labels: tf.Tensor,
    logits: tf.Tensor,
    model: Optional[keras.Model] = None
) -> tf.Tensor:
    """
    Non-bypassable wrapper over `tf.nn.sigmoid_cross_entropy_with_logits`.
    Requires `model._farmur_contract_validated` and enforces unbounded finite logits.
    Works inside `@tf.function` graphs as well as eager execution.
    """
    _ensure_contract_validated(model, "validated_bce_with_logits")
    tf.debugging.assert_all_finite(logits, message="Non-finite logits passed to validated_bce_with_logits.")
    tf.debugging.assert_less(
        tf.reduce_min(logits),
        tf.constant(0.0, dtype=logits.dtype),
        message="validated_bce_with_logits received non-negative tensor (min_logit >= 0.0); probabilities passed as logits?"
    )
    return tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits)


def validated_logits_to_probs(
    logits: Any,
    model: Optional[keras.Model] = None,
    as_numpy: bool = True
) -> Any:
    """
    Converts validated linear logits to probabilities by applying sigmoid strictly ONCE.
    Uses float64 sigmoid for NumPy arrays and rejects double-sigmoid compression.
    """
    _ensure_contract_validated(model, "validated_logits_to_probs")
    if tf.is_tensor(logits):
        tf.debugging.assert_all_finite(logits, message="Non-finite logits passed to validated_logits_to_probs.")
        tf.debugging.assert_less(
            tf.reduce_min(logits),
            tf.constant(0.0, dtype=logits.dtype),
            message="validated_logits_to_probs received non-negative tensor (min_logit >= 0.0); probabilities passed as logits?"
        )
        probs_tf = tf.nn.sigmoid(logits)
        if not as_numpy:
            return probs_tf
        lg_np = logits.numpy().astype(np.float64)
        probs_np = 1.0 / (1.0 + np.exp(-np.clip(lg_np, -60.0, 60.0)))
        detect_double_sigmoid_probs(probs_np, raw_logits=lg_np)
        return probs_np

    lg_np = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(lg_np)):
        raise ValueError("Non-finite logits passed to validated_logits_to_probs.")
    if lg_np.size > 0 and float(np.min(lg_np)) >= 0.0:
        raise ValueError(
            f"validated_logits_to_probs received non-negative logits (min={np.min(lg_np):.6f}); "
            f"possible probability tensor passed instead of linear logits."
        )
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(lg_np, -60.0, 60.0)))
    detect_double_sigmoid_probs(probs_np, raw_logits=lg_np)
    return probs_np


def build_corrected_model(
    unfreeze_backbone: bool,
    init_head_ckpt: Optional[str] = None,
    full_weights_ckpt: Optional[str] = None,
    model_name: str = "densenet121_linear_head",
    x_probe: Optional[np.ndarray] = None,
    y_probe: Optional[np.ndarray] = None,
    stage_label: Optional[str] = None,
    reference_model_id: Optional[str] = None,
    verify_save_reload: bool = False,
) -> Tuple[keras.Model, List[tf.Variable], List[tf.Variable]]:
    """
    Constructs DenseNet-121 with a linear classification head attached to
    `global_average_pooling2d`, matching Stage 2B's verified architecture,
    and automatically enforces `validate_model_contract` before returning.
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

    # Automatically run non-bypassable contract validation before returning
    ckpt_used = full_weights_ckpt if full_weights_ckpt is not None else init_head_ckpt
    validate_model_contract(
        model=model,
        x_probe=x_probe,
        y_probe=y_probe,
        stage_label=stage_label or f"build_corrected_model:{model_name}",
        allowed_trainable_names=sorted(target_names),
        reference_model_id=reference_model_id,
        checkpoint_path=ckpt_used,
        verify_save_reload=verify_save_reload,
    )

    return model, conv_vars, head_vars


def load_verified_stage_model(
    model_id: str,
    stage_label: str = "stage_3c_loader",
    x_probe: Optional[np.ndarray] = None,
    y_probe: Optional[np.ndarray] = None,
    verify_save_reload: bool = False,
) -> Tuple[keras.Model, List[tf.Variable], List[tf.Variable], Dict[str, Any]]:
    """
    Canonical verified loader for Models A-E. Enforces the full validation contract
    and historical equivalence checks for ModelA and ModelB.
    """
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unknown model_id '{model_id}'. Expected one of {list(MODEL_SPECS.keys())}.")

    spec = MODEL_SPECS[model_id]
    ckpt_path = spec["full_weights_ckpt"] or spec["init_head_ckpt"]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint for {model_id}: {ckpt_path}")

    ref_id = model_id if model_id in ("ModelA", "ModelB") else None
    model, conv_vars, head_vars = build_corrected_model(
        unfreeze_backbone=spec["unfreeze_backbone"],
        init_head_ckpt=spec["init_head_ckpt"],
        full_weights_ckpt=spec["full_weights_ckpt"],
        model_name=f"{model_id}_{stage_label}",
        x_probe=x_probe,
        y_probe=y_probe,
        stage_label=f"{stage_label}:{model_id}",
        reference_model_id=ref_id,
        verify_save_reload=verify_save_reload,
    )
    audit = dict(model._farmur_contract_audit)
    audit["model_id"] = model_id
    audit["checkpoint_sha256"] = compute_sha256(ckpt_path)
    return model, conv_vars, head_vars, audit


def build_gap_and_logit_model(model: keras.Model) -> keras.Model:
    """
    Returns a 2-output diagnostic model [gap_output, logits_output] sharing the
    exact weights of `model` for monitoring GAP feature variance during training.
    """
    _ensure_contract_validated(model, "build_gap_and_logit_model")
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
    thresholds: List[float],
    raw_logits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Computes macro and per-class metrics matching Stage 2B/2C/2E conventions."""
    detect_double_sigmoid_probs(probs, raw_logits=raw_logits)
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
    detect_double_sigmoid_probs(probs)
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
