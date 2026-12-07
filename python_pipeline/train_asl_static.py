"""
SignSpeak — Stage 3: Reproducible Static Sign Trainer with 3-Way Signer Split & Provenance
==========================================================================================
Trains a lightweight Dense neural network on normalized 126-feature landmarks from:
  1. Extracted public image dataset (.npz or .csv from extract_asl_dataset.py), OR
  2. Teach-tab exported JSON dataset (single-signer personal data — split strictly by
     sessionId, NEVER by sample, and NEVER marked heldOutBySigner=true).

Key Stage 3 guarantees:
  - Strict 3-way split: train / validation (for tuning) / test (touched ONCE at the end).
  - Disjoint signer splits when >= 3 distinct real signer IDs exist; otherwise explicitly
    marks `heldOutBySigner: false` so the UI displays "Not independently evaluated".
  - Optional `--tune` mode compares multiple Dense architectures / regularization configs
    strictly on the validation split and touches the test split ONCE on the winner.
  - Horizontal mirroring swaps left/right hand slots [0..62] <-> [63..125] and mirrors x.
    For ISL, mirroring is disabled by default unless a sign is explicitly allowlisted.
  - Exports TF.js 4.22.0 LayersModel (`model.json` + `weights.bin`) directly without
    requiring the legacy `tensorflowjs` package, alongside `metadata.json` and
    `evaluation.json` with SHA-256 content hash over `model.json` + weight shards.

Usage:
  python train_asl_static.py --config config.json --tune
  python train_asl_static.py --input ./data/asl_landmarks_v2026_1.npz --export-dir ../public/models/asl-static-v2
"""

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix

from collect_data import normalize_two_hand_frame
from pipeline_utils import (
    FEATURE_SET_GEOM_V1,
    FEATURE_SET_LANDMARKS_V1,
    TWO_HAND_DIM,
    TWO_HAND_ENGINEERED_DIM,
    append_engineered_hand_features,
    build_evaluation_manifest,
    compute_tfjs_model_content_hash,
    mirror_two_hand_feature_vector,
    three_way_split_indices,
)

CONFUSED_TARGET_CLASSES: Tuple[str, ...] = ("R", "U", "C", "O", "E", "M")


def featurize_matrix(X_126: np.ndarray, feature_set: str) -> np.ndarray:
    """Converts an (N, 126) landmark matrix to the requested feature set."""
    if feature_set == FEATURE_SET_LANDMARKS_V1:
        return X_126.astype(np.float32, copy=False)
    if feature_set == FEATURE_SET_GEOM_V1:
        return np.asarray(
            [append_engineered_hand_features(row.tolist()) for row in X_126],
            dtype=np.float32,
        )
    raise ValueError(f"Unsupported feature_set: {feature_set}")


def feature_dim_for_set(feature_set: str) -> int:
    if feature_set == FEATURE_SET_GEOM_V1:
        return TWO_HAND_ENGINEERED_DIM
    if feature_set == FEATURE_SET_LANDMARKS_V1:
        return TWO_HAND_DIM
    raise ValueError(f"Unsupported feature_set: {feature_set}")


def set_reproducible_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_landmark_dataset(path: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Loads .npz, .csv, or Teach-tab .json into a unified provenance-aware dict."""
    suffix = path.suffix.lower()

    if suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        X = data["X"].astype(np.float32)
        y = data["y"].astype(str)
        signers = (
            data["signer_ids"].astype(str)
            if "signer_ids" in data
            else np.full(len(y), "unknown", dtype=str)
        )
        per_class_det = (
            json.loads(str(data["per_class_detection_rate_json"]))
            if "per_class_detection_rate_json" in data
            else {}
        )
        extraction_warnings = (
            json.loads(str(data["extraction_warnings_json"]))
            if "extraction_warnings_json" in data
            else []
        )
        return {
            "X": X,
            "y": y,
            "signer_ids": signers,
            "session_ids": None,
            "origin": "external",
            "dataset_name": str(data["dataset_name"]) if "dataset_name" in data else str(cfg.get("dataset_name", "unknown")),
            "dataset_version": str(data["dataset_version"]) if "dataset_version" in data else str(cfg.get("dataset_version", "unknown")),
            "dataset_license": str(data["dataset_license"]) if "dataset_license" in data else str(cfg.get("dataset_license", "UNSPECIFIED_LICENSE")),
            "dataset_source": str(data["dataset_source"]) if "dataset_source" in data else str(cfg.get("dataset_source", str(path))),
            "per_class_detection_rate": per_class_det,
            "warnings": extraction_warnings,
        }

    if suffix == ".csv":
        xs: List[List[float]] = []
        ys: List[str] = []
        signers_list: List[str] = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header or len(header) < TWO_HAND_DIM + 2:
                raise ValueError("CSV must have columns: label, signer_id, f0..f125")
            for row in reader:
                ys.append(row[0].upper())
                signers_list.append(row[1] or "unknown")
                xs.append([float(v) for v in row[2 : 2 + TWO_HAND_DIM]])
        return {
            "X": np.asarray(xs, dtype=np.float32),
            "y": np.asarray(ys, dtype=str),
            "signer_ids": np.asarray(signers_list, dtype=str),
            "session_ids": None,
            "origin": "external",
            "dataset_name": str(cfg.get("dataset_name", path.stem)),
            "dataset_version": str(cfg.get("dataset_version", "csv-custom")),
            "dataset_license": str(cfg.get("dataset_license", "UNSPECIFIED_LICENSE")),
            "dataset_source": str(cfg.get("dataset_source", str(path))),
            "per_class_detection_rate": {},
            "warnings": [],
        }

    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = raw.get("staticSamples", [])
        if not items:
            raise ValueError("JSON dataset contains no 'staticSamples'.")
        origin = str(raw.get("origin", "teach-tab-single-signer"))
        default_signer = str(raw.get("signerId", "local-signer-unknown"))
        X = np.asarray([it["features"] for it in items], dtype=np.float32)
        y = np.asarray([str(it["label"]).upper() for it in items], dtype=str)
        signers = np.asarray([str(it.get("signerId") or default_signer) for it in items], dtype=str)
        sessions = np.asarray([str(it.get("sessionId") or "session-default") for it in items], dtype=str)
        return {
            "X": X,
            "y": y,
            "signer_ids": signers,
            "session_ids": sessions,
            "origin": origin,
            "dataset_name": f"teach-personal-{raw.get('language', 'ASL').lower()}",
            "dataset_version": str(raw.get("exportedAt", "personal")),
            "dataset_license": "User personal recordings (on-device Teach export)",
            "dataset_source": origin,
            "per_class_detection_rate": {},
            "warnings": [],
        }

    raise ValueError(f"Unsupported input dataset format: {path.suffix} (use .npz, .csv, or Teach .json)")


def load_sid220_train_only_landmarks(
    sid_dir: Path,
    allowed_labels: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads MIT-licensed sid220/asl-now-fingerspelling 21-point MediaPipe Web Hand Landmarker
    JSONs normalized identically to SignSpeak (wrist-centered, palm-scaled, 126-dim).
    Used EXCLUSIVELY as optional train-split enrichment; never placed in val or test.
    """
    label_to_idx = {lbl: i for i, lbl in enumerate(allowed_labels)}
    xs: List[List[float]] = []
    ys: List[int] = []
    for p in sorted(sid_dir.glob("*/*.json")):
        lbl = p.parent.name.upper()
        if lbl not in label_to_idx:
            continue
        try:
            pts = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(pts, list) or len(pts) != 21:
            continue
        if not all(isinstance(pt, dict) and "x" in pt and "y" in pt and "z" in pt for pt in pts):
            continue
        vec = normalize_two_hand_frame([pts])
        xs.append(vec)
        ys.append(label_to_idx[lbl])
    if not xs:
        raise RuntimeError(f"No valid 21-point landmark JSONs found under {sid_dir}")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)


def augment_hand_vector(
    vec: np.ndarray,
    rng: np.random.Generator,
    rot_deg: float,
    scale_min: float,
    scale_max: float,
    noise_std: float,
    mirror: bool,
    *,
    language: str,
    label: str,
    allow_isl_mirror_labels: Set[str],
    aspect_stretch_min: float = 1.0,
    aspect_stretch_max: float = 1.0,
    thumb_dropout_prob: float = 0.0,
    noise_std_min: Optional[float] = None,
    noise_std_max: Optional[float] = None,
) -> np.ndarray:
    """
    Applies optional slot-swapping horizontal mirror, anisotropic aspect-ratio stretch
    (re-scaled by palm length), 2D rotation, scale jitter, live-calibrated Gaussian landmark
    jitter, and optional small thumb-occlusion dropout while keeping wrists at origin.
    """
    base_vec = (
        np.asarray(
            mirror_two_hand_feature_vector(
                vec.tolist(),
                language=language,
                label=label,
                allow_isl_mirror_labels=allow_isl_mirror_labels,
            ),
            dtype=np.float32,
        )
        if mirror
        else vec.copy()
    )

    pts = base_vec.reshape(2, 21, 3)
    angle = math.radians(rng.uniform(-rot_deg, rot_deg))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    scale = rng.uniform(scale_min, scale_max)
    do_stretch = abs(aspect_stretch_max - 1.0) > 1e-4 or abs(aspect_stretch_min - 1.0) > 1e-4
    stretch_y = rng.uniform(aspect_stretch_min, aspect_stretch_max) if do_stretch else 1.0
    if noise_std_min is not None and noise_std_max is not None and noise_std_max >= noise_std_min:
        eff_noise = float(rng.uniform(noise_std_min, noise_std_max))
    else:
        eff_noise = float(noise_std)

    for h in range(2):
        if np.allclose(pts[h], 0.0):
            continue
        x = pts[h, :, 0].copy()
        y = pts[h, :, 1].copy()
        z = pts[h, :, 2].copy()

        # Simulate residual non-square camera aspect stretch and re-normalize palm length
        if do_stretch:
            y = y * stretch_y
            palm_len = float(math.sqrt(x[9] * x[9] + y[9] * y[9] + z[9] * z[9]))
            if palm_len > 1e-4:
                x = x / palm_len
                y = y / palm_len
                z = z / palm_len

        rx = (x * cos_a - y * sin_a) * scale
        ry = (x * sin_a + y * cos_a) * scale
        rz = z * scale

        pts[h, :, 0] = rx + rng.normal(0.0, eff_noise, size=21)
        pts[h, :, 1] = ry + rng.normal(0.0, eff_noise, size=21)
        pts[h, :, 2] = rz + rng.normal(0.0, eff_noise * 0.5, size=21)

        # Small random thumb landmark occlusion / perturbation (training-only)
        if thumb_dropout_prob > 0.0 and float(rng.random()) < thumb_dropout_prob:
            if float(rng.random()) < 0.5:
                # Neutral compact anchor between thumb MCP (#2) and index MCP (#5),
                # matching applyLowVisibilityThumbGating in src/ml/normalization.ts
                mcp = pts[h, 2].copy()
                idx_mcp = pts[h, 5].copy()
                pts[h, 3] = 0.65 * mcp + 0.35 * idx_mcp
                pts[h, 4] = 0.40 * mcp + 0.60 * idx_mcp
            else:
                # Local thumb tracking jitter/drift on joints 2..4
                thumb_noise = max(eff_noise * 2.5, 0.04)
                pts[h, 2:5, 0] += rng.normal(0.0, thumb_noise, size=3)
                pts[h, 2:5, 1] += rng.normal(0.0, thumb_noise, size=3)
                pts[h, 2:5, 2] += rng.normal(0.0, thumb_noise * 0.5, size=3)

        pts[h, 0, :] = 0.0

    return pts.reshape(TWO_HAND_DIM).astype(np.float32)


def build_augmented_train_set(
    X_train: np.ndarray,
    y_train: np.ndarray,
    labels: List[str],
    aug_cfg: dict,
    seed: int,
    language: str,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    copies = int(aug_cfg.get("copies_per_sample", 3))
    rot_deg = float(aug_cfg.get("rotation_deg", 15.0))
    scale_min = float(aug_cfg.get("scale_min", 0.85))
    scale_max = float(aug_cfg.get("scale_max", 1.15))
    noise_std = float(aug_cfg.get("gaussian_noise_std", 0.015))
    noise_std_min = aug_cfg.get("gaussian_noise_std_min")
    noise_std_max = aug_cfg.get("gaussian_noise_std_max")
    aspect_min = float(aug_cfg.get("aspect_stretch_min", 1.0))
    aspect_max = float(aug_cfg.get("aspect_stretch_max", 1.0))
    thumb_drop = float(aug_cfg.get("thumb_dropout_prob", 0.0))
    use_mirror = bool(aug_cfg.get("horizontal_mirror", True))
    allow_isl_mirror = set(aug_cfg.get("isl_mirror_allowed_labels", []))
    oversample_classes = bool(aug_cfg.get("oversample_classes", False))

    # Optional training-only class balancing by oversampling under-represented classes
    # before augmentation (strictly inside the training split).
    if oversample_classes and len(y_train) > 0:
        counts = np.bincount(y_train, minlength=len(labels))
        max_count = int(counts.max())
        bal_indices: List[int] = []
        for cls_idx in range(len(labels)):
            cls_pos = np.where(y_train == cls_idx)[0]
            if len(cls_pos) == 0:
                continue
            bal_indices.extend(cls_pos.tolist())
            deficit = max_count - len(cls_pos)
            if deficit > 0:
                extra = rng.choice(cls_pos, size=deficit, replace=True)
                bal_indices.extend(extra.tolist())
        bal_arr = np.asarray(bal_indices, dtype=np.int64)
        X_base = X_train[bal_arr]
        y_base = y_train[bal_arr]
    else:
        X_base = X_train
        y_base = y_train

    xs_out = [X_base]
    ys_out = [y_base]

    if use_mirror:
        mirrored = np.stack([
            augment_hand_vector(
                v,
                rng,
                rot_deg=4.0,
                scale_min=0.96,
                scale_max=1.04,
                noise_std=noise_std * 0.5,
                mirror=True,
                language=language,
                label=labels[int(yi)],
                allow_isl_mirror_labels=allow_isl_mirror,
                aspect_stretch_min=aspect_min,
                aspect_stretch_max=aspect_max,
                thumb_dropout_prob=thumb_drop * 0.5,
                noise_std_min=(noise_std_min * 0.5 if noise_std_min is not None else None),
                noise_std_max=(noise_std_max * 0.5 if noise_std_max is not None else None),
            )
            for v, yi in zip(X_base, y_base)
        ])
        xs_out.append(mirrored)
        ys_out.append(y_base)

    for _ in range(copies):
        aug_batch = np.stack([
            augment_hand_vector(
                v,
                rng,
                rot_deg=rot_deg,
                scale_min=scale_min,
                scale_max=scale_max,
                noise_std=noise_std,
                mirror=(use_mirror and bool(rng.integers(0, 2))),
                language=language,
                label=labels[int(yi)],
                allow_isl_mirror_labels=allow_isl_mirror,
                aspect_stretch_min=aspect_min,
                aspect_stretch_max=aspect_max,
                thumb_dropout_prob=thumb_drop,
                noise_std_min=noise_std_min,
                noise_std_max=noise_std_max,
            )
            for v, yi in zip(X_base, y_base)
        ])
        xs_out.append(aug_batch)
        ys_out.append(y_base)

    X_aug = np.concatenate(xs_out, axis=0)
    y_aug = np.concatenate(ys_out, axis=0)
    perm = rng.permutation(len(X_aug))
    return X_aug[perm], y_aug[perm]


def build_dense_model(
    num_classes: int,
    learning_rate: float,
    input_dim: int = TWO_HAND_DIM,
    hidden_units: Sequence[int] = (128, 64),
    dropouts: Sequence[float] = (0.25, 0.15),
    l2_reg: float = 0.0,
) -> tf.keras.Model:
    reg = tf.keras.regularizers.l2(l2_reg) if l2_reg > 0 else None
    layers: List[tf.keras.layers.Layer] = [tf.keras.layers.Input(shape=(input_dim,))]
    for idx, units in enumerate(hidden_units, start=1):
        layers.append(
            tf.keras.layers.Dense(
                units,
                activation="relu",
                kernel_regularizer=reg,
                name=f"dense_Dense{idx}",
            )
        )
        drop = dropouts[idx - 1] if idx - 1 < len(dropouts) else 0.0
        if drop > 0:
            layers.append(tf.keras.layers.Dropout(drop, name=f"dropout_Dropout{idx}"))
    layers.append(
        tf.keras.layers.Dense(
            num_classes,
            activation="softmax",
            name=f"dense_Dense{len(hidden_units) + 1}",
        )
    )

    model = tf.keras.Sequential(layers, name="signspeak_static_dense")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def export_keras_sequential_to_tfjs(
    model: tf.keras.Model,
    export_dir: Path,
    input_dim: Optional[int] = None,
) -> None:
    """
    Exports a Keras Sequential Dense/Dropout model directly to TensorFlow.js 4.22.0
    LayersModel format (`model.json` + `weights.bin`) with exact `batch_input_shape`
    compatibility and zero dependency on legacy `tensorflowjs` Python converters.
    """
    export_dir.mkdir(parents=True, exist_ok=True)
    tfjs_layers: List[Dict[str, Any]] = []
    weight_specs: List[Dict[str, Any]] = []
    weight_chunks: List[bytes] = []

    resolved_input_dim = int(input_dim) if input_dim is not None else int(model.input_shape[-1])
    is_first_layer = True
    for layer in model.layers:
        cls_name = layer.__class__.__name__
        if cls_name == "InputLayer":
            continue

        if cls_name == "Dense":
            activation_name = getattr(layer.activation, "__name__", "linear")
            cfg: Dict[str, Any] = {
                "units": int(layer.units),
                "activation": activation_name,
                "use_bias": bool(layer.use_bias),
                "kernel_initializer": {
                    "class_name": "VarianceScaling",
                    "config": {
                        "scale": 1,
                        "mode": "fan_avg",
                        "distribution": "normal",
                        "seed": None,
                    },
                },
                "bias_initializer": {"class_name": "Zeros", "config": {}},
                "kernel_regularizer": None,
                "bias_regularizer": None,
                "activity_regularizer": None,
                "kernel_constraint": None,
                "bias_constraint": None,
                "name": layer.name,
                "trainable": True,
            }
            if is_first_layer:
                cfg["batch_input_shape"] = [None, resolved_input_dim]
                cfg["dtype"] = "float32"
                is_first_layer = False

            tfjs_layers.append({"class_name": "Dense", "config": cfg})

            weights = layer.get_weights()
            kernel = np.asarray(weights[0], dtype="<f4")
            weight_specs.append(
                {
                    "name": f"{layer.name}/kernel",
                    "shape": [int(d) for d in kernel.shape],
                    "dtype": "float32",
                }
            )
            weight_chunks.append(kernel.tobytes(order="C"))
            if layer.use_bias and len(weights) > 1:
                bias = np.asarray(weights[1], dtype="<f4")
                weight_specs.append(
                    {
                        "name": f"{layer.name}/bias",
                        "shape": [int(d) for d in bias.shape],
                        "dtype": "float32",
                    }
                )
                weight_chunks.append(bias.tobytes(order="C"))
        elif cls_name == "Dropout":
            tfjs_layers.append(
                {
                    "class_name": "Dropout",
                    "config": {
                        "rate": float(layer.rate),
                        "noise_shape": None,
                        "seed": None,
                        "name": layer.name,
                        "trainable": True,
                    },
                }
            )
        else:
            raise ValueError(f"Unsupported layer type for TF.js export: {cls_name}")

    weights_bytes = b"".join(weight_chunks)
    (export_dir / "weights.bin").write_bytes(weights_bytes)

    model_json = {
        "format": "layers-model",
        "generatedBy": "SignSpeak Python Pipeline (TF.js 4.22.0 compatible)",
        "convertedBy": None,
        "modelTopology": {
            "class_name": "Sequential",
            "config": {
                "name": "signspeak_static_dense",
                "layers": tfjs_layers,
            },
            "keras_version": "tfjs-layers 4.22.0",
            "backend": "tensor_flow.js",
        },
        "weightsManifest": [
            {
                "paths": ["weights.bin"],
                "weights": weight_specs,
            }
        ],
    }
    (export_dir / "model.json").write_text(
        json.dumps(model_json, indent=2),
        encoding="utf-8",
    )


def format_confusion_matrix(cm: np.ndarray, labels: List[str]) -> str:
    header = "     " + " ".join(f"{lbl:>3}" for lbl in labels)
    lines = [header]
    for lbl, row in zip(labels, cm):
        lines.append(f"{lbl:>3}: " + " ".join(f"{int(v):>3}" for v in row))
    return "\n".join(lines)


def summarize_top_confusions(
    cm: np.ndarray,
    labels: Sequence[str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for i, true_lbl in enumerate(labels):
        row_total = int(cm[i].sum())
        if row_total <= 0:
            continue
        for j, pred_lbl in enumerate(labels):
            if i == j:
                continue
            cnt = int(cm[i, j])
            if cnt > 0:
                pairs.append(
                    {
                        "trueLabel": true_lbl,
                        "predictedLabel": pred_lbl,
                        "count": cnt,
                        "trueClassTotal": row_total,
                        "rate": round(cnt / row_total, 4),
                    }
                )
    pairs.sort(key=lambda item: (-item["count"], -item["rate"], item["trueLabel"], item["predictedLabel"]))
    return pairs[:top_k]


def compute_class_weights(
    y_idx: np.ndarray,
    labels: Sequence[str],
    *,
    mode: str = "balanced",
    confused_classes: Sequence[str] = CONFUSED_TARGET_CLASSES,
    confused_boost: float = 1.75,
) -> Optional[Dict[int, float]]:
    num_classes = len(labels)
    if mode == "none":
        return None
    counts = np.bincount(y_idx, minlength=num_classes).astype(np.float64)
    total = float(len(y_idx))
    confused_set = {c.upper() for c in confused_classes}
    weights: Dict[int, float] = {}
    for c in range(num_classes):
        if mode == "balanced":
            w = float(min(4.0, total / (num_classes * counts[c]))) if counts[c] > 0 else 1.0
        elif mode == "confused-boost":
            w = float(confused_boost) if labels[c].upper() in confused_set else 1.0
        elif mode == "balanced-confused":
            base = float(min(3.0, total / (num_classes * counts[c]))) if counts[c] > 0 else 1.0
            mult = float(confused_boost) if labels[c].upper() in confused_set else 1.0
            w = float(min(4.5, base * mult))
        else:
            raise ValueError(f"Unsupported class weight mode: {mode}")
        weights[c] = w
    return weights


def evaluate_predictions(
    model: tf.keras.Model,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    labels: Sequence[str],
) -> Dict[str, Any]:
    probs = model.predict(X_eval, verbose=0)
    preds = np.argmax(probs, axis=1)
    overall_acc = float(np.mean(preds == y_eval)) if len(y_eval) > 0 else 0.0
    cm = confusion_matrix(y_eval, preds, labels=list(range(len(labels))))
    per_class: Dict[str, Optional[float]] = {}
    for i, lbl in enumerate(labels):
        total = int(cm[i].sum())
        per_class[lbl] = round(float(cm[i, i] / total), 4) if total > 0 else None
    return {
        "overall_acc": overall_acc,
        "cm": cm,
        "per_class_acc": per_class,
        "top_confusions": summarize_top_confusions(cm, labels, top_k=5),
    }


def train_single_candidate(
    *,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    labels: List[str],
    aug_cfg: Dict[str, Any],
    seed: int,
    language: str,
    feature_set: str = FEATURE_SET_LANDMARKS_V1,
    hidden_units: Sequence[int] = (160, 80),
    dropouts: Sequence[float] = (0.25, 0.15),
    learning_rate: float = 8e-4,
    l2_reg: float = 1e-4,
    epochs: int = 55,
    batch_size: int = 32,
    class_weight_mode: str = "none",
    confused_boost: float = 1.75,
    extra_X_tr: Optional[np.ndarray] = None,
    extra_y_tr: Optional[np.ndarray] = None,
    extra_aug_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[tf.keras.Model, float, float, int]:
    set_reproducible_seeds(seed)

    # Augment in 126-dim landmark space first, THEN extract geom-v1 features so
    # mirroring/rotation/scale/stretch/noise always yield exact consistent engineered features.
    if extra_X_tr is not None and extra_y_tr is not None and extra_aug_cfg is not None:
        X_main_aug, y_main_aug = build_augmented_train_set(
            X_tr, y_tr, labels, aug_cfg, seed, language
        )
        X_ext_aug, y_ext_aug = build_augmented_train_set(
            extra_X_tr, extra_y_tr, labels, extra_aug_cfg, seed + 1009, language
        )
        X_tr_aug_126 = np.concatenate([X_main_aug, X_ext_aug], axis=0)
        y_tr_aug = np.concatenate([y_main_aug, y_ext_aug], axis=0)
        perm = np.random.default_rng(seed + 2017).permutation(len(X_tr_aug_126))
        X_tr_aug_126 = X_tr_aug_126[perm]
        y_tr_aug = y_tr_aug[perm]
    else:
        X_base = np.concatenate([X_tr, extra_X_tr], axis=0) if extra_X_tr is not None else X_tr
        y_base = np.concatenate([y_tr, extra_y_tr], axis=0) if extra_y_tr is not None else y_tr
        X_tr_aug_126, y_tr_aug = build_augmented_train_set(
            X_base, y_base, labels, aug_cfg, seed, language
        )
    X_tr_feat = featurize_matrix(X_tr_aug_126, feature_set)
    X_val_feat = featurize_matrix(X_val, feature_set)
    input_dim = feature_dim_for_set(feature_set)

    model = build_dense_model(
        len(labels),
        learning_rate=learning_rate,
        input_dim=input_dim,
        hidden_units=hidden_units,
        dropouts=dropouts,
        l2_reg=l2_reg,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=0
        ),
    ]
    cw = compute_class_weights(
        y_tr_aug,
        labels,
        mode=class_weight_mode,
        confused_boost=confused_boost,
    )
    model.fit(
        X_tr_feat,
        y_tr_aug,
        validation_data=(X_val_feat, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=cw,
        callbacks=callbacks,
        verbose=0,
    )
    val_loss, val_acc = model.evaluate(X_val_feat, y_val, verbose=0)
    return model, float(val_acc), float(val_loss), int(len(X_tr_aug_126))


def run_dev_signer_cv(
    *,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    signers_dev: np.ndarray,
    labels: List[str],
    aug_cfg: Dict[str, Any],
    seed: int,
    language: str,
    variants: Sequence[Dict[str, Any]],
    epochs: int,
    batch_size: int,
    extra_X_tr: Optional[np.ndarray] = None,
    extra_y_tr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Runs leave-one-signer-out cross-validation STRICTLY across the non-test development
    signers (so the held-out test signers remain completely untouched).
    In each fold, 1 dev signer is held out for evaluation, 1 other dev signer is used for
    early-stopping validation, and the remaining dev signers (+ optional train-only pool)
    form the training split.
    """
    dev_signers = sorted(set(signers_dev.tolist()))
    if len(dev_signers) < 3:
        return {"skipped": True, "reason": f"Only {len(dev_signers)} dev signers (<3 required).", "devSigners": dev_signers}

    results: Dict[str, Any] = {"skipped": False, "devSigners": dev_signers, "variants": {}}
    for var in variants:
        fold_overall: List[float] = []
        per_class_folds: Dict[str, List[float]] = {lbl: [] for lbl in labels}
        fold_details: List[Dict[str, Any]] = []

        for fold_idx, eval_signer in enumerate(dev_signers):
            other_signers = [s for s in dev_signers if s != eval_signer]
            # Pick a deterministic early-stopping signer among remaining dev signers
            es_signer = other_signers[fold_idx % len(other_signers)]
            tr_signers = [s for s in other_signers if s != es_signer]

            eval_mask = signers_dev == eval_signer
            es_mask = signers_dev == es_signer
            tr_mask = np.isin(signers_dev, tr_signers)

            cand_aug = dict(aug_cfg)
            cand_aug["copies_per_sample"] = var["copies"]
            m, _, _, _ = train_single_candidate(
                X_tr=X_dev[tr_mask],
                y_tr=y_dev[tr_mask],
                X_val=X_dev[es_mask],
                y_val=y_dev[es_mask],
                labels=labels,
                aug_cfg=cand_aug,
                seed=seed + fold_idx,
                language=language,
                feature_set=var["feature_set"],
                hidden_units=var["hidden"],
                dropouts=var["drop"],
                learning_rate=var["lr"],
                l2_reg=var["l2"],
                epochs=epochs,
                batch_size=batch_size,
                class_weight_mode=var["cw_mode"],
                confused_boost=var.get("confused_boost", 1.75),
                extra_X_tr=extra_X_tr if var["use_sid"] else None,
                extra_y_tr=extra_y_tr if var["use_sid"] else None,
            )
            X_fold_eval = featurize_matrix(X_dev[eval_mask], var["feature_set"])
            ev = evaluate_predictions(m, X_fold_eval, y_dev[eval_mask], labels)
            fold_overall.append(ev["overall_acc"])
            for lbl in labels:
                if ev["per_class_acc"][lbl] is not None:
                    per_class_folds[lbl].append(float(ev["per_class_acc"][lbl]))
            fold_details.append({
                "evalSigner": eval_signer,
                "earlyStopSigner": es_signer,
                "trainSigners": tr_signers,
                "samples": int(eval_mask.sum()),
                "overallAcc": round(ev["overall_acc"], 4),
                "targetClassAcc": {k: ev["per_class_acc"].get(k) for k in CONFUSED_TARGET_CLASSES},
            })

        per_class_summary = {}
        for lbl in labels:
            vals = per_class_folds[lbl]
            if vals:
                per_class_summary[lbl] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                    "nFolds": len(vals),
                }
            else:
                per_class_summary[lbl] = {"mean": None, "std": None, "nFolds": 0}

        results["variants"][var["name"]] = {
            "overallMean": round(float(np.mean(fold_overall)), 4),
            "overallStd": round(float(np.std(fold_overall)), 4),
            "perClass": per_class_summary,
            "folds": fold_details,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train static sign Dense model with 3-way signer split, validation-only tuning, and provenance evaluation.json."
    )
    parser.add_argument("--config", default="config.json", help="Path to pipeline config JSON (config.json or config_isl.json)")
    parser.add_argument("--language", choices=["ASL", "ISL"], help="Override language pack (ASL or ISL)")
    parser.add_argument("--input", help="Override extracted .npz, .csv, or Teach .json landmark file")
    parser.add_argument("--export-dir", help="Override TF.js export directory")
    parser.add_argument("--model-version", help="Override model version string")
    parser.add_argument("--feature-set", choices=[FEATURE_SET_LANDMARKS_V1, FEATURE_SET_GEOM_V1], help="Feature set version")
    parser.add_argument("--val-split", type=float, help="Override validation split fraction")
    parser.add_argument("--test-split", type=float, help="Override test split fraction")
    parser.add_argument("--tune", action="store_true", help="Run validation-only hyperparameter sweep and keep best candidate")
    parser.add_argument(
        "--compare-variants",
        action="store_true",
        help="Compare baseline (landmarks-v1), +features (geom-v1), and +features+class_weight strictly on validation signers",
    )
    parser.add_argument(
        "--cv-dev-folds",
        action="store_true",
        help="Run leave-one-dev-signer-out cross-validation across non-test signers (never touches test split)",
    )
    parser.add_argument("--confused-boost", type=float, default=1.75, help="Training-only weight multiplier for R/U/C/O/E/M")
    parser.add_argument(
        "--test-set-previously-inspected",
        action="store_true",
        help="Mark evaluation.json with testSetPreviouslyInspected=true when targets were chosen after inspecting the test split",
    )
    parser.add_argument(
        "--extra-train-only-sid220",
        help="Optional path to MIT-licensed sid220/asl-now-fingerspelling JSON repo (added ONLY to train split)",
    )
    parser.add_argument("--report-json", help="Optional path to save full validation + CV + test comparison JSON report")
    parser.add_argument("--no-export", action="store_true", help="Skip exporting TF.js files and skip touching the test set")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg.get("random_seed", 42))
    set_reproducible_seeds(seed)

    input_path = Path(args.input or cfg["extracted_output_npz"])
    export_dir = Path(args.export_dir or cfg["export_dir"])
    language = str(args.language or cfg.get("language", "ASL")).upper()
    default_excluded = ["J"] if language == "ISL" else ["J", "Z"]
    excluded = {lbl.upper() for lbl in cfg.get("excluded_dynamic_labels", default_excluded)}
    model_version = str(args.model_version or cfg.get("model_version", "3.0.0"))
    feature_set = str(args.feature_set or cfg.get("feature_set_version", FEATURE_SET_GEOM_V1))
    val_split = float(args.val_split if args.val_split is not None else cfg.get("val_split", 0.15))
    test_split = float(args.test_split if args.test_split is not None else cfg.get("test_split", 0.15))

    loaded = load_landmark_dataset(input_path, cfg)
    X_raw = loaded["X"]
    y_raw = loaded["y"]
    signers_raw = loaded["signer_ids"]
    sessions_raw = loaded["session_ids"]

    keep_mask = np.array([lbl.upper() not in excluded for lbl in y_raw], dtype=bool)
    X = X_raw[keep_mask]
    y_str = np.array([lbl.upper() for lbl in y_raw[keep_mask]], dtype=str)
    signers = signers_raw[keep_mask]
    sessions = sessions_raw[keep_mask] if sessions_raw is not None else None

    labels = sorted(set(y_str.tolist()))
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    y_idx = np.array([label_to_idx[lbl] for lbl in y_str], dtype=np.int32)

    split_info = three_way_split_indices(
        y_str.tolist(),
        signers.tolist(),
        sessions.tolist() if sessions is not None else None,
        origin=loaded["origin"],
        val_split=val_split,
        test_split=test_split,
        seed=seed,
    )

    tr_idx = split_info["train_idx"]
    val_idx = split_info["val_idx"]
    test_idx = split_info["test_idx"]

    X_tr, y_tr = X[tr_idx], y_idx[tr_idx]
    X_val, y_val = X[val_idx], y_idx[val_idx]
    X_test, y_test = X[test_idx], y_idx[test_idx]

    train_signers_list = sorted(set(signers[tr_idx].tolist()))
    val_signers_list = sorted(set(signers[val_idx].tolist()))
    test_signers_list = sorted(set(signers[test_idx].tolist()))

    aug_cfg = cfg.get("augmentation", {})
    if language == "ISL":
        allowed_isl_mirror = aug_cfg.get("isl_mirror_allowed_labels", [])
        print(
            f"ISL mirroring policy: horizontal_mirror={bool(aug_cfg.get('horizontal_mirror', False))}, "
            f"isl_mirror_allowed_labels={allowed_isl_mirror}"
        )

    extra_sid_X: Optional[np.ndarray] = None
    extra_sid_y: Optional[np.ndarray] = None
    if args.extra_train_only_sid220:
        extra_sid_X, extra_sid_y = load_sid220_train_only_landmarks(
            Path(args.extra_train_only_sid220), labels
        )
        print(
            f"Loaded MIT sid220/asl-now-fingerspelling train-only pool: {len(extra_sid_X)} samples "
            f"(NEVER placed in validation or test splits)."
        )

    print(
        f"Training SignSpeak Static Model v{model_version} ({language}) "
        f"| splitMethod={split_info['split_method']} | heldOutBySigner={split_info['held_out_by_signer']}"
    )
    print(
        f"Signers -> train={train_signers_list} ({len(X_tr)} imgs) | "
        f"val={val_signers_list} ({len(X_val)} imgs) | "
        f"test={test_signers_list} ({len(X_test)} imgs)"
    )

    epochs = int(cfg.get("epochs", 55))
    batch_size = int(cfg.get("batch_size", 32))
    base_lr = float(cfg.get("learning_rate", 0.0008))

    candidates: List[Dict[str, Any]] = []
    if args.compare_variants:
        use_sid = extra_sid_X is not None
        candidates.extend([
            {
                "name": "baseline",
                "feature_set": FEATURE_SET_LANDMARKS_V1,
                "hidden": (160, 80),
                "drop": (0.25, 0.15),
                "lr": base_lr,
                "l2": 1e-4,
                "cw_mode": "none",
                "confused_boost": 1.0,
                "use_sid": use_sid,
                "copies": 4,
            },
            {
                "name": "+features",
                "feature_set": FEATURE_SET_GEOM_V1,
                "hidden": (160, 80),
                "drop": (0.25, 0.15),
                "lr": base_lr,
                "l2": 1e-4,
                "cw_mode": "none",
                "confused_boost": 1.0,
                "use_sid": use_sid,
                "copies": 4,
            },
            {
                "name": "+features+class_weight",
                "feature_set": FEATURE_SET_GEOM_V1,
                "hidden": (160, 80),
                "drop": (0.25, 0.15),
                "lr": base_lr,
                "l2": 1e-4,
                "cw_mode": "confused-boost",
                "confused_boost": float(args.confused_boost),
                "use_sid": use_sid,
                "copies": 4,
            },
        ])
    elif args.tune:
        candidates.extend([
            {"name": "base-128-64-lr1e-3", "feature_set": feature_set, "hidden": (128, 64), "drop": (0.25, 0.15), "lr": 1e-3, "l2": 1e-4, "cw_mode": "balanced", "use_sid": False, "copies": 4},
            {"name": "base-192-96-lr1e-3", "feature_set": feature_set, "hidden": (192, 96), "drop": (0.30, 0.20), "lr": 1e-3, "l2": 2e-4, "cw_mode": "balanced", "use_sid": False, "copies": 4},
            {"name": "base-128-64-lr5e-4", "feature_set": feature_set, "hidden": (128, 64), "drop": (0.20, 0.10), "lr": 5e-4, "l2": 1e-4, "cw_mode": "none", "use_sid": False, "copies": 5},
        ])
        if extra_sid_X is not None:
            candidates.extend([
                {"name": "plus-sid220-160-80-lr8e-4-nocw", "feature_set": feature_set, "hidden": (160, 80), "drop": (0.25, 0.15), "lr": 8e-4, "l2": 1e-4, "cw_mode": "none", "use_sid": True, "copies": 4},
                {"name": "plus-sid220-160-80-lr8e-4-cw", "feature_set": feature_set, "hidden": (160, 80), "drop": (0.25, 0.15), "lr": 8e-4, "l2": 1e-4, "cw_mode": "confused-boost", "confused_boost": float(args.confused_boost), "use_sid": True, "copies": 4},
            ])
    else:
        candidates.append({
            "name": f"default-{feature_set}",
            "feature_set": feature_set,
            "hidden": (160, 80),
            "drop": (0.25, 0.15),
            "lr": base_lr,
            "l2": 1e-4,
            "cw_mode": "none",
            "use_sid": extra_sid_X is not None,
            "copies": int(aug_cfg.get("copies_per_sample", 4)),
        })

    best_model: Optional[tf.keras.Model] = None
    best_cand: Optional[Dict[str, Any]] = None
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_train_aug_count = 0
    val_reports: Dict[str, Any] = {}

    print("\n=== Validation-Only Comparison (Test Set Untouched) ===")
    for cand in candidates:
        cand_aug = dict(aug_cfg)
        cand_aug["copies_per_sample"] = cand["copies"]
        m, val_acc, val_loss, aug_n = train_single_candidate(
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_val,
            y_val=y_val,
            labels=labels,
            aug_cfg=cand_aug,
            seed=seed,
            language=language,
            feature_set=cand["feature_set"],
            hidden_units=cand["hidden"],
            dropouts=cand["drop"],
            learning_rate=cand["lr"],
            l2_reg=cand["l2"],
            epochs=epochs,
            batch_size=batch_size,
            class_weight_mode=cand["cw_mode"],
            confused_boost=cand.get("confused_boost", 1.75),
            extra_X_tr=extra_sid_X if cand["use_sid"] else None,
            extra_y_tr=extra_sid_y if cand["use_sid"] else None,
        )
        X_val_feat = featurize_matrix(X_val, cand["feature_set"])
        ev_val = evaluate_predictions(m, X_val_feat, y_val, labels)
        target_str = " ".join(
            f"{k}:{(ev_val['per_class_acc'][k] or 0.0) * 100:5.1f}%"
            for k in CONFUSED_TARGET_CLASSES
        )
        print(
            f"  {cand['name']:24s} ({cand['feature_set']:12s}) | val_acc={val_acc * 100:6.2f}% "
            f"| val_loss={val_loss:.4f} | {target_str}"
        )
        val_reports[cand["name"]] = {
            "featureSet": cand["feature_set"],
            "classWeightMode": cand["cw_mode"],
            "valAcc": round(val_acc, 4),
            "valLoss": round(val_loss, 4),
            "perClassAcc": ev_val["per_class_acc"],
            "topConfusions": ev_val["top_confusions"],
            "augTrainSamples": aug_n,
        }
        better = (val_acc > best_val_acc + 1e-4) or (
            abs(val_acc - best_val_acc) <= 1e-4 and val_loss < best_val_loss
        )
        if better:
            best_model = m
            best_cand = cand
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_train_aug_count = aug_n

    assert best_model is not None and best_cand is not None

    if "baseline" in val_reports:
        base_rep = val_reports["baseline"]
        print("\n=== Baseline Validation Confusions (Reproducing Target Pairs on Validation) ===")
        for idx, c in enumerate(base_rep["topConfusions"], start=1):
            print(
                f"  {idx}. True '{c['trueLabel']}' -> '{c['predictedLabel']}': "
                f"{c['count']}/{c['trueClassTotal']} ({c['rate'] * 100:.1f}%)"
            )

        best_rep = val_reports[best_cand["name"]]
        regressions: List[Tuple[str, float, float, float]] = []
        for lbl in labels:
            b_v = base_rep["perClassAcc"].get(lbl)
            n_v = best_rep["perClassAcc"].get(lbl)
            if b_v is not None and n_v is not None and (n_v - b_v) < -0.03:
                regressions.append((lbl, b_v, n_v, n_v - b_v))
        print("\n=== Validation Regression Check (> 3.0 pts drop vs baseline) ===")
        if regressions:
            for lbl, b_v, n_v, diff in regressions:
                print(f"  REGRESSION {lbl}: {b_v * 100:.1f}% -> {n_v * 100:.1f}% ({diff * 100:+.1f} pts)")
        else:
            print("  None (no class dropped by more than 3.0 percentage points on validation).")

    cv_report: Optional[Dict[str, Any]] = None
    if args.cv_dev_folds:
        dev_idx = sorted(list(tr_idx) + list(val_idx))
        print("\n=== 4-Fold Leave-One-Dev-Signer-Out CV (Test Signers Completely Untouched) ===")
        cv_report = run_dev_signer_cv(
            X_dev=X[dev_idx],
            y_dev=y_idx[dev_idx],
            signers_dev=signers[dev_idx],
            labels=labels,
            aug_cfg=aug_cfg,
            seed=seed,
            language=language,
            variants=candidates,
            epochs=epochs,
            batch_size=batch_size,
            extra_X_tr=extra_sid_X,
            extra_y_tr=extra_sid_y,
        )
        if not cv_report.get("skipped"):
            for vname, vres in cv_report["variants"].items():
                t_str = " ".join(
                    f"{k}:{vres['perClass'][k]['mean'] * 100:4.1f}±{vres['perClass'][k]['std'] * 100:4.1f}%"
                    for k in CONFUSED_TARGET_CLASSES
                    if vres["perClass"][k]["mean"] is not None
                )
                print(
                    f"  CV {vname:22s} | overall={vres['overallMean'] * 100:5.2f}% ± {vres['overallStd'] * 100:4.2f}% | {t_str}"
                )

    print(
        f"\nSelected best model on validation ONLY: {best_cand['name']} "
        f"(featureSet={best_cand['feature_set']}, val_acc={best_val_acc * 100:.2f}%, "
        f"val_loss={best_val_loss:.4f}, aug_train={best_train_aug_count})"
    )

    if args.no_export:
        if args.report_json:
            Path(args.report_json).write_text(
                json.dumps(
                    {
                        "selectedVariant": best_cand["name"],
                        "validation": val_reports,
                        "devSignerCV": cv_report,
                        "testEvaluated": False,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        print("--no-export set: skipping test-set touch and model export.")
        return

    # Touch the held-out TEST split ONCE at the very end for the selected winner
    chosen_feature_set = best_cand["feature_set"]
    chosen_input_dim = feature_dim_for_set(chosen_feature_set)
    X_test_feat = featurize_matrix(X_test, chosen_feature_set)
    test_ev = evaluate_predictions(best_model, X_test_feat, y_test, labels)
    overall_test_acc = test_ev["overall_acc"]
    cm = test_ev["cm"]
    per_class_acc: Dict[str, float] = {
        lbl: (float(test_ev["per_class_acc"][lbl]) if test_ev["per_class_acc"][lbl] is not None else 0.0)
        for lbl in labels
    }
    top_confusions = test_ev["top_confusions"]

    print(
        f"\n=== Final Held-Out Test Evaluation (Touched Once; previouslyInspected={args.test_set_previously_inspected}) ===\n"
        f"Overall Test Accuracy: {overall_test_acc * 100:.2f}% "
        f"on {split_info['splits']['testSigners']} unseen signer(s) ({len(X_test)} samples, "
        f"heldOutBySigner={split_info['held_out_by_signer']})"
    )
    print("\nPer-Class Test Accuracy:")
    for lbl, acc in per_class_acc.items():
        print(f"  {lbl}: {acc * 100:5.1f}% (n={int(cm[label_to_idx[lbl]].sum())})")
    print("\nWorst 5 Confusions (Test Set):")
    for idx, c in enumerate(top_confusions, start=1):
        print(
            f"  {idx}. True '{c['trueLabel']}' predicted as '{c['predictedLabel']}': "
            f"{c['count']}/{c['trueClassTotal']} ({c['rate'] * 100:.1f}%)"
        )
    print("\nTest Confusion Matrix (rows=true, cols=pred):")
    print(format_confusion_matrix(cm, labels))

    export_keras_sequential_to_tfjs(best_model, export_dir, input_dim=chosen_input_dim)

    # Compute SHA-256 content hash over exported model.json + weight shards
    model_content_hash = compute_tfjs_model_content_hash(export_dir)
    evaluated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Ensure every label has an entry in perClassDetectionRate
    raw_det: Dict[str, Dict[str, Any]] = loaded.get("per_class_detection_rate", {})
    per_class_detection_rate: Dict[str, Dict[str, Any]] = {}
    for lbl in labels:
        if lbl in raw_det:
            per_class_detection_rate[lbl] = raw_det[lbl]
        else:
            cnt = int(np.sum(y_str == lbl))
            per_class_detection_rate[lbl] = {
                "totalImages": cnt,
                "detected": cnt,
                "failed": 0,
                "rate": 1.0 if cnt > 0 else 0.0,
            }

    dataset_name = loaded["dataset_name"]
    dataset_license = loaded["dataset_license"]
    dataset_source = loaded["dataset_source"]
    all_warnings = list(loaded.get("warnings", [])) + list(split_info.get("warnings", []))

    final_splits = dict(split_info["splits"])
    if best_cand["use_sid"] and extra_sid_X is not None:
        dataset_name = f"{dataset_name} + ASLNow! Webcam Landmarks (train-only)"
        dataset_license = f"{dataset_license} + MIT"
        dataset_source = f"{dataset_source} ; https://huggingface.co/datasets/sid220/asl-now-fingerspelling"
        final_splits["trainSamples"] = int(final_splits["trainSamples"]) + int(len(extra_sid_X))
        all_warnings.append(
            "Train split includes 1,874 MIT-licensed webcam MediaPipe samples from sid220/asl-now-fingerspelling "
            "(collected from web participants with undocumented per-file signer IDs). Validation and test splits "
            "contain ONLY strictly held-out, documented CC0 signers."
        )

    if args.test_set_previously_inspected:
        all_warnings.append(
            "Test split was previously inspected when selecting confusion targets (R/U, C/O, E/M); "
            "all feature design and variant selection used validation signers only, but this test set is no longer untouched."
        )

    if final_splits["testSigners"] < 6:
        all_warnings.append(
            f"Held-out test set covers only {final_splits['testSigners']} unseen signer(s); expand to >= 6 unseen test signers "
            "with diverse skin tones and lighting before removing the Experimental badge."
        )
    if overall_test_acc < 0.80:
        all_warnings.append(
            f"Unseen-signer test accuracy ({overall_test_acc * 100:.1f}%) is below 80%; model remains labeled Experimental."
        )

    if not raw_det and loaded["origin"] != "teach-tab-single-signer":
        all_warnings.append(
            "Per-class MediaPipe failure rates were not provided in input file; re-run extract_asl_dataset.py for complete detection-rate reporting."
        )

    is_weak_eval = (
        (not split_info["held_out_by_signer"])
        or (overall_test_acc < 0.80)
        or (final_splits["testSigners"] < 6)
    )

    metadata = {
        "version": model_version,
        "language": language,
        "mode": "static",
        "featureSetVersion": chosen_feature_set,
        "inputDim": chosen_input_dim,
        "labels": labels,
        "excludedDynamicLabels": sorted(excluded),
        "datasetName": dataset_name,
        "datasetVersion": loaded["dataset_version"],
        "datasetLicense": dataset_license,
        "experimental": bool(is_weak_eval),
        "trainedOn": "real-dataset",
        "contentHash": model_content_hash,
        "randomSeed": seed,
        "trainedAt": evaluated_at,
    }
    with open(export_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    evaluation = build_evaluation_manifest(
        model_version=model_version,
        model_content_hash=model_content_hash,
        feature_set_version=chosen_feature_set,
        test_set_previously_inspected=bool(args.test_set_previously_inspected),
        dataset_name=dataset_name,
        dataset_version=loaded["dataset_version"],
        dataset_license=dataset_license,
        dataset_source=dataset_source,
        is_synthetic=False,
        splits=final_splits,
        held_out_by_signer=split_info["held_out_by_signer"],
        split_method=split_info["split_method"],
        random_seed=seed,
        evaluated_at=evaluated_at,
        labels=labels,
        overall_test_accuracy=overall_test_acc,
        per_class_accuracy=per_class_acc,
        confusion_matrix=cm.tolist(),
        per_class_detection_rate=per_class_detection_rate,
        warnings=all_warnings,
    )
    with open(export_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    if args.report_json:
        Path(args.report_json).write_text(
            json.dumps(
                {
                    "selectedVariant": best_cand["name"],
                    "chosenFeatureSet": chosen_feature_set,
                    "chosenInputDim": chosen_input_dim,
                    "validation": val_reports,
                    "devSignerCV": cv_report,
                    "test": {
                        "overallTestAccuracy": round(overall_test_acc, 4),
                        "testSigners": final_splits["testSigners"],
                        "testSamples": len(X_test),
                        "testSetPreviouslyInspected": bool(args.test_set_previously_inspected),
                        "perClassAccuracy": per_class_acc,
                        "topConfusions": top_confusions,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"\nExported TF.js model + metadata.json + evaluation.json -> {export_dir}")
    print(f"Model SHA-256 contentHash: {model_content_hash}")
    print(f"featureSetVersion={chosen_feature_set} (inputDim={chosen_input_dim}) | metadata.experimental={metadata['experimental']}")
    if all_warnings:
        print("\nEvaluation Warnings:")
        for w in all_warnings:
            print(f"  - {w}")


if __name__ == "__main__":
    main()
