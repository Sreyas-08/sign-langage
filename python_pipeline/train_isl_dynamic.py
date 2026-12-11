#!/usr/bin/env python3
"""
Train & export SignSpeak's on-device ISL dynamic word classifier (30-frame 1D-CNN)
from INCLUDE-50 MediaPipe landmarks (derived from Zenodo 4010759, CC-BY-4.0).

Strictly enforces:
  1. Exact normalization parity with src/ml/normalization.ts (normalizeTwoHandFrame:
     wrist-centered, palm-scaled, sorted by wrist X when 2 hands present, single hand
     always packed into slot 0).
  2. Minimum dynamic samples per class threshold (config_isl.json: 10).
  3. Horizontal mirroring DISABLED by default for ISL two-hand signs.
  4. Fixed random seed (42), validation-only model selection, test split touched ONCE.
  5. Honest provenance manifest (evaluation.json) with SHA-256 content hash,
     heldOutBySigner=false (since the published INCLUDE-50 split is not signer-disjoint),
     per-class accuracy, confusion matrix, and per-class landmark detection rates.
  6. Direct TF.js 4.22.0 LayersModel export (Conv1D / MaxPooling1D /
     GlobalAveragePooling1D / Dropout / Dense).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from pipeline_utils import (
    MIN_DYNAMIC_SAMPLES_PER_CLASS,
    TWO_HAND_DIM,
    check_dynamic_samples_threshold,
    compute_tfjs_model_content_hash,
)

SEQUENCE_LENGTH = 30

# Clean human-readable display labels for INCLUDE-50 dataset sign names
DISPLAY_LABEL_MAP = {
    "Big large": "Big / Large",
    "Small little": "Small / Little",
    "Store or Shop": "Store / Shop",
    "Good Morning": "Good Morning",
    "Thank you": "Thank you",
    "Train Ticket": "Train Ticket",
    "Cell phone": "Cell phone",
    "You (plural)": "You (plural)",
    "T-Shirt": "T-Shirt",
}


def canonical_word_label(raw: str) -> str:
    s = raw.strip()
    if s in DISPLAY_LABEL_MAP:
        return DISPLAY_LABEL_MAP[s]
    # Preserve standard title case while keeping multi-word labels natural
    return s[0].upper() + s[1:] if s else s


def compute_hand_scale(pts: np.ndarray) -> float:
    """Exact parity with src/ml/normalization.ts computeHandScale."""
    wrist = pts[0]
    palm_len = float(np.linalg.norm(pts[9] - wrist))
    max_dist = float(np.max(np.linalg.norm(pts[1:] - wrist, axis=1)))
    scale = palm_len if palm_len > 1e-4 else max_dist
    return scale if scale > 1e-6 else 1.0


def normalize_single_hand(pts: np.ndarray) -> np.ndarray:
    wrist = pts[0]
    scale = compute_hand_scale(pts)
    return ((pts - wrist) / scale).astype(np.float32).reshape(-1)


def normalize_two_hand_frame_exact(hand_a: Optional[np.ndarray], hand_b: Optional[np.ndarray]) -> np.ndarray:
    """
    Exact parity with src/ml/normalization.ts normalizeTwoHandFrame():
    - When 2 hands are active, sort by horizontal wrist x (ascending) into [0..62] and [63..125].
    - When 1 hand is active, always place it into slot 0 [0..62] and zero-pad [63..125].
    """
    active = [h for h in (hand_a, hand_b) if h is not None]
    out = np.zeros(TWO_HAND_DIM, dtype=np.float32)
    if not active:
        return out
    if len(active) >= 2:
        active.sort(key=lambda h: float(h[0, 0]))
        out[:63] = normalize_single_hand(active[0])
        out[63:] = normalize_single_hand(active[1])
    else:
        out[:63] = normalize_single_hand(active[0])
    return out


def is_hand_present(block63: np.ndarray) -> bool:
    return bool(np.max(np.abs(block63)) > 1e-6)


def resample_sequence(frames: List[np.ndarray], target_len: int = SEQUENCE_LENGTH) -> np.ndarray:
    if not frames:
        return np.zeros((target_len, TWO_HAND_DIM), dtype=np.float32)
    idxs = np.linspace(0, len(frames) - 1, target_len)
    return np.stack([frames[int(round(i))] for i in idxs], axis=0).astype(np.float32)


def load_include50_sequences(
    raw_npz_path: Path,
    min_samples_per_class: int = MIN_DYNAMIC_SAMPLES_PER_CLASS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Dict[str, Any]], List[str]]:
    """
    Loads raw MediaPipe INCLUDE-50 sequences (T, 126), normalizes every frame with
    exact src/ml/normalization.ts parity, trims inactive resting frames, resamples
    to 30 frames, and logs per-class clip & frame detection rates.
    """
    data = np.load(raw_npz_path, allow_pickle=True)
    raw_seqs = data["sequences"]
    raw_signs = [canonical_word_label(str(s)) for s in data["signs"]]
    raw_splits = [str(s) for s in data["splits"]]

    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    split_list: List[str] = []

    clip_stats: Dict[str, Dict[str, int]] = {}
    for seq_raw, sign, sp in zip(raw_seqs, raw_signs, raw_splits):
        st = clip_stats.setdefault(
            sign,
            {
                "totalImages": 0,  # total clips
                "detected": 0,     # clips with >= 3 hand frames
                "failed": 0,
                "twoHandDetected": 0,  # clips where >= 25% of active frames had 2 hands
                "totalFrames": 0,
                "handFrames": 0,
                "twoHandFrames": 0,
            },
        )
        st["totalImages"] += 1
        T = seq_raw.shape[0]
        norm_frames: List[np.ndarray] = []
        active_indices: List[int] = []
        clip_two_hand = 0

        for t in range(T):
            st["totalFrames"] += 1
            b0 = seq_raw[t, :63]
            b1 = seq_raw[t, 63:]
            p0 = b0.reshape(21, 3) if is_hand_present(b0) else None
            p1 = b1.reshape(21, 3) if is_hand_present(b1) else None
            if p0 is not None or p1 is not None:
                st["handFrames"] += 1
                active_indices.append(t)
            if p0 is not None and p1 is not None:
                st["twoHandFrames"] += 1
                clip_two_hand += 1
            norm_frames.append(normalize_two_hand_frame_exact(p0, p1))

        if len(active_indices) < 3:
            st["failed"] += 1
            continue

        st["detected"] += 1
        if clip_two_hand / len(active_indices) >= 0.25:
            st["twoHandDetected"] += 1

        a0, a1 = active_indices[0], active_indices[-1]
        trimmed = norm_frames[a0 : a1 + 1]
        X_list.append(resample_sequence(trimmed, SEQUENCE_LENGTH))
        y_list.append(sign)
        split_list.append(sp)

    # Enforce min_dynamic_samples_per_class
    passed, _counts, deficits, _err = check_dynamic_samples_threshold(
        y_list, min_per_class=min_samples_per_class
    )
    if not passed:
        keep_set = {lbl for lbl, cnt in Counter(y_list).items() if cnt >= min_samples_per_class}
        kept = [(x, y, s) for x, y, s in zip(X_list, y_list, split_list) if y in keep_set]
        X_list = [k[0] for k in kept]
        y_list = [k[1] for k in kept]
        split_list = [k[2] for k in kept]

    per_class_det: Dict[str, Dict[str, Any]] = {}
    for sign in sorted(set(y_list)):
        st = clip_stats[sign]
        tot = max(1, st["totalImages"])
        det = st["detected"]
        per_class_det[sign] = {
            "totalImages": st["totalImages"],
            "detected": det,
            "failed": st["failed"],
            "rate": round(det / tot, 4),
            "twoHandDetected": st["twoHandDetected"],
            "twoHandRate": round(st["twoHandDetected"] / max(1, det), 4),
            "frameDetectionRate": round(st["handFrames"] / max(1, st["totalFrames"]), 4),
        }

    dropped_classes = sorted(deficits.keys()) if not passed else []
    return (
        np.stack(X_list, axis=0),
        np.array(y_list),
        np.array(split_list),
        per_class_det,
        dropped_classes,
    )


def augment_dynamic_sequence(
    seq: np.ndarray,
    rng: np.random.Generator,
    rot_deg: float = 10.0,
    scale_jitter: float = 0.07,
    noise_std: float = 0.015,
) -> np.ndarray:
    """
    Training-only augmentation for 30-frame 126-dim ISL dynamic signs:
    - Small 2D rotation + uniform scale + Gaussian jitter (applied consistently across time)
    - Small temporal warp / crop (±2 frames)
    - NO horizontal mirroring (unsafe for asymmetric two-hand ISL signs unless validated).
    """
    T, D = seq.shape
    # Temporal crop/shift jitter
    if rng.random() < 0.7:
        start = int(rng.integers(0, 3))
        end = T - int(rng.integers(0, 3))
        if end - start >= 18:
            sub = seq[start:end]
            idxs = np.linspace(0, len(sub) - 1, T)
            out = np.stack([sub[int(round(i))] for i in idxs], axis=0).astype(np.float32)
        else:
            out = seq.copy()
    else:
        out = seq.copy()

    angle = math.radians(float(rng.uniform(-rot_deg, rot_deg)))
    ca, sa = math.cos(angle), math.sin(angle)
    scale = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))

    for slot_off in (0, 63):
        block = out[:, slot_off : slot_off + 63].reshape(T, 21, 3)
        active_mask = np.max(np.abs(block), axis=(1, 2)) > 1e-6
        if not np.any(active_mask):
            continue
        x = block[active_mask, :, 0]
        y = block[active_mask, :, 1]
        z = block[active_mask, :, 2]
        nx = (x * ca - y * sa) * scale
        ny = (x * sa + y * ca) * scale
        nz = z * scale
        block[active_mask, :, 0] = nx
        block[active_mask, :, 1] = ny
        block[active_mask, :, 2] = nz
        if noise_std > 0:
            noise = rng.normal(0.0, noise_std, size=block[active_mask].shape).astype(np.float32)
            noise[:, 0, :] = 0.0  # keep wrist centered at 0
            block[active_mask] += noise
        out[:, slot_off : slot_off + 63] = block.reshape(T, 63)

    return out


def build_conv1d_model(num_classes: int, lr: float = 1e-3, filters: Tuple[int, int] = (96, 128), dense_units: int = 96) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.InputLayer(input_shape=(SEQUENCE_LENGTH, TWO_HAND_DIM), name="input_seq"),
            tf.keras.layers.Conv1D(filters[0], kernel_size=5, padding="same", activation="relu", name="conv1d_1"),
            tf.keras.layers.MaxPooling1D(pool_size=2, name="maxpool_1"),
            tf.keras.layers.Dropout(0.25, name="dropout_1"),
            tf.keras.layers.Conv1D(filters[1], kernel_size=3, padding="same", activation="relu", name="conv1d_2"),
            tf.keras.layers.GlobalAveragePooling1D(name="gap_1"),
            tf.keras.layers.Dropout(0.35, name="dropout_2"),
            tf.keras.layers.Dense(dense_units, activation="relu", name="dense_1"),
            tf.keras.layers.Dropout(0.25, name="dropout_3"),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="dense_out"),
        ],
        name="signspeak_isl_dynamic_cnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def export_conv1d_sequential_to_tfjs(model: tf.keras.Model, export_dir: Path) -> Tuple[Path, Path]:
    """
    Exports a Keras Sequential 1D-CNN (Conv1D / MaxPooling1D / GlobalAveragePooling1D /
    Dropout / Dense) directly into TF.js 4.22.0 LayersModel format (`model.json` + `weights.bin`).
    """
    export_dir.mkdir(parents=True, exist_ok=True)
    tfjs_layers: List[Dict[str, Any]] = []
    weight_specs: List[Dict[str, Any]] = []
    weight_chunks: List[bytes] = []

    first_layer = True
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        cls_name = layer.__class__.__name__
        base_cfg: Dict[str, Any] = {"name": layer.name, "trainable": True, "dtype": "float32"}
        if first_layer:
            base_cfg["batch_input_shape"] = [None, SEQUENCE_LENGTH, TWO_HAND_DIM]
            first_layer = False

        if cls_name == "Conv1D":
            cfg = {
                **base_cfg,
                "filters": int(layer.filters),
                "kernel_size": [int(layer.kernel_size[0])],
                "strides": [int(layer.strides[0])],
                "padding": str(layer.padding),
                "data_format": "channels_last",
                "dilation_rate": [int(layer.dilation_rate[0])],
                "activation": layer.activation.__name__,
                "use_bias": bool(layer.use_bias),
                "kernel_initializer": {"class_name": "GlorotUniform", "config": {"seed": None}},
                "bias_initializer": {"class_name": "Zeros", "config": {}},
                "kernel_regularizer": None,
                "bias_regularizer": None,
                "activity_regularizer": None,
                "kernel_constraint": None,
                "bias_constraint": None,
            }
            tfjs_layers.append({"class_name": "Conv1D", "config": cfg})
            w_vals = layer.get_weights()
            kernel = np.asarray(w_vals[0], dtype=np.float32)
            weight_specs.append({"name": f"{layer.name}/kernel", "shape": list(kernel.shape), "dtype": "float32"})
            weight_chunks.append(kernel.tobytes(order="C"))
            if layer.use_bias:
                bias = np.asarray(w_vals[1], dtype=np.float32)
                weight_specs.append({"name": f"{layer.name}/bias", "shape": list(bias.shape), "dtype": "float32"})
                weight_chunks.append(bias.tobytes(order="C"))
        elif cls_name == "MaxPooling1D":
            cfg = {
                **base_cfg,
                "pool_size": [int(layer.pool_size[0])],
                "strides": [int(layer.strides[0])],
                "padding": str(layer.padding),
                "data_format": "channels_last",
            }
            tfjs_layers.append({"class_name": "MaxPooling1D", "config": cfg})
        elif cls_name == "GlobalAveragePooling1D":
            cfg = {**base_cfg, "data_format": "channels_last"}
            tfjs_layers.append({"class_name": "GlobalAveragePooling1D", "config": cfg})
        elif cls_name == "Dropout":
            cfg = {**base_cfg, "rate": float(layer.rate), "noise_shape": None, "seed": None}
            tfjs_layers.append({"class_name": "Dropout", "config": cfg})
        elif cls_name == "Dense":
            cfg = {
                **base_cfg,
                "units": int(layer.units),
                "activation": layer.activation.__name__,
                "use_bias": bool(layer.use_bias),
                "kernel_initializer": {"class_name": "GlorotUniform", "config": {"seed": None}},
                "bias_initializer": {"class_name": "Zeros", "config": {}},
                "kernel_regularizer": None,
                "bias_regularizer": None,
                "activity_regularizer": None,
                "kernel_constraint": None,
                "bias_constraint": None,
            }
            tfjs_layers.append({"class_name": "Dense", "config": cfg})
            w_vals = layer.get_weights()
            kernel = np.asarray(w_vals[0], dtype=np.float32)
            weight_specs.append({"name": f"{layer.name}/kernel", "shape": list(kernel.shape), "dtype": "float32"})
            weight_chunks.append(kernel.tobytes(order="C"))
            if layer.use_bias:
                bias = np.asarray(w_vals[1], dtype=np.float32)
                weight_specs.append({"name": f"{layer.name}/bias", "shape": list(bias.shape), "dtype": "float32"})
                weight_chunks.append(bias.tobytes(order="C"))
        else:
            raise ValueError(f"Unsupported layer for TF.js export: {cls_name}")

    weights_path = export_dir / "weights.bin"
    weights_path.write_bytes(b"".join(weight_chunks))

    model_json = {
        "format": "layers-model",
        "generatedBy": "SignSpeak Python Pipeline (Keras -> TF.js 4.22.0)",
        "convertedBy": "signspeak_train_isl_dynamic",
        "modelTopology": {
            "keras_version": "2.15.0",
            "backend": "tensorflow",
            "model_config": {
                "class_name": "Sequential",
                "config": {
                    "name": model.name,
                    "layers": tfjs_layers,
                },
            },
        },
        "weightsManifest": [
            {
                "paths": ["weights.bin"],
                "weights": weight_specs,
            }
        ],
    }
    model_json_path = export_dir / "model.json"
    model_json_path.write_text(json.dumps(model_json, indent=2), encoding="utf-8")
    return model_json_path, weights_path


def evaluate_predictions(y_true_idx: np.ndarray, probs: np.ndarray, labels: List[str]) -> Dict[str, Any]:
    pred_idx = np.argmax(probs, axis=1)
    top3_idx = np.argsort(probs, axis=1)[:, -3:]
    overall = float(np.mean(pred_idx == y_true_idx))
    top3_acc = float(np.mean([y_true_idx[i] in top3_idx[i] for i in range(len(y_true_idx))]))

    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for yt, yp in zip(y_true_idx, pred_idx):
        cm[int(yt), int(yp)] += 1

    per_class: Dict[str, float] = {}
    for i, lbl in enumerate(labels):
        tot = int(cm[i].sum())
        per_class[lbl] = round(float(cm[i, i] / tot), 4) if tot > 0 else 0.0

    confusions = []
    for i, lt in enumerate(labels):
        tot = int(cm[i].sum())
        if tot == 0:
            continue
        for j, lp in enumerate(labels):
            if i != j and cm[i, j] > 0:
                confusions.append(
                    {
                        "trueLabel": lt,
                        "predictedLabel": lp,
                        "count": int(cm[i, j]),
                        "trueClassTotal": tot,
                        "rate": round(float(cm[i, j] / tot), 4),
                    }
                )
    confusions.sort(key=lambda c: (-c["count"], -c["rate"]))

    return {
        "overallAccuracy": round(overall, 4),
        "top3Accuracy": round(top3_acc, 4),
        "perClassAccuracy": per_class,
        "confusionMatrix": cm.tolist(),
        "worstConfusions": confusions[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export SignSpeak ISL dynamic 30-frame word model (INCLUDE-50).")
    parser.add_argument("--input", required=True, help="Path to include50_raw_hands.npz")
    parser.add_argument("--export-dir", default="public/models/isl-dynamic-v2", help="TF.js export directory")
    parser.add_argument("--model-version", default="2.0.0", help="Model version string")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed")
    parser.add_argument("--aug-copies", type=int, default=6, help="Augmented training copies per clip")
    parser.add_argument("--epochs", type=int, default=80, help="Max training epochs")
    parser.add_argument("--report-json", default="", help="Optional validation/test JSON report path")
    args = parser.parse_args()

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    X, y, splits, per_class_det, dropped_classes = load_include50_sequences(
        Path(args.input), min_samples_per_class=MIN_DYNAMIC_SAMPLES_PER_CLASS
    )
    labels = sorted(set(y.tolist()))
    label_to_idx = {l: i for i, l in enumerate(labels)}
    y_idx = np.array([label_to_idx[l] for l in y], dtype=np.int32)

    train_mask = splits == "train"
    val_mask = splits == "val"
    test_mask = splits == "test"

    X_train_raw, y_train_raw = X[train_mask], y_idx[train_mask]
    X_val, y_val = X[val_mask], y_idx[val_mask]
    X_test, y_test = X[test_mask], y_idx[test_mask]

    print(
        f"Loaded INCLUDE-50 30-frame dataset: classes={len(labels)}, "
        f"train={len(X_train_raw)}, val={len(X_val)}, test={len(X_test)} | "
        f"dropped(<{MIN_DYNAMIC_SAMPLES_PER_CLASS})={dropped_classes}"
    )
    print("ISL mirroring policy: horizontal_mirror=False (disabled for two-hand ISL signs)")

    # Build augmented training set ONLY (never augment val/test)
    rng = np.random.default_rng(args.seed)
    aug_X = [X_train_raw]
    aug_y = [y_train_raw]
    for _ in range(args.aug_copies):
        copies = np.stack([augment_dynamic_sequence(s, rng) for s in X_train_raw], axis=0)
        aug_X.append(copies)
        aug_y.append(y_train_raw)
    X_train_aug = np.concatenate(aug_X, axis=0)
    y_train_aug = np.concatenate(aug_y, axis=0)
    perm = rng.permutation(len(X_train_aug))
    X_train_aug = X_train_aug[perm]
    y_train_aug = y_train_aug[perm]

    # Small validation-only candidate sweep (2 compact 1D-CNN widths; test split UNTOUCHED!)
    candidates = [
        {"name": "cnn1d-96-128", "filters": (96, 128), "dense": 96, "lr": 1e-3},
        {"name": "cnn1d-128-160", "filters": (128, 160), "dense": 128, "lr": 8e-4},
    ]

    best_model = None
    best_cfg = None
    best_val_acc = -1.0
    best_val_loss = 1e9
    best_val_eval: Dict[str, Any] = {}
    val_summary: Dict[str, Any] = {}

    for i, cfg in enumerate(candidates):
        tf.keras.backend.clear_session()
        tf.random.set_seed(args.seed + i)
        np.random.seed(args.seed + i)
        model = build_conv1d_model(
            len(labels),
            lr=cfg["lr"],
            filters=cfg["filters"],
            dense_units=cfg["dense"],
        )
        cb = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
        ]
        model.fit(
            X_train_aug,
            y_train_aug,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=32,
            verbose=0,
            callbacks=cb,
        )
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
        val_probs = model.predict(X_val, verbose=0)
        val_eval = evaluate_predictions(y_val, val_probs, labels)
        val_summary[cfg["name"]] = {
            "valAccuracy": round(float(val_acc), 4),
            "valTop3Accuracy": val_eval["top3Accuracy"],
            "valLoss": round(float(val_loss), 4),
            "worstConfusions": val_eval["worstConfusions"][:10],
        }
        print(
            f"  [val] {cfg['name']:15s} | val_acc={val_acc*100:5.2f}% | "
            f"val_top3={val_eval['top3Accuracy']*100:5.2f}% | val_loss={val_loss:.4f}"
        )
        if (val_acc > best_val_acc + 1e-4) or (abs(val_acc - best_val_acc) <= 1e-4 and val_loss < best_val_loss):
            best_val_acc = float(val_acc)
            best_val_loss = float(val_loss)
            best_model = model
            best_cfg = cfg
            best_val_eval = val_eval

    assert best_model is not None and best_cfg is not None
    print(f"Selected best dynamic model on validation ONLY: {best_cfg['name']} (val_acc={best_val_acc*100:.2f}%)")

    # Touch published INCLUDE-50 test split ONCE at the very end!
    test_probs = best_model.predict(X_test, verbose=0)
    test_eval = evaluate_predictions(y_test, test_probs, labels)
    print(
        f"\n=== Final Published INCLUDE-50 Test Evaluation (Touched Once; heldOutBySigner=False) ===\n"
        f"Top-1 Accuracy: {test_eval['overallAccuracy']*100:.2f}% | "
        f"Top-3 Accuracy: {test_eval['top3Accuracy']*100:.2f}% ({len(X_test)} test clips across {len(labels)} ISL words)"
    )
    print("Worst 8 Test Confusions:")
    for c in test_eval["worstConfusions"][:8]:
        print(f"  {c['trueLabel']} -> {c['predictedLabel']}: {c['count']}/{c['trueClassTotal']} ({c['rate']*100:.1f}%)")

    # Export TF.js LayersModel + metadata.json + evaluation.json
    export_dir = Path(args.export_dir)
    model_json_path, weights_path = export_conv1d_sequential_to_tfjs(best_model, export_dir)
    content_hash = compute_tfjs_model_content_hash(export_dir)

    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dataset_source_str = (
        "https://zenodo.org/records/4010759 ; https://github.com/AI4Bharat/INCLUDE ; "
        "MediaPipe extraction: https://huggingface.co/datasets/danielelvs/include50_mediapipe"
    )
    aspect_handling_note = (
        "Trained on uncorrected 16:9 (1920x1080) INCLUDE-50 MediaPipe hand landmarks. "
        "At runtime, SignSpeak converts live landmarks from any camera shape (1:1, 4:3, 16:9, 9:16) "
        "into isotropic 1:1 coordinates and re-expresses them in 16:9 via src/config/modelInputAspect.json."
    )
    metadata = {
        "schemaVersion": "signspeak-bundled-model-v1",
        "version": args.model_version,
        "language": "ISL",
        "mode": "dynamic",
        "modelVersion": args.model_version,
        "contentHash": content_hash,
        "modelContentHash": content_hash,
        "featureSetVersion": "landmarks-v1",
        "inputDim": TWO_HAND_DIM,
        "sequenceLength": SEQUENCE_LENGTH,
        "labels": labels,
        "excludedDynamicLabels": [],
        "architecture": best_cfg["name"],
        "experimental": True,
        "trainedOn": "real-dataset",
        "dataLimitationLabel": "small-public-dataset",
        "randomSeed": args.seed,
        "trainedAt": now_iso,
        "createdAt": now_iso,
        "datasetName": "INCLUDE-50 (AI4Bharat ISL Word Dataset, Zenodo 4010759)",
        "datasetVersion": "Zenodo-4010759-INCLUDE-50",
        "datasetLicense": "CC-BY-4.0",
        "datasetSource": dataset_source_str,
        "documentedSigners": 7,
        "heldOutBySigner": False,
        "trainingFrameAspectRatio": round(16.0 / 9.0, 6),
        "aspectRatioLabel": "16:9",
        "aspectHandling": aspect_handling_note,
        "notes": "Trained on a small public dataset; accuracy on other people and phones is unverified. Published INCLUDE-50 splits are not signer-held-out.",
    }
    (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    warnings = [
        "Published INCLUDE-50 train/val/test splits do not include per-clip signer IDs and share signers across splits (7 senior student signers recorded at St. Louis School for the Deaf, Chennai). Marked heldOutBySigner=false; SignSpeak UI displays 'Not independently evaluated'.",
        f"Trained on a small public dataset ({len(X)} clips across {len(labels)} ISL words, 7 signers); accuracy on unseen people, lighting, regional ISL dialects, and phone cameras is unverified.",
        "Hand-landmark-only recognition (30-frame 126-dim two-hand coordinates). Facial expressions, non-manual markers, and upper-body grammar are not modeled.",
        "Horizontal mirroring augmentation was disabled (horizontal_mirror=false) to preserve two-hand ISL asymmetry.",
        "Source MediaPipe landmarks were extracted from uncorrected 16:9 (1920x1080) videos; live inference re-expresses camera landmarks into 16:9 via src/config/modelInputAspect.json.",
    ]

    evaluation = {
        "schemaVersion": "signspeak-evaluation-v1",
        "modelVersion": args.model_version,
        "modelContentHash": content_hash,
        "featureSetVersion": "landmarks-v1",
        "mode": "dynamic",
        "language": "ISL",
        "sequenceLength": SEQUENCE_LENGTH,
        "testSetPreviouslyInspected": False,
        "dataLimitationLabel": "small-public-dataset",
        "aspectHandling": {
            "trainingFrameAspectRatio": 16.0 / 9.0,
            "aspectRatioLabel": "16:9",
            "strategy": "reproject-to-training-aspect",
            "description": aspect_handling_note,
        },
        "dataset": {
            "name": "INCLUDE-50 (AI4Bharat Indian Sign Language Word Dataset)",
            "version": "Zenodo-4010759-INCLUDE-50",
            "license": "CC-BY-4.0",
            "source": dataset_source_str,
            "isSynthetic": False,
            "documentedSigners": 7,
        },
        "splits": {
            "trainSigners": 0,
            "valSigners": 0,
            "testSigners": 0,
            "trainSamples": int(len(X_train_raw)),
            "valSamples": int(len(X_val)),
            "testSamples": int(len(X_test)),
        },
        "heldOutBySigner": False,
        "splitMethod": "include50-published-split-not-signer-held-out",
        "randomSeed": args.seed,
        "evaluatedAt": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "labels": labels,
        "overallTestAccuracy": test_eval["overallAccuracy"],
        "overallTestTop3Accuracy": test_eval["top3Accuracy"],
        "validationAccuracy": round(best_val_acc, 4),
        "validationTop3Accuracy": best_val_eval["top3Accuracy"],
        "perClassAccuracy": test_eval["perClassAccuracy"],
        "confusionMatrix": test_eval["confusionMatrix"],
        "perClassDetectionRate": per_class_det,
        "warnings": warnings,
    }
    (export_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    # Save 3 reference test vectors + Keras predictions for Node @tensorflow/tfjs parity verification
    parity = {
        "samples": X_test[:3].tolist(),
        "kerasProbs": test_probs[:3].tolist(),
    }
    parity_path = Path("/tmp/signspeak_work/isl_dynamic_parity.json")
    parity_path.parent.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(json.dumps(parity), encoding="utf-8")

    if args.report_json:
        Path(args.report_json).write_text(
            json.dumps(
                {
                    "selectedModel": best_cfg,
                    "validation": val_summary,
                    "validationBestWorstConfusions": best_val_eval["worstConfusions"],
                    "test": test_eval,
                    "contentHash": content_hash,
                    "weightsBytes": weights_path.stat().st_size,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"\nExported ISL dynamic TF.js model -> {export_dir} ({weights_path.stat().st_size/1024:.1f} KB weights.bin)")
    print(f"SHA-256 contentHash: {content_hash}")


if __name__ == "__main__":
    main()
