"""
SignSpeak — Shared Provenance, Mirroring, 3-Way Splitting & Threshold Utilities
===============================================================================
Pure Python utilities (stdlib only, no TensorFlow/OpenCV required at import time)
used by extract_asl_dataset.py, train_asl_static.py, train_and_export.py, and
test_pipeline.py so every Stage 3 guarantee is unit-tested and consistent with TypeScript.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

LANDMARK_COUNT = 21
SINGLE_HAND_DIM = LANDMARK_COUNT * 3  # 63
TWO_HAND_DIM = SINGLE_HAND_DIM * 2  # 126
HAND_GEOM_DIM = 19
TWO_HAND_GEOM_DIM = HAND_GEOM_DIM * 2  # 38
TWO_HAND_ENGINEERED_DIM = TWO_HAND_DIM + TWO_HAND_GEOM_DIM  # 164
FEATURE_SET_LANDMARKS_V1 = "landmarks-v1"
FEATURE_SET_GEOM_V1 = "geom-v1"
SIGNED_LATERAL_GEOM_INDICES: Tuple[int, ...] = (1, 2, 9)
HAND_GEOM_FEATURE_NAMES: Tuple[str, ...] = (
    "handPresence",
    "indexMiddleTipLateral",
    "indexMiddlePipLateral",
    "indexMiddleTipDist",
    "indexMiddleCrossingOrder",
    "indexMiddleKnuckleOrder",
    "thumbIndexTipDist",
    "thumbMiddleTipDist",
    "cOApertureRatio",
    "thumbBaseLateral",
    "thumbBaseKnuckleOrder",
    "thumbBaseAxial",
    "thumbVsTipsAxial",
    "thumbVsTipsDepthZ",
    "curlThumb",
    "curlIndex",
    "curlMiddle",
    "curlRing",
    "curlPinky",
)
MIN_DYNAMIC_SAMPLES_PER_CLASS = 10


def correct_landmarks_for_aspect_ratio(
    landmarks: Sequence[Dict[str, float]],
    frame_aspect_ratio: float = 1.0,
) -> List[Dict[str, float]]:
    """
    Converts MediaPipe normalized landmarks (where x and z are normalized by frame width,
    and y is normalized by frame height) into isotropic square-frame units before
    wrist-centering and palm-scaling. Matches src/ml/normalization.ts within 1e-5.
    """
    if (
        not math.isfinite(frame_aspect_ratio)
        or frame_aspect_ratio <= 0.0
        or abs(frame_aspect_ratio - 1.0) < 1e-4
    ):
        return [
            {"x": float(lm["x"]), "y": float(lm["y"]), "z": float(lm["z"])}
            for lm in landmarks
        ]
    y_scale = 1.0 / float(frame_aspect_ratio)
    return [
        {"x": float(lm["x"]), "y": float(lm["y"]) * y_scale, "z": float(lm["z"])}
        for lm in landmarks
    ]


def adapt_landmarks_to_target_aspect_ratio(
    landmarks: Sequence[Dict[str, float]],
    live_frame_aspect_ratio: float = 1.0,
    target_training_aspect_ratio: float = 1.0,
) -> List[Dict[str, float]]:
    """
    Converts landmarks from live_frame_aspect_ratio to isotropic 1:1 and optionally into
    target_training_aspect_ratio. Matches src/ml/normalization.ts within 1e-5.
    """
    isotropic = correct_landmarks_for_aspect_ratio(landmarks, live_frame_aspect_ratio)
    if (
        not math.isfinite(target_training_aspect_ratio)
        or target_training_aspect_ratio <= 0.0
        or abs(target_training_aspect_ratio - 1.0) < 1e-4
    ):
        return isotropic
    scale_y = float(target_training_aspect_ratio)
    return [
        {"x": lm["x"], "y": lm["y"] * scale_y, "z": lm["z"]}
        for lm in isotropic
    ]


def compute_hand_scale(landmarks: Sequence[Dict[str, float]]) -> float:
    if len(landmarks) < LANDMARK_COUNT:
        return 1.0
    wrist = landmarks[0]
    mid_mcp = landmarks[9]
    palm_len = math.dist(
        (wrist["x"], wrist["y"], wrist["z"]),
        (mid_mcp["x"], mid_mcp["y"], mid_mcp["z"]),
    )
    max_dist = max(
        math.dist(
            (wrist["x"], wrist["y"], wrist["z"]),
            (lm["x"], lm["y"], lm["z"]),
        )
        for lm in landmarks[1:LANDMARK_COUNT]
    )
    scale = palm_len if palm_len > 1e-4 else max_dist
    return scale if scale > 1e-6 else 1.0


def normalize_hand_landmarks(
    landmarks: Sequence[Dict[str, float]],
    frame_aspect_ratio: float = 1.0,
    target_training_aspect_ratio: float = 1.0,
) -> List[float]:
    if len(landmarks) != LANDMARK_COUNT:
        return [0.0] * SINGLE_HAND_DIM
    adapted = adapt_landmarks_to_target_aspect_ratio(
        landmarks,
        frame_aspect_ratio,
        target_training_aspect_ratio,
    )
    wrist = adapted[0]
    scale = compute_hand_scale(adapted)
    out: List[float] = []
    for lm in adapted:
        out.extend([
            (lm["x"] - wrist["x"]) / scale,
            (lm["y"] - wrist["y"]) / scale,
            (lm["z"] - wrist["z"]) / scale,
        ])
    return out


def normalize_two_hand_frame(
    hands: Sequence[Sequence[Dict[str, float]]],
    frame_aspect_ratio: float = 1.0,
    target_training_aspect_ratio: float = 1.0,
) -> List[float]:
    out = [0.0] * TWO_HAND_DIM
    if not hands:
        return out
    ordered = sorted(hands[:2], key=lambda h: h[0]["x"]) if len(hands) >= 2 else [hands[0]]
    first = normalize_hand_landmarks(
        ordered[0],
        frame_aspect_ratio=frame_aspect_ratio,
        target_training_aspect_ratio=target_training_aspect_ratio,
    )
    out[0:SINGLE_HAND_DIM] = first
    if len(ordered) > 1:
        second = normalize_hand_landmarks(
            ordered[1],
            frame_aspect_ratio=frame_aspect_ratio,
            target_training_aspect_ratio=target_training_aspect_ratio,
        )
        out[SINGLE_HAND_DIM:TWO_HAND_DIM] = second
    return out


def _is_hand_block_active(vec: Sequence[float], offset: int) -> bool:
    for i in range(SINGLE_HAND_DIM):
        if abs(float(vec[offset + i])) > 1e-6:
            return True
    return False


def _mirror_single_hand_into(
    src: Sequence[float],
    src_offset: int,
    dst: List[float],
    dst_offset: int,
) -> None:
    for i in range(LANDMARK_COUNT):
        s_idx = src_offset + i * 3
        d_idx = dst_offset + i * 3
        if i == 0:
            # Wrist remains centered at [0, 0, 0]
            dst[d_idx] = 0.0
            dst[d_idx + 1] = 0.0
            dst[d_idx + 2] = 0.0
        else:
            dst[d_idx] = -float(src[s_idx])
            dst[d_idx + 1] = float(src[s_idx + 1])
            dst[d_idx + 2] = float(src[s_idx + 2])


def mirror_two_hand_feature_vector(
    vec: Sequence[float],
    *,
    language: str = "ASL",
    label: str = "",
    allow_isl_mirror_labels: Optional[Set[str]] = None,
) -> List[float]:
    """
    Horizontally mirrors a 126-feature normalized two-hand vector:
      - Negates x coordinates (x -> -x), keeping y, z, and wrist origin [0,0,0] intact.
      - When BOTH hand slots [0..62] and [63..125] are populated, SWAPS slot 0 and slot 1
        so left-to-right wrist ordering matches normalize_two_hand_frame on a mirrored frame.
      - When only 1 hand is populated in slot 0, mirrors x in slot 0 and keeps slot 1 zero-padded.
      - For ISL two-hand signs, mirroring is disabled by default unless `label` is explicitly
        listed in `allow_isl_mirror_labels`.
    """
    if len(vec) != TWO_HAND_DIM:
        raise ValueError(f"Expected {TWO_HAND_DIM}-dim vector, got {len(vec)}")

    if language.upper() == "ISL":
        allowed = allow_isl_mirror_labels or set()
        if label not in allowed:
            return [float(v) for v in vec]

    out = [0.0] * TWO_HAND_DIM
    hand0_active = _is_hand_block_active(vec, 0)
    hand1_active = _is_hand_block_active(vec, SINGLE_HAND_DIM)

    if hand0_active and hand1_active:
        _mirror_single_hand_into(vec, SINGLE_HAND_DIM, out, 0)
        _mirror_single_hand_into(vec, 0, out, SINGLE_HAND_DIM)
    elif hand0_active:
        _mirror_single_hand_into(vec, 0, out, 0)
    elif hand1_active:
        _mirror_single_hand_into(vec, SINGLE_HAND_DIM, out, 0)

    return out


def _dist3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm3(v: Tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _joint_angle_norm(
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
    c: Tuple[float, float, float],
) -> float:
    v1 = _sub3(a, b)
    v2 = _sub3(c, b)
    n1 = _norm3(v1)
    n2 = _norm3(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_v = max(-1.0, min(1.0, _dot3(v1, v2) / (n1 * n2)))
    return math.acos(cos_v) / math.pi


def extract_single_hand_geometry(vec: Sequence[float], offset: int) -> List[float]:
    """
    Computes 19 deterministic hand-geometry features (geom-v1) for one hand block
    in the wrist-centered, palm-scaled frame. Must match src/ml/normalization.ts within 1e-5.
    Missing hand slots return 19 zeros (handPresence = 0.0).
    """
    if not _is_hand_block_active(vec, offset):
        return [0.0] * HAND_GEOM_DIM

    lm: List[Tuple[float, float, float]] = [
        (float(vec[offset + i * 3]), float(vec[offset + i * 3 + 1]), float(vec[offset + i * 3 + 2]))
        for i in range(LANDMARK_COUNT)
    ]

    palm_vec = _sub3(lm[9], lm[0])
    palm_size = _norm3(palm_vec)
    if palm_size < 1e-6:
        palm_size = 1.0
        u = (0.0, -1.0, 0.0)
    else:
        u = (palm_vec[0] / palm_size, palm_vec[1] / palm_size, palm_vec[2] / palm_size)

    u_xy = math.hypot(u[0], u[1])
    if u_xy > 1e-6:
        l_img = (-u[1] / u_xy, u[0] / u_xy, 0.0)
    else:
        l_img = (1.0, 0.0, 0.0)

    raw_k = _sub3(lm[5], lm[17])
    k_dot_u = _dot3(raw_k, u)
    proj_k = (raw_k[0] - k_dot_u * u[0], raw_k[1] - k_dot_u * u[1], raw_k[2] - k_dot_u * u[2])
    k_norm = _norm3(proj_k)
    if k_norm > 1e-6:
        k_axis = (proj_k[0] / k_norm, proj_k[1] / k_norm, proj_k[2] / k_norm)
    else:
        k_axis = (0.0, 0.0, 0.0)

    # R vs U features
    tip_diff = _sub3(lm[8], lm[12])
    pip_diff = _sub3(lm[6], lm[10])
    tip_lat_raw = _dot3(tip_diff, l_img)
    pip_lat_raw = _dot3(pip_diff, l_img)
    index_middle_tip_lateral = tip_lat_raw / palm_size
    index_middle_pip_lateral = pip_lat_raw / palm_size
    index_middle_tip_dist = _dist3(lm[8], lm[12]) / palm_size
    if abs(pip_lat_raw) < 1e-6:
        index_middle_crossing_order = 0.0
    else:
        pip_sign = 1.0 if pip_lat_raw > 0.0 else -1.0
        index_middle_crossing_order = (pip_sign * tip_lat_raw) / palm_size
    index_middle_knuckle_order = _dot3(tip_diff, k_axis) / palm_size

    # C vs O features
    thumb_index_dist = _dist3(lm[4], lm[8])
    thumb_middle_dist = _dist3(lm[4], lm[12])
    thumb_index_tip_dist = thumb_index_dist / palm_size
    thumb_middle_tip_dist = thumb_middle_dist / palm_size
    c_o_aperture_ratio = (0.5 * (thumb_index_dist + thumb_middle_dist)) / palm_size

    # E vs M features (thumb vs index/middle/ring bases & curled fingertips + finger curl angles)
    mcp_center = (
        (lm[5][0] + lm[9][0] + lm[13][0]) / 3.0,
        (lm[5][1] + lm[9][1] + lm[13][1]) / 3.0,
        (lm[5][2] + lm[9][2] + lm[13][2]) / 3.0,
    )
    tips_imr = (
        (lm[8][0] + lm[12][0] + lm[16][0]) / 3.0,
        (lm[8][1] + lm[12][1] + lm[16][1]) / 3.0,
        (lm[8][2] + lm[12][2] + lm[16][2]) / 3.0,
    )
    thumb_rel_mcp = _sub3(lm[4], mcp_center)
    thumb_rel_tips = _sub3(lm[4], tips_imr)

    thumb_base_lateral = _dot3(thumb_rel_mcp, l_img) / palm_size
    thumb_base_knuckle_order = _dot3(thumb_rel_mcp, k_axis) / palm_size
    thumb_base_axial = _dot3(thumb_rel_mcp, u) / palm_size
    thumb_vs_tips_axial = _dot3(thumb_rel_tips, u) / palm_size
    thumb_vs_tips_depth_z = thumb_rel_tips[2] / palm_size

    curl_thumb = _joint_angle_norm(lm[1], lm[2], lm[4])
    curl_index = 0.5 * (_joint_angle_norm(lm[5], lm[6], lm[7]) + _joint_angle_norm(lm[6], lm[7], lm[8]))
    curl_middle = 0.5 * (_joint_angle_norm(lm[9], lm[10], lm[11]) + _joint_angle_norm(lm[10], lm[11], lm[12]))
    curl_ring = 0.5 * (_joint_angle_norm(lm[13], lm[14], lm[15]) + _joint_angle_norm(lm[14], lm[15], lm[16]))
    curl_pinky = 0.5 * (_joint_angle_norm(lm[17], lm[18], lm[19]) + _joint_angle_norm(lm[18], lm[19], lm[20]))

    return [
        1.0,
        index_middle_tip_lateral,
        index_middle_pip_lateral,
        index_middle_tip_dist,
        index_middle_crossing_order,
        index_middle_knuckle_order,
        thumb_index_tip_dist,
        thumb_middle_tip_dist,
        c_o_aperture_ratio,
        thumb_base_lateral,
        thumb_base_knuckle_order,
        thumb_base_axial,
        thumb_vs_tips_axial,
        thumb_vs_tips_depth_z,
        curl_thumb,
        curl_index,
        curl_middle,
        curl_ring,
        curl_pinky,
    ]


def extract_engineered_hand_features(vec126: Sequence[float]) -> List[float]:
    """Extracts the 38-element geom-v1 engineered feature vector (19 per hand slot)."""
    if len(vec126) != TWO_HAND_DIM:
        raise ValueError(f"Expected {TWO_HAND_DIM}-dim vector, got {len(vec126)}")
    return extract_single_hand_geometry(vec126, 0) + extract_single_hand_geometry(vec126, SINGLE_HAND_DIM)


def append_engineered_hand_features(vec126: Sequence[float]) -> List[float]:
    """Returns the 164-element geom-v1 vector: 126 normalized landmarks + 38 geometry features."""
    if len(vec126) != TWO_HAND_DIM:
        raise ValueError(f"Expected {TWO_HAND_DIM}-dim vector, got {len(vec126)}")
    return [float(v) for v in vec126] + extract_engineered_hand_features(vec126)


def _mirror_geom_block(block: Sequence[float]) -> List[float]:
    out = [float(v) for v in block]
    for idx in SIGNED_LATERAL_GEOM_INDICES:
        if out[idx] != 0.0:
            out[idx] = -out[idx]
    return out


def mirror_engineered_feature_vector(
    vec164: Sequence[float],
    *,
    language: str = "ASL",
    label: str = "",
    allow_isl_mirror_labels: Optional[Set[str]] = None,
) -> List[float]:
    """
    Horizontally mirrors a 164-feature geom-v1 vector consistently:
      - Mirrors the 126-dim landmark block (negating x and swapping hand slots if 2 hands active).
      - Swaps the two 19-dim geometry blocks if 2 hands active and flips sign of signed lateral features.
      - Identical (within 1e-6) to append_engineered_hand_features(mirror_two_hand_feature_vector(vec126)).
    """
    if len(vec164) != TWO_HAND_ENGINEERED_DIM:
        raise ValueError(f"Expected {TWO_HAND_ENGINEERED_DIM}-dim vector, got {len(vec164)}")

    if language.upper() == "ISL":
        allowed = allow_isl_mirror_labels or set()
        if label not in allowed:
            return [float(v) for v in vec164]

    lm_part = vec164[:TWO_HAND_DIM]
    geom0 = vec164[TWO_HAND_DIM : TWO_HAND_DIM + HAND_GEOM_DIM]
    geom1 = vec164[TWO_HAND_DIM + HAND_GEOM_DIM : TWO_HAND_ENGINEERED_DIM]

    mirrored_lm = mirror_two_hand_feature_vector(
        lm_part,
        language=language,
        label=label,
        allow_isl_mirror_labels=allow_isl_mirror_labels,
    )

    hand0_active = _is_hand_block_active(lm_part, 0)
    hand1_active = _is_hand_block_active(lm_part, SINGLE_HAND_DIM)

    if hand0_active and hand1_active:
        mirrored_geom = _mirror_geom_block(geom1) + _mirror_geom_block(geom0)
    elif hand0_active:
        mirrored_geom = _mirror_geom_block(geom0) + [0.0] * HAND_GEOM_DIM
    elif hand1_active:
        mirrored_geom = _mirror_geom_block(geom1) + [0.0] * HAND_GEOM_DIM
    else:
        mirrored_geom = [0.0] * TWO_HAND_GEOM_DIM

    return mirrored_lm + mirrored_geom


def compute_tfjs_model_content_hash(model_dir: Path) -> str:
    """
    Computes the SHA-256 hex digest of `model.json` raw bytes followed by all weight shard
    files listed in `weightsManifest` in order. Matches src/ml/tfjsTrainer.ts byte-for-byte.
    """
    model_json_path = model_dir / "model.json"
    if not model_json_path.exists():
        raise FileNotFoundError(f"model.json not found in {model_dir}")

    model_json_bytes = model_json_path.read_bytes()
    parsed = json.loads(model_json_bytes.decode("utf-8"))

    hasher = hashlib.sha256()
    hasher.update(model_json_bytes)

    for group in parsed.get("weightsManifest", []):
        for rel_path in group.get("paths", []):
            shard_path = model_dir / rel_path
            if not shard_path.exists():
                raise FileNotFoundError(f"Weight shard missing: {shard_path}")
            hasher.update(shard_path.read_bytes())

    return hasher.hexdigest()


def check_dynamic_samples_threshold(
    labels: Sequence[str],
    min_per_class: int = MIN_DYNAMIC_SAMPLES_PER_CLASS,
) -> Tuple[bool, Dict[str, int], Dict[str, int], Optional[str]]:
    """
    Checks whether every class in a dynamic (30-frame) dataset meets `min_per_class`.
    Returns (eligible, counts, deficits, error_message).
    """
    counts = dict(sorted(Counter(labels).items()))
    if len(counts) < 2:
        return (
            False,
            counts,
            {k: max(0, min_per_class - v) for k, v in counts.items() if v < min_per_class},
            f"Dynamic model export refused: need at least 2 distinct classes with >= {min_per_class} 30-frame clips each.",
        )

    deficits = {lbl: min_per_class - cnt for lbl, cnt in counts.items() if cnt < min_per_class}
    if deficits:
        details = ", ".join(f"{lbl} ({counts[lbl]}/{min_per_class})" for lbl in sorted(deficits))
        return (
            False,
            counts,
            deficits,
            f"Dynamic model export refused: classes below minimum {min_per_class} clips/class: {details}.",
        )

    return True, counts, {}, None


def _split_groups_three_way(
    groups: Sequence[str],
    val_split: float,
    test_split: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int], Set[str], Set[str], Set[str]]:
    """Disjointly assigns unique groups into train, val, and test sets."""
    unique_groups = sorted(set(groups))
    n_groups = len(unique_groups)
    if n_groups < 3:
        raise ValueError(f"Need at least 3 distinct groups for 3-way group split, got {n_groups}")

    rng = random.Random(seed)
    shuffled = list(unique_groups)
    rng.shuffle(shuffled)

    n_test = max(1, int(round(n_groups * test_split)))
    n_val = max(1, int(round(n_groups * val_split)))
    while n_test + n_val >= n_groups:
        if n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break

    test_groups = set(shuffled[:n_test])
    val_groups = set(shuffled[n_test : n_test + n_val])
    train_groups = set(shuffled[n_test + n_val :])

    assert train_groups and val_groups and test_groups
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)

    train_idx = [i for i, g in enumerate(groups) if g in train_groups]
    val_idx = [i for i, g in enumerate(groups) if g in val_groups]
    test_idx = [i for i, g in enumerate(groups) if g in test_groups]
    return train_idx, val_idx, test_idx, train_groups, val_groups, test_groups


def _stratified_sample_three_way(
    labels: Sequence[str],
    val_split: float,
    test_split: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Deterministic stratified 3-way split when signer/session groups are unavailable."""
    rng = random.Random(seed)
    by_label: Dict[str, List[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        by_label[lbl].append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for lbl in sorted(by_label):
        idxs = list(by_label[lbl])
        rng.shuffle(idxs)
        n = len(idxs)
        if n < 3:
            train_idx.extend(idxs)
            continue
        n_test = max(1, int(round(n * test_split)))
        n_val = max(1, int(round(n * val_split)))
        while n_test + n_val >= n:
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        test_idx.extend(idxs[:n_test])
        val_idx.extend(idxs[n_test : n_test + n_val])
        train_idx.extend(idxs[n_test + n_val :])

    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def three_way_split_indices(
    labels: Sequence[str],
    signer_ids: Sequence[str],
    session_ids: Optional[Sequence[str]] = None,
    *,
    origin: str = "external",
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Produces a strict 3-way train / validation / test split with honest provenance:

    1. Teach-tab single-signer exports (`origin == 'teach-tab-single-signer'`):
       - NEVER splits burst samples randomly across splits; splits strictly by `session_id`.
       - NEVER sets `heldOutBySigner = True` (single-signer personal data cannot count as
         multi-signer evidence in evaluation.json).
    2. Multi-signer datasets with >= 3 distinct non-'unknown' signer IDs:
       - Splits signers disjointly across train / val / test.
       - Sets `heldOutBySigner = True` and `splitMethod = 'signer-held-out-3way'`.
       - Adds a warning if total real signers < 5.
    3. Datasets lacking >= 3 distinct real signer IDs:
       - Marks `heldOutBySigner = False` and `splitMethod = 'random-not-signer-held-out'`.
       - Adds an explicit warning so the UI shows 'Not independently evaluated'.
    """
    n = len(labels)
    if len(signer_ids) != n:
        raise ValueError("labels and signer_ids must have equal length")

    warnings: List[str] = []

    # Case 1: Single-signer Teach-tab export -> split strictly by session, NEVER heldOutBySigner
    if origin == "teach-tab-single-signer":
        sessions = [
            (s.strip() if s and s.strip() else "session-default")
            for s in (session_ids if session_ids is not None else ["session-default"] * n)
        ]
        unique_sessions = sorted(set(sessions))
        warnings.append(
            "Teach-tab exports are single-signer personal data; this evaluation cannot count as multi-signer evidence."
        )

        if len(unique_sessions) < 3:
            raise ValueError(
                f"Teach-tab single-signer split refused: burst captures cannot be split by sample. "
                f"Found only {len(unique_sessions)} session(s); record at least 3 distinct sessions "
                f"(use 'New Session' in the Teach tab) for session-held-out train/val/test splitting."
            )

        tr_i, va_i, te_i, tr_g, va_g, te_g = _split_groups_three_way(
            sessions, val_split=val_split, test_split=test_split, seed=seed
        )
        return {
            "train_idx": tr_i,
            "val_idx": va_i,
            "test_idx": te_i,
            "held_out_by_signer": False,
            "split_method": "session-held-out-single-signer",
            "splits": {
                "trainSigners": 1,
                "valSigners": 0,
                "testSigners": 0,
                "trainSamples": len(tr_i),
                "valSamples": len(va_i),
                "testSamples": len(te_i),
            },
            "session_splits": {
                "trainSessions": len(tr_g),
                "valSessions": len(va_g),
                "testSessions": len(te_g),
            },
            "warnings": warnings,
        }

    # Case 2: Multi-signer real dataset with >= 3 distinct known signers
    cleaned_signers = [s.strip() if s else "unknown" for s in signer_ids]
    known_signers = sorted({s for s in cleaned_signers if s.lower() != "unknown"})

    if len(known_signers) >= 3 and len(known_signers) == len(set(cleaned_signers)):
        tr_i, va_i, te_i, tr_g, va_g, te_g = _split_groups_three_way(
            cleaned_signers, val_split=val_split, test_split=test_split, seed=seed
        )
        if len(known_signers) < 5:
            warnings.append(
                f"Dataset has only {len(known_signers)} unique signers; small signer counts limit generalization to unseen users."
            )
        return {
            "train_idx": tr_i,
            "val_idx": va_i,
            "test_idx": te_i,
            "held_out_by_signer": True,
            "split_method": "signer-held-out-3way",
            "splits": {
                "trainSigners": len(tr_g),
                "valSigners": len(va_g),
                "testSigners": len(te_g),
                "trainSamples": len(tr_i),
                "valSamples": len(va_i),
                "testSamples": len(te_i),
            },
            "warnings": warnings,
        }

    # Case 3: Missing or insufficient signer IDs -> NOT signer-held-out
    tr_i, va_i, te_i = _stratified_sample_three_way(
        labels, val_split=val_split, test_split=test_split, seed=seed
    )
    warnings.append(
        f"Dataset has {len(known_signers)} known signer ID(s) (< 3 required for signer-held-out 3-way split). "
        "Marked heldOutBySigner=false; SignSpeak UI will show 'Not independently evaluated'."
    )
    return {
        "train_idx": tr_i,
        "val_idx": va_i,
        "test_idx": te_i,
        "held_out_by_signer": False,
        "split_method": "random-not-signer-held-out",
        "splits": {
            "trainSigners": len(known_signers),
            "valSigners": 0,
            "testSigners": 0,
            "trainSamples": len(tr_i),
            "valSamples": len(va_i),
            "testSamples": len(te_i),
        },
        "warnings": warnings,
    }


def analyze_detection_rate_warnings(
    per_class_detection_rate: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Flags low MediaPipe detection recall or large cross-class failure disparities."""
    warnings: List[str] = []
    if not per_class_detection_rate:
        return warnings

    low_classes = [
        f"{lbl} ({stats['rate'] * 100:.1f}%)"
        for lbl, stats in sorted(per_class_detection_rate.items())
        if stats.get("totalImages", 0) > 0 and stats.get("rate", 1.0) < 0.85
    ]
    if low_classes:
        warnings.append(
            "Low MediaPipe landmark-detection rate (<85%) on classes: "
            + ", ".join(low_classes)
            + ". Dropped detection failures are an accuracy finding."
        )

    rates = [
        float(stats["rate"])
        for stats in per_class_detection_rate.values()
        if stats.get("totalImages", 0) > 0
    ]
    if len(rates) >= 2 and (max(rates) - min(rates)) > 0.15:
        warnings.append(
            f"Large landmark-detection rate spread across classes ({min(rates) * 100:.1f}% to {max(rates) * 100:.1f}%). "
            "Check for biased failures on fist letters, lighting, or skin tones."
        )
    return warnings


ISL_SINGLE_HAND_LABELS: Set[str] = {"C", "THANK YOU", "YES", "NO"}


def analyze_two_hand_detection_warnings(
    per_class_detection_rate: Dict[str, Dict[str, Any]],
    single_hand_labels: Optional[Set[str]] = None,
    min_two_hand_rate: float = 0.70,
) -> List[str]:
    """
    For ISL two-hand datasets, flags classes that require two hands where MediaPipe
    only detects a single hand in a high fraction of images (overlapping hand occlusion).
    """
    warnings: List[str] = []
    if not per_class_detection_rate:
        return warnings

    one_hand_set = {lbl.upper() for lbl in (single_hand_labels if single_hand_labels is not None else ISL_SINGLE_HAND_LABELS)}
    low_two_hand: List[str] = []
    for lbl, stats in sorted(per_class_detection_rate.items()):
        if lbl.upper() in one_hand_set:
            continue
        detected = int(stats.get("detected", 0))
        if detected <= 0:
            continue
        two_hand_rate = stats.get("twoHandRate")
        if two_hand_rate is None:
            continue
        if float(two_hand_rate) < min_two_hand_rate:
            low_two_hand.append(f"{lbl} ({float(two_hand_rate) * 100:.1f}%)")

    if low_two_hand:
        warnings.append(
            f"Low two-hand MediaPipe detection rate (<{int(min_two_hand_rate * 100)}%) on two-hand ISL classes: "
            + ", ".join(low_two_hand)
            + ". Overlapping fingers can cause MediaPipe to drop the second hand."
        )
    return warnings


def build_evaluation_manifest(
    *,
    model_version: str,
    model_content_hash: str,
    dataset_name: str,
    dataset_version: str,
    dataset_license: str,
    dataset_source: str,
    is_synthetic: bool,
    splits: Dict[str, int],
    held_out_by_signer: bool,
    split_method: str,
    random_seed: int,
    evaluated_at: str,
    labels: Sequence[str],
    overall_test_accuracy: float,
    per_class_accuracy: Dict[str, float],
    confusion_matrix: List[List[int]],
    per_class_detection_rate: Dict[str, Dict[str, Any]],
    warnings: Iterable[str],
    feature_set_version: str = FEATURE_SET_LANDMARKS_V1,
    test_set_previously_inspected: bool = False,
) -> Dict[str, Any]:
    """Constructs a complete signspeak-evaluation-v1 provenance manifest."""
    dedup_warnings: List[str] = []
    for w in warnings:
        if w and w not in dedup_warnings:
            dedup_warnings.append(w)

    return {
        "schemaVersion": "signspeak-evaluation-v1",
        "modelVersion": model_version,
        "modelContentHash": model_content_hash,
        "featureSetVersion": feature_set_version,
        "testSetPreviouslyInspected": bool(test_set_previously_inspected),
        "dataset": {
            "name": dataset_name,
            "version": dataset_version,
            "license": dataset_license,
            "source": dataset_source,
            "isSynthetic": bool(is_synthetic),
        },
        "splits": {
            "trainSigners": int(splits["trainSigners"]),
            "valSigners": int(splits["valSigners"]),
            "testSigners": int(splits["testSigners"]),
            "trainSamples": int(splits["trainSamples"]),
            "valSamples": int(splits["valSamples"]),
            "testSamples": int(splits["testSamples"]),
        },
        "heldOutBySigner": bool(held_out_by_signer) and not bool(is_synthetic) and dataset_source != "teach-tab-single-signer",
        "splitMethod": split_method,
        "randomSeed": int(random_seed),
        "evaluatedAt": evaluated_at,
        "labels": list(labels),
        "overallTestAccuracy": round(float(overall_test_accuracy), 4),
        "perClassAccuracy": {k: round(float(v), 4) for k, v in per_class_accuracy.items()},
        "confusionMatrix": confusion_matrix,
        "perClassDetectionRate": per_class_detection_rate,
        "warnings": dedup_warnings,
    }
