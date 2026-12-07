"""
SignSpeak — Stage 5.2 Carry-Over: Fair ASL v3 vs v4 Dev-Signer CV Comparison
============================================================================
Re-runs ASL static v3 (no_pad training extraction) vs v4 (pad50_fallback training
extraction) on IDENTICAL 4-fold leave-one-dev-signer-out CV folds
(massey_hand2, massey_hand4, massey_hand5, danrasband), NEVER touching the
held-out test signers (massey_hand1, massey_hand3).

Evaluates BOTH v3 and v4 on TWO identical validation sets per fold:
  1. WITHOUT recovered frames (no_pad subset of each held-out dev signer)
  2. WITH recovered frames (full pad50_fallback set of each held-out dev signer)

Uses the exact same architecture, seed (42), augmentation, geom-v1 164 features,
and train-only MIT sid220 pool as train_asl_static.py. Does NOT modify any
shipped model files.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from collect_data import normalize_two_hand_frame
from extract_asl_dataset import (
    _create_hand_detector,
    _detect_hands_in_rgb,
    pad_image_for_retry,
)
from pipeline_utils import FEATURE_SET_GEOM_V1
from train_asl_static import (
    evaluate_predictions,
    featurize_matrix,
    load_sid220_train_only_landmarks,
    train_single_candidate,
)

STATIC_ASL_LABELS: List[str] = [
    c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"
]
DEV_SIGNERS: List[str] = ["danrasband", "massey_hand2", "massey_hand4", "massey_hand5"]
TEST_SIGNERS_EXCLUDED = {"massey_hand1", "massey_hand3"}
CLOSED_FIST_LETTERS = {"A", "E", "M", "N", "O", "S", "T"}


def collect_dev_image_entries(
    massey_dir: Path,
    danrasband_dir: Path,
) -> List[Tuple[Path, str, str]]:
    """Collects (image_path, label, signer_id) strictly for the 4 dev signers."""
    entries: List[Tuple[Path, str, str]] = []
    allowed = set(STATIC_ASL_LABELS)

    # Massey top-level letter folders (skip nested asl_dataset duplicate)
    for letter_dir in sorted(massey_dir.iterdir()):
        if not letter_dir.is_dir():
            continue
        lbl = letter_dir.name.upper()
        if lbl not in allowed:
            continue
        for img_path in sorted(letter_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            hand_prefix = img_path.name.split("_")[0].lower()
            signer_id = f"massey_{hand_prefix}"
            if signer_id in TEST_SIGNERS_EXCLUDED:
                continue
            if signer_id in DEV_SIGNERS:
                entries.append((img_path, lbl, signer_id))

    # Dan Rasband top-level letter folders (skip nested asl-alphabet-test duplicate)
    for letter_dir in sorted(danrasband_dir.iterdir()):
        if not letter_dir.is_dir():
            continue
        lbl = letter_dir.name.upper()
        if lbl not in allowed:
            continue
        for img_path in sorted(letter_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            entries.append((img_path, lbl, "danrasband"))

    return entries


def extract_dev_landmarks_with_recovery_flags(
    entries: List[Tuple[Path, str, str]],
    min_detection_confidence: float = 0.40,
    pad_fraction: float = 0.50,
) -> Dict[str, Any]:
    """
    Runs MediaPipe HandLandmarker once per image with raw detection first,
    falling back to pad50_fallback ONLY when raw detection fails.
    Tags every extracted sample with `recovered_by_pad` (bool).
    """
    backend, detector = _create_hand_detector(
        min_detection_confidence=min_detection_confidence
    )
    xs: List[List[float]] = []
    ys: List[str] = []
    signers: List[str] = []
    recovered_flags: List[bool] = []
    failed_count = 0
    recovered_by_class: Counter[str] = Counter()
    recovered_by_signer: Counter[str] = Counter()

    try:
        for img_path, lbl, signer_id in entries:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                failed_count += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            hands = _detect_hands_in_rgb(backend, detector, rgb)
            recovered = False
            if not hands:
                padded = pad_image_for_retry(rgb, pad_fraction=pad_fraction)
                hands = _detect_hands_in_rgb(backend, detector, padded)
                if hands:
                    recovered = True
            if not hands:
                failed_count += 1
                continue

            xs.append(normalize_two_hand_frame(hands))
            ys.append(lbl)
            signers.append(signer_id)
            recovered_flags.append(recovered)
            if recovered:
                recovered_by_class[lbl] += 1
                recovered_by_signer[signer_id] += 1
    finally:
        if hasattr(detector, "close"):
            detector.close()

    return {
        "X": np.asarray(xs, dtype=np.float32),
        "y_str": np.asarray(ys, dtype=str),
        "signers": np.asarray(signers, dtype=str),
        "recovered": np.asarray(recovered_flags, dtype=bool),
        "total_images": len(entries),
        "failed_images": failed_count,
        "recovered_by_class": dict(sorted(recovered_by_class.items())),
        "recovered_by_signer": dict(sorted(recovered_by_signer.items())),
    }


def summarize_cv_eval(
    fold_results: List[Dict[str, Any]],
    labels: List[str],
) -> Dict[str, Any]:
    overall_vals = [f["overall_acc"] for f in fold_results]
    per_class: Dict[str, Dict[str, Any]] = {}
    for lbl in labels:
        vals = [
            float(f["per_class_acc"][lbl])
            for f in fold_results
            if f["per_class_acc"].get(lbl) is not None
        ]
        if vals:
            per_class[lbl] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "nFolds": len(vals),
            }
        else:
            per_class[lbl] = {"mean": None, "std": None, "nFolds": 0}

    valid_means = [(lbl, info["mean"]) for lbl, info in per_class.items() if info["mean"] is not None]
    worst_lbl, worst_val = min(valid_means, key=lambda kv: kv[1])
    return {
        "overallMean": round(float(np.mean(overall_vals)), 4),
        "overallStd": round(float(np.std(overall_vals)), 4),
        "worstClass": {"label": worst_lbl, "mean": worst_val},
        "perClass": per_class,
        "folds": [
            {
                "evalSigner": f["evalSigner"],
                "samples": f["samples"],
                "overallAcc": round(f["overall_acc"], 4),
            }
            for f in fold_results
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair ASL v3 vs v4 dev-signer CV comparison")
    parser.add_argument("--massey-dir", required=True, help="Path to massey/asl_dataset directory")
    parser.add_argument("--danrasband-dir", required=True, help="Path to danrasband root directory")
    parser.add_argument("--sid220-dir", required=True, help="Path to sid220/asl-now-fingerspelling directory")
    parser.add_argument("--config", default=str(PIPELINE_DIR / "config.json"))
    parser.add_argument("--out-json", required=True, help="Output JSON report path")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("random_seed", 42))
    epochs = int(cfg.get("epochs", 55))
    batch_size = int(cfg.get("batch_size", 32))
    base_lr = float(cfg.get("learning_rate", 0.0008))
    aug_cfg = dict(cfg.get("augmentation", {}))
    aug_cfg["copies_per_sample"] = 4

    labels = list(STATIC_ASL_LABELS)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    entries = collect_dev_image_entries(Path(args.massey_dir), Path(args.danrasband_dir))
    print(f"Collected {len(entries)} dev-signer images across {DEV_SIGNERS} (test signers excluded).")

    extracted = extract_dev_landmarks_with_recovery_flags(entries)
    X_dev = extracted["X"]
    y_dev = np.array([label_to_idx[lbl] for lbl in extracted["y_str"]], dtype=np.int32)
    signers_dev = extracted["signers"]
    recovered_dev = extracted["recovered"]

    extra_sid_X, extra_sid_y = load_sid220_train_only_landmarks(Path(args.sid220_dir), labels)
    print(
        f"Extracted {len(X_dev)}/{extracted['total_images']} dev landmarks "
        f"(no_pad={int((~recovered_dev).sum())}, recovered_by_pad={int(recovered_dev.sum())}, "
        f"failed={extracted['failed_images']}); sid220 train-only={len(extra_sid_X)}"
    )
    print(f"Recovered frames by class:  {extracted['recovered_by_class']}")
    print(f"Recovered frames by signer: {extracted['recovered_by_signer']}")

    eval_records: Dict[str, List[Dict[str, Any]]] = {
        "v3_on_no_pad": [],
        "v4_on_no_pad": [],
        "v3_on_with_recovered": [],
        "v4_on_with_recovered": [],
    }

    dev_signers = sorted(set(signers_dev.tolist()))
    assert dev_signers == DEV_SIGNERS, f"Expected {DEV_SIGNERS}, got {dev_signers}"

    for fold_idx, eval_signer in enumerate(dev_signers):
        other_signers = [s for s in dev_signers if s != eval_signer]
        es_signer = other_signers[fold_idx % len(other_signers)]
        tr_signers = [s for s in other_signers if s != es_signer]

        eval_all_mask = signers_dev == eval_signer
        eval_nopad_mask = eval_all_mask & (~recovered_dev)

        es_all_mask = signers_dev == es_signer
        es_nopad_mask = es_all_mask & (~recovered_dev)

        tr_all_mask = np.isin(signers_dev, tr_signers)
        tr_nopad_mask = tr_all_mask & (~recovered_dev)

        print(
            f"\nFold {fold_idx + 1}/4: eval={eval_signer} "
            f"(no_pad={int(eval_nopad_mask.sum())}, with_rec={int(eval_all_mask.sum())}) | "
            f"es={es_signer} | train={tr_signers}"
        )

        # Train v3 (no_pad training + no_pad early stopping)
        m_v3, _, _, _ = train_single_candidate(
            X_tr=X_dev[tr_nopad_mask],
            y_tr=y_dev[tr_nopad_mask],
            X_val=X_dev[es_nopad_mask],
            y_val=y_dev[es_nopad_mask],
            labels=labels,
            aug_cfg=aug_cfg,
            seed=seed + fold_idx,
            language="ASL",
            feature_set=FEATURE_SET_GEOM_V1,
            hidden_units=(160, 80),
            dropouts=(0.25, 0.15),
            learning_rate=base_lr,
            l2_reg=1e-4,
            epochs=epochs,
            batch_size=batch_size,
            class_weight_mode="none",
            extra_X_tr=extra_sid_X,
            extra_y_tr=extra_sid_y,
        )

        # Train v4 (pad50_fallback training + pad50_fallback early stopping)
        m_v4, _, _, _ = train_single_candidate(
            X_tr=X_dev[tr_all_mask],
            y_tr=y_dev[tr_all_mask],
            X_val=X_dev[es_all_mask],
            y_val=y_dev[es_all_mask],
            labels=labels,
            aug_cfg=aug_cfg,
            seed=seed + fold_idx,
            language="ASL",
            feature_set=FEATURE_SET_GEOM_V1,
            hidden_units=(160, 80),
            dropouts=(0.25, 0.15),
            learning_rate=base_lr,
            l2_reg=1e-4,
            epochs=epochs,
            batch_size=batch_size,
            class_weight_mode="none",
            extra_X_tr=extra_sid_X,
            extra_y_tr=extra_sid_y,
        )

        X_eval_nopad = featurize_matrix(X_dev[eval_nopad_mask], FEATURE_SET_GEOM_V1)
        y_eval_nopad = y_dev[eval_nopad_mask]
        X_eval_all = featurize_matrix(X_dev[eval_all_mask], FEATURE_SET_GEOM_V1)
        y_eval_all = y_dev[eval_all_mask]

        for key, model, X_ev, y_ev in [
            ("v3_on_no_pad", m_v3, X_eval_nopad, y_eval_nopad),
            ("v4_on_no_pad", m_v4, X_eval_nopad, y_eval_nopad),
            ("v3_on_with_recovered", m_v3, X_eval_all, y_eval_all),
            ("v4_on_with_recovered", m_v4, X_eval_all, y_eval_all),
        ]:
            ev = evaluate_predictions(model, X_ev, y_ev, labels)
            eval_records[key].append(
                {
                    "evalSigner": eval_signer,
                    "samples": int(len(y_ev)),
                    "overall_acc": ev["overall_acc"],
                    "per_class_acc": ev["per_class_acc"],
                }
            )
        print(
            f"  WITHOUT recovered (n={len(y_eval_nopad)}): "
            f"v3={eval_records['v3_on_no_pad'][-1]['overall_acc']*100:.2f}% | "
            f"v4={eval_records['v4_on_no_pad'][-1]['overall_acc']*100:.2f}%"
        )
        print(
            f"  WITH recovered    (n={len(y_eval_all)}): "
            f"v3={eval_records['v3_on_with_recovered'][-1]['overall_acc']*100:.2f}% | "
            f"v4={eval_records['v4_on_with_recovered'][-1]['overall_acc']*100:.2f}%"
        )

    summaries = {k: summarize_cv_eval(v, labels) for k, v in eval_records.items()}

    report = {
        "devSigners": dev_signers,
        "excludedTestSigners": sorted(TEST_SIGNERS_EXCLUDED),
        "seed": seed,
        "featureSet": FEATURE_SET_GEOM_V1,
        "extraction": {
            "totalDevImages": extracted["total_images"],
            "noPadSamples": int((~recovered_dev).sum()),
            "recoveredByPadSamples": int(recovered_dev.sum()),
            "failedImages": extracted["failed_images"],
            "recoveredByClass": extracted["recovered_by_class"],
            "recoveredBySigner": extracted["recovered_by_signer"],
        },
        "summaries": summaries,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ SUMMARY (4 Unseen Dev Signers, Identical CV Folds) ================")
    for title, k_v3, k_v4 in [
        ("WITHOUT recovered frames (no_pad identical subset)", "v3_on_no_pad", "v4_on_no_pad"),
        ("WITH recovered frames (pad50_fallback identical full set)", "v3_on_with_recovered", "v4_on_with_recovered"),
    ]:
        s3, s4 = summaries[k_v3], summaries[k_v4]
        print(f"\n--- {title} ---")
        print(
            f"Overall: v3 = {s3['overallMean']*100:.2f}% ± {s3['overallStd']*100:.2f}%  |  "
            f"v4 = {s4['overallMean']*100:.2f}% ± {s4['overallStd']*100:.2f}%  |  "
            f"delta = {(s4['overallMean']-s3['overallMean'])*100:+.2f} pp"
        )
        print(
            f"Worst class: v3 = {s3['worstClass']['label']} ({s3['worstClass']['mean']*100:.1f}%)  |  "
            f"v4 = {s4['worstClass']['label']} ({s4['worstClass']['mean']*100:.1f}%)"
        )
        print(f"{'Class':<6} {'v3 Mean':>9} {'v4 Mean':>9} {'Delta(pp)':>10} {'RecFrames':>10}")
        for lbl in labels:
            m3 = s3["perClass"][lbl]["mean"]
            m4 = s4["perClass"][lbl]["mean"]
            rec_n = extracted["recovered_by_class"].get(lbl, 0)
            s3_str = f"{m3*100:6.1f}%" if m3 is not None else "    N/A"
            s4_str = f"{m4*100:6.1f}%" if m4 is not None else "    N/A"
            d_str = f"{(m4 - m3)*100:+7.1f}pp" if (m3 is not None and m4 is not None) else "       N/A"
            print(f"{lbl:<6} {s3_str:>9} {s4_str:>9} {d_str:>10} {rec_n:>10}")


if __name__ == "__main__":
    main()
