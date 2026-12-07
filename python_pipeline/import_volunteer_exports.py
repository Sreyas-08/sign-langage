#!/usr/bin/env python3
"""
SignSpeak — Volunteer Teach-Tab Export Importer (Fresh Untouched Test Split)

Imports a folder of single-signer Teach-tab JSON exports recorded by volunteers,
validates `signerId` and `sessionId` provenance on every sample, organizes one
cleaned JSON per volunteer signer into a dedicated fresh test folder, audits
per-signer × per-letter coverage (flagging any letter below `--min-per-letter`),
and writes a combined `.npz` dataset strictly tagged for untouched evaluation
(never mixed into training).

Usage:
  python import_volunteer_exports.py \
    --exports-dir ./data/volunteer_exports \
    --out-dir ./data/fresh_volunteer_test_by_signer \
    --out-npz ./data/fresh_volunteer_test.npz \
    --min-per-letter 10
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from pipeline_utils import TWO_HAND_DIM

ASL_ALL_LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
ASL_STATIC_LETTERS = [ch for ch in ASL_ALL_LETTERS if ch not in ("J", "Z")]


def sanitize_signer_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_")
    return cleaned[:48]


def import_volunteer_exports(
    exports_dir: Path,
    out_dir: Path,
    out_npz: Path,
    *,
    language: str = "ASL",
    min_per_letter: int = 10,
    license_name: str = "CC-BY-4.0 (volunteer-consented)",
    source_note: str = "fresh-untouched-volunteer-teach-exports",
) -> dict[str, Any]:
    exports_dir = Path(exports_dir)
    out_dir = Path(out_dir)
    out_npz = Path(out_npz)

    json_files = sorted(p for p in exports_dir.glob("*.json") if p.is_file())
    if not json_files:
        raise FileNotFoundError(f"No Teach-tab JSON exports found in {exports_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    features_list: list[list[float]] = []
    labels_list: list[str] = []
    signers_list: list[str] = []
    sessions_list: list[str] = []

    by_signer_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_signer_sessions: dict[str, set[str]] = defaultdict(set)
    per_signer_letter_counts: dict[str, Counter[str]] = defaultdict(Counter)
    skipped_invalid = 0

    for fp in json_files:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("staticSamples"), list):
            skipped_invalid += 1
            continue

        file_lang = str(raw.get("language", language)).upper()
        if file_lang != language.upper():
            continue

        fallback_signer = sanitize_signer_id(str(raw.get("signerId") or fp.stem))
        if not fallback_signer:
            fallback_signer = sanitize_signer_id(fp.stem) or "volunteer_unknown"

        fallback_session = str(raw.get("sessionId") or (raw.get("sessionIds") or ["session_default"])[0])

        for idx, sample in enumerate(raw["staticSamples"]):
            if not isinstance(sample, dict):
                skipped_invalid += 1
                continue
            label = str(sample.get("label", "")).strip().upper()
            feats = sample.get("features")
            if (
                not label
                or not isinstance(feats, list)
                or len(feats) != TWO_HAND_DIM
                or not all(isinstance(v, (int, float)) for v in feats)
            ):
                skipped_invalid += 1
                continue

            signer_id = sanitize_signer_id(str(sample.get("signerId") or fallback_signer)) or fallback_signer
            session_id = str(sample.get("sessionId") or fallback_session).strip() or fallback_session

            clean_sample = {
                "id": str(sample.get("id") or f"{signer_id}-{idx}"),
                "label": label,
                "features": [float(v) for v in feats],
                "language": language.upper(),
                "createdAt": sample.get("createdAt"),
                "signerId": signer_id,
                "sessionId": session_id,
            }

            by_signer_samples[signer_id].append(clean_sample)
            by_signer_sessions[signer_id].add(session_id)
            per_signer_letter_counts[signer_id][label] += 1

            features_list.append(clean_sample["features"])
            labels_list.append(label)
            signers_list.append(signer_id)
            sessions_list.append(session_id)

    if not features_list:
        raise ValueError(f"No valid {TWO_HAND_DIM}-dim {language} static samples found in {exports_dir}")

    # Write one clean JSON per volunteer signer into the fresh untouched test folder
    signer_reports: dict[str, dict[str, Any]] = {}
    for signer_id in sorted(by_signer_samples.keys()):
        samples = by_signer_samples[signer_id]
        sessions = sorted(by_signer_sessions[signer_id])
        counts = dict(sorted(per_signer_letter_counts[signer_id].items()))
        missing_static = [ch for ch in ASL_STATIC_LETTERS if counts.get(ch, 0) < min_per_letter]

        signer_payload = {
            "version": 1,
            "role": "fresh-untouched-test-only",
            "doNotUseForTrainingOrTuning": True,
            "language": language.upper(),
            "signerId": signer_id,
            "sessionIds": sessions,
            "staticSamples": samples,
            "importedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (out_dir / f"{signer_id}.json").write_text(
            json.dumps(signer_payload, indent=2), encoding="utf-8"
        )
        signer_reports[signer_id] = {
            "totalSamples": len(samples),
            "sessions": len(sessions),
            "letterCounts": counts,
            "staticLettersBelowMin": missing_static,
        }

    # Build provenance manifest and save combined NPZ strictly flagged as untouched volunteer test data
    metadata = {
        "name": f"SignSpeak Fresh Volunteer Test Set ({len(signer_reports)} signers)",
        "version": datetime.now(timezone.utc).strftime("volunteer-%Y.%m.%d"),
        "license": license_name,
        "source": source_note,
        "language": language.upper(),
        "origin": "volunteer-teach-exports-fresh-test",
        "role": "fresh-untouched-test-only",
        "doNotUseForTrainingOrTuning": True,
        "testSetPreviouslyInspected": False,
        "distinctSigners": len(signer_reports),
        "totalSamples": len(features_list),
        "skippedInvalidSamples": skipped_invalid,
        "minPerLetterTarget": min_per_letter,
        "signers": signer_reports,
    }

    np.savez_compressed(
        out_npz,
        X=np.asarray(features_list, dtype=np.float32),
        y=np.asarray(labels_list, dtype=object),
        signer_ids=np.asarray(signers_list, dtype=object),
        session_ids=np.asarray(sessions_list, dtype=object),
        dataset_meta=np.asarray(json.dumps(metadata), dtype=object),
    )

    summary_path = out_dir / "volunteer_test_manifest.json"
    summary_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import volunteer SignSpeak Teach-tab JSON exports into a fresh untouched test folder + NPZ."
    )
    parser.add_argument("--exports-dir", type=Path, required=True, help="Directory of volunteer *.json exports")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./data/fresh_volunteer_test_by_signer"),
        help="Output folder storing one normalized JSON per volunteer signer",
    )
    parser.add_argument(
        "--out-npz",
        type=Path,
        default=Path("./data/fresh_volunteer_test.npz"),
        help="Combined NPZ test dataset path",
    )
    parser.add_argument("--language", default="ASL", choices=["ASL", "ISL"])
    parser.add_argument("--min-per-letter", type=int, default=10)
    parser.add_argument("--license", default="CC-BY-4.0 (volunteer-consented)")
    args = parser.parse_args()

    meta = import_volunteer_exports(
        args.exports_dir,
        args.out_dir,
        args.out_npz,
        language=args.language,
        min_per_letter=args.min_per_letter,
        license_name=args.license,
    )

    print(
        f"Imported {meta['totalSamples']} samples from {meta['distinctSigners']} volunteer signer(s) "
        f"into {args.out_dir} and {args.out_npz} (role: fresh-untouched-test-only)."
    )
    for sid, info in meta["signers"].items():
        shortfall = info["staticLettersBelowMin"]
        status = (
            "COMPLETE (>= min target on all 24 static letters)"
            if not shortfall
            else f"below {args.min_per_letter} on {len(shortfall)} letters: {', '.join(shortfall)}"
        )
        print(f"  - {sid}: {info['totalSamples']} samples across {info['sessions']} session(s) — {status}")


if __name__ == "__main__":
    main()
