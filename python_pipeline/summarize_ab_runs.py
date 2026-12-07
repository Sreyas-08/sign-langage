#!/usr/bin/env python3
"""
Summarize multiple SignSpeak Live Comparison (A/B) JSON or CSV exports.

Reads one or more exported run files produced by SignSpeak's Self-Test ->
Live Comparison Test harness and prints:
  1. A per-letter comparison table across all loaded run conditions
     (Aspect On + Balanced, On + Careful, Off + Balanced, Off + Careful).
  2. Overall correct, wrong, and timeout rates plus average time to commit.

Always labeled clearly as: "one person's check, not an accuracy measurement."
Standard-library only (no numpy/pandas required).
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

DISCLAIMER_LABEL = "One person's check, not an accuracy measurement."
ALPHABET = [chr(ord("A") + i) for i in range(26)]
CONDITION_ORDER = [
    "a-on-balanced",
    "b-on-careful",
    "c-off-balanced",
    "d-off-careful",
]
CONDITION_SHORT_LABELS = {
    "a-on-balanced": "On+Balanced",
    "b-on-careful": "On+Careful",
    "c-off-balanced": "Off+Balanced",
    "d-off-careful": "Off+Careful",
}


@dataclass
class LetterOutcome:
    target_letter: str
    status: str  # "correct" | "wrong" | "timeout"
    committed_letter: Optional[str] = None
    time_to_commit_ms: Optional[float] = None
    top3_chips: List[str] = field(default_factory=list)


@dataclass
class ParsedAbRun:
    run_id: str
    config_id: str
    config_label: str
    live_aspect_correction: bool
    reading_speed_preset: str
    stage1_hashes_verified: bool
    device_os: str
    camera: str
    orientation: str
    outcomes: List[LetterOutcome]


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes", "on"}


def load_ab_export_file(path: Path) -> ParsedAbRun:
    """Loads a single SignSpeak A/B export (JSON or CSV) into a ParsedAbRun."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        run = raw.get("run", raw)
        settings = run.get("settingsUsed", {})
        device = run.get("device", {})
        outcomes: List[LetterOutcome] = []
        for item in run.get("letterResults", []):
            chips = [
                f"{c.get('label', '?')}:{round(float(c.get('confidence', 0)) * 100)}%"
                for c in item.get("top3Chips", [])[:3]
            ]
            t_ms = item.get("timeToCommitMs")
            outcomes.append(
                LetterOutcome(
                    target_letter=str(item.get("targetLetter", "")).strip().upper(),
                    status=str(item.get("status", "timeout")).strip().lower(),
                    committed_letter=(
                        str(item["committedLetter"]).strip().upper()
                        if item.get("committedLetter")
                        else None
                    ),
                    time_to_commit_ms=float(t_ms) if t_ms is not None else None,
                    top3_chips=chips,
                )
            )
        return ParsedAbRun(
            run_id=str(run.get("id", path.stem)),
            config_id=str(run.get("configId", "unknown")),
            config_label=str(run.get("configLabel", run.get("configId", path.stem))),
            live_aspect_correction=_parse_bool(settings.get("liveAspectCorrection", True)),
            reading_speed_preset=str(settings.get("readingSpeedPreset", "unknown")),
            stage1_hashes_verified=_parse_bool(run.get("stage1HashesVerified", False)),
            device_os=str(device.get("deviceAndOs", "unknown")),
            camera=str(device.get("camera", "unknown")),
            orientation=str(device.get("orientation", "unknown")),
            outcomes=outcomes,
        )

    if suffix == ".csv":
        lines = [
            ln
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        reader = csv.DictReader(lines)
        rows = list(reader)
        if not rows:
            raise ValueError(f"CSV export has no data rows: {path}")
        first = rows[0]
        outcomes = []
        for row in rows:
            t_raw = (row.get("time_to_commit_ms") or "").strip()
            chips_raw = (row.get("top3_chips") or "").strip()
            outcomes.append(
                LetterOutcome(
                    target_letter=(row.get("target_letter") or "").strip().upper(),
                    status=(row.get("status") or "timeout").strip().lower(),
                    committed_letter=(row.get("committed_letter") or "").strip().upper() or None,
                    time_to_commit_ms=float(t_raw) if t_raw else None,
                    top3_chips=[c for c in chips_raw.split("|") if c],
                )
            )
        return ParsedAbRun(
            run_id=(first.get("run_id") or path.stem).strip(),
            config_id=(first.get("config_id") or "unknown").strip(),
            config_label=(first.get("config_label") or first.get("config_id") or path.stem).strip(),
            live_aspect_correction=_parse_bool(first.get("live_aspect_correction", True)),
            reading_speed_preset=(first.get("reading_speed_preset") or "unknown").strip(),
            stage1_hashes_verified=_parse_bool(first.get("stage1_hashes_verified", False)),
            device_os=(first.get("device_os") or "unknown").strip(),
            camera=(first.get("camera") or "unknown").strip(),
            orientation=(first.get("orientation") or "unknown").strip(),
            outcomes=outcomes,
        )

    raise ValueError(f"Unsupported export file type (expected .json or .csv): {path}")


def summarize_ab_runs(runs: Sequence[ParsedAbRun]) -> Dict[str, Any]:
    """Computes grouped per-condition stats and a per-letter comparison matrix."""
    grouped: Dict[str, List[ParsedAbRun]] = {}
    for run in runs:
        grouped.setdefault(run.config_id, []).append(run)

    ordered_keys = [k for k in CONDITION_ORDER if k in grouped] + [
        k for k in sorted(grouped.keys()) if k not in CONDITION_ORDER
    ]

    overall_by_condition: Dict[str, Dict[str, Any]] = {}
    per_letter: Dict[str, Dict[str, str]] = {ch: {} for ch in ALPHABET}

    for cond in ordered_keys:
        cond_runs = grouped[cond]
        total = 0
        correct = 0
        wrong = 0
        timeout = 0
        commit_times: List[float] = []
        any_unverified = any(not r.stage1_hashes_verified for r in cond_runs)

        letter_buckets: Dict[str, List[LetterOutcome]] = {}
        for r in cond_runs:
            for o in r.outcomes:
                total += 1
                if o.status == "correct":
                    correct += 1
                elif o.status == "wrong":
                    wrong += 1
                else:
                    timeout += 1
                if o.time_to_commit_ms is not None:
                    commit_times.append(o.time_to_commit_ms)
                letter_buckets.setdefault(o.target_letter, []).append(o)

        overall_by_condition[cond] = {
            "label": CONDITION_SHORT_LABELS.get(cond, cond),
            "runs": len(cond_runs),
            "total_letters": total,
            "correct": correct,
            "wrong": wrong,
            "timeout": timeout,
            "correct_rate": (correct / total) if total > 0 else 0.0,
            "wrong_rate": (wrong / total) if total > 0 else 0.0,
            "timeout_rate": (timeout / total) if total > 0 else 0.0,
            "avg_commit_ms": (sum(commit_times) / len(commit_times)) if commit_times else None,
            "stage1_hashes_verified": not any_unverified,
        }

        for ch in ALPHABET:
            items = letter_buckets.get(ch, [])
            if not items:
                per_letter[ch][cond] = "-"
            elif len(items) == 1:
                o = items[0]
                if o.status == "correct":
                    t_str = f"{o.time_to_commit_ms/1000:.1f}s" if o.time_to_commit_ms is not None else ""
                    per_letter[ch][cond] = f"OK({t_str})" if t_str else "OK"
                elif o.status == "wrong":
                    per_letter[ch][cond] = f"ERR->{o.committed_letter or '?'}"
                else:
                    per_letter[ch][cond] = "TIMEOUT"
            else:
                ok_n = sum(1 for o in items if o.status == "correct")
                err_labels = [o.committed_letter or "?" for o in items if o.status == "wrong"]
                to_n = sum(1 for o in items if o.status == "timeout")
                extra = ""
                if err_labels:
                    extra = f" err:{'/'.join(err_labels)}"
                elif to_n:
                    extra = f" to:{to_n}"
                per_letter[ch][cond] = f"{ok_n}/{len(items)}{extra}"

    return {
        "disclaimer": DISCLAIMER_LABEL,
        "conditions": ordered_keys,
        "overall": overall_by_condition,
        "per_letter": per_letter,
    }


def format_ab_summary_report(summary: Dict[str, Any]) -> str:
    """Formats the summary dict into a readable plain-text table."""
    lines: List[str] = []
    lines.append(f"=== SignSpeak Live A/B Comparison Summary ({summary['disclaimer']}) ===")
    conditions: List[str] = summary["conditions"]
    overall: Dict[str, Dict[str, Any]] = summary["overall"]
    per_letter: Dict[str, Dict[str, str]] = summary["per_letter"]

    if not conditions:
        lines.append("No runs found.")
        return "\n".join(lines)

    if any(not overall[c]["stage1_hashes_verified"] for c in conditions):
        lines.append("NOTE: One or more runs were recorded without Stage 1 verified model hashes (logic check only, not accuracy).")

    lines.append("")
    lines.append("Overall Rates by Condition:")
    lines.append(
        f"{'Condition':<16} {'Runs':>4} {'Correct':>12} {'Wrong':>10} {'Timeout':>10} {'Avg Commit':>12}"
    )
    lines.append("-" * 68)
    for c in conditions:
        st = overall[c]
        avg_s = f"{st['avg_commit_ms']/1000:.2f}s" if st["avg_commit_ms"] is not None else "n/a"
        lines.append(
            f"{st['label']:<16} {st['runs']:>4} "
            f"{st['correct']:>3}/{st['total_letters']:<3} ({st['correct_rate']*100:4.0f}%) "
            f"{st['wrong']:>3} ({st['wrong_rate']*100:3.0f}%) "
            f"{st['timeout']:>3} ({st['timeout_rate']*100:3.0f}%) "
            f"{avg_s:>12}"
        )

    lines.append("")
    lines.append("Per-Letter Comparison (A-Z):")
    col_w = 15
    header = f"{'Ltr':<4} " + " ".join(f"{overall[c]['label']:<{col_w}}" for c in conditions)
    lines.append(header)
    lines.append("-" * len(header))
    for ch in ALPHABET:
        row_cells = [f"{per_letter[ch].get(c, '-'):<{col_w}}" for c in conditions]
        lines.append(f"{ch:<4} " + " ".join(row_cells))

    lines.append("")
    lines.append(f"Reminder: {summary['disclaimer']}")
    return "\n".join(lines)


def collect_export_paths(inputs: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.suffix.lower() in {".json", ".csv"}:
                    paths.append(child)
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Input path does not exist: {p}")
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize SignSpeak Live A/B comparison exports (JSON/CSV). "
            "Output is labeled as one person's check, not an accuracy measurement."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more exported A/B .json/.csv files or directories containing them.",
    )
    args = parser.parse_args(argv)
    paths = collect_export_paths(args.inputs)
    runs = [load_ab_export_file(p) for p in paths]
    summary = summarize_ab_runs(runs)
    print(format_ab_summary_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
