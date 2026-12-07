#!/usr/bin/env python3
"""
Apply fluent Deaf ISL signer review results from a CSV file into
`src/config/islVocabulary.json`.

CSV columns (exact header):
    word,status,reviewer,date,notes

Supported status values (case-insensitive):
    - correct          -> marks entry reviewStatus="reviewed" (requires reviewer + YYYY-MM-DD date),
                          clears flaggedIncorrect/hidden, updates notes.
    - regional variant -> marks entry reviewStatus="reviewed" (requires reviewer + YYYY-MM-DD date),
                          clears flaggedIncorrect/hidden, records regional variant notes.
    - incorrect        -> keeps reviewStatus="unreviewed", sets flaggedIncorrect=true and hidden=true,
                          records notes so the word is flagged and hidden from guidance & vocabulary list.
    - (blank)          -> skipped cleanly (allows partial completion of template CSVs).

Usage:
    python3 python_pipeline/apply_signer_review.py \
        --csv python_pipeline/signer_review_template.csv \
        --config src/config/islVocabulary.json \
        --in-place
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
VALID_STATUSES = {"correct", "incorrect", "regional variant"}
REQUIRED_CSV_COLUMNS = ("word", "status", "reviewer", "date", "notes")


class SignerReviewError(ValueError):
    """Raised when a signer review CSV row or vocabulary config violates schema rules."""


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def validate_isl_vocabulary_config(config: Any) -> List[str]:
    """Validate an islVocabulary.json structure and return a list of schema errors."""
    errors: List[str] = []
    if not isinstance(config, dict):
        return ["ISL vocabulary config must be a JSON object."]

    if config.get("schemaVersion") != "signspeak-isl-vocabulary-v1":
        errors.append(
            f"Invalid schemaVersion: expected 'signspeak-isl-vocabulary-v1', got {config.get('schemaVersion')!r}."
        )
    if not _is_non_empty_str(config.get("vocabularyNote")):
        errors.append("vocabularyNote must be a non-empty string.")

    entries = config.get("entries")
    if not isinstance(entries, list) or len(entries) == 0:
        errors.append("entries must be a non-empty list.")
        return errors

    seen_ids = set()
    seen_english = set()
    for idx, entry in enumerate(entries):
        prefix = f"entries[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix} must be an object.")
            continue

        entry_id = entry.get("id")
        if not _is_non_empty_str(entry_id):
            errors.append(f"{prefix}.id must be a non-empty string.")
        elif entry_id in seen_ids:
            errors.append(f"{prefix}.id {entry_id!r} is duplicated.")
        else:
            seen_ids.add(entry_id)

        english = entry.get("english")
        if not _is_non_empty_str(english):
            errors.append(f"{prefix}.english must be a non-empty string.")
        else:
            key = english.strip().lower()
            if key in seen_english:
                errors.append(f"{prefix}.english {english!r} is duplicated.")
            else:
                seen_english.add(key)

        for field in ("category", "source"):
            if not _is_non_empty_str(entry.get(field)):
                errors.append(f"{prefix}.{field} must be a non-empty string.")

        if not isinstance(entry.get("hasModelSupport"), bool):
            errors.append(f"{prefix}.hasModelSupport must be a boolean.")

        review_status = entry.get("reviewStatus")
        if review_status not in ("unreviewed", "reviewed"):
            errors.append(f"{prefix}.reviewStatus must be 'unreviewed' or 'reviewed'.")

        reviewed_by = entry.get("reviewedBy")
        if reviewed_by is not None and not isinstance(reviewed_by, str):
            errors.append(f"{prefix}.reviewedBy must be a string or null.")

        reviewed_date = entry.get("reviewedDate")
        if reviewed_date is not None and not isinstance(reviewed_date, str):
            errors.append(f"{prefix}.reviewedDate must be a string or null.")

        if not isinstance(entry.get("notes"), str):
            errors.append(f"{prefix}.notes must be a string.")

        for opt_bool in ("flaggedIncorrect", "hidden"):
            if opt_bool in entry and not isinstance(entry[opt_bool], bool):
                errors.append(f"{prefix}.{opt_bool} must be a boolean.")

        if review_status == "reviewed":
            if not _is_non_empty_str(reviewed_by):
                errors.append(
                    f"{prefix} ({english!r}) is marked 'reviewed' without a non-empty reviewedBy."
                )
            if not _is_non_empty_str(reviewed_date) or not ISO_DATE_RE.match(reviewed_date.strip()):
                errors.append(
                    f"{prefix} ({english!r}) is marked 'reviewed' without a valid YYYY-MM-DD reviewedDate."
                )
            if entry.get("flaggedIncorrect") is True:
                errors.append(
                    f"{prefix} ({english!r}) cannot be both 'reviewed' and flaggedIncorrect=true."
                )

    return errors


def _normalize_status(raw_status: str) -> str:
    return " ".join(raw_status.strip().lower().split())


def _merge_notes(existing_notes: str, new_note: str, prefix: str = "") -> str:
    cleaned_new = new_note.strip()
    if prefix and cleaned_new and not cleaned_new.lower().startswith(prefix.lower()):
        cleaned_new = f"{prefix}{cleaned_new}"
    elif prefix and not cleaned_new:
        cleaned_new = prefix.rstrip(": ")

    if not cleaned_new:
        return existing_notes.strip()

    cleaned_existing = existing_notes.strip()
    if not cleaned_existing:
        return cleaned_new
    if cleaned_new.lower() in cleaned_existing.lower():
        return cleaned_existing
    return f"{cleaned_existing} | {cleaned_new}"


def apply_review_rows(
    config: Dict[str, Any],
    rows: Iterable[Dict[str, str]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Return an updated deep copy of `config` plus a summary dict after applying signer review rows.
    Raises SignerReviewError on invalid status, missing reviewer/date on reviewed rows, or unknown words.
    """
    initial_errors = validate_isl_vocabulary_config(config)
    if initial_errors:
        raise SignerReviewError("Invalid input islVocabulary.json:\n- " + "\n- ".join(initial_errors))

    updated = copy.deepcopy(config)
    index_by_key: Dict[str, Dict[str, Any]] = {}
    for entry in updated["entries"]:
        index_by_key[entry["english"].strip().lower()] = entry
        index_by_key[entry["id"].strip().lower()] = entry

    summary: Dict[str, Any] = {
        "processed": 0,
        "skippedBlank": 0,
        "markedReviewedCorrect": 0,
        "markedReviewedRegionalVariant": 0,
        "flaggedIncorrectAndHidden": 0,
        "unknownWords": [],
    }

    for row_num, raw_row in enumerate(rows, start=2):
        word = (raw_row.get("word") or "").strip()
        raw_status = (raw_row.get("status") or "").strip()
        reviewer = (raw_row.get("reviewer") or "").strip()
        date_str = (raw_row.get("date") or "").strip()
        notes = (raw_row.get("notes") or "").strip()

        if not word and not raw_status:
            summary["skippedBlank"] += 1
            continue

        if not raw_status:
            summary["skippedBlank"] += 1
            continue

        status = _normalize_status(raw_status)
        if status not in VALID_STATUSES:
            raise SignerReviewError(
                f"Row {row_num} ({word!r}): invalid status {raw_status!r}. "
                f"Expected one of: correct, incorrect, regional variant."
            )

        entry = index_by_key.get(word.lower())
        if entry is None:
            summary["unknownWords"].append(word)
            raise SignerReviewError(
                f"Row {row_num}: word {word!r} was not found in islVocabulary.json."
            )

        if status in ("correct", "regional variant"):
            if not reviewer:
                raise SignerReviewError(
                    f"Row {row_num} ({word!r}): reviewer name is required for status {status!r}."
                )
            if not ISO_DATE_RE.match(date_str):
                raise SignerReviewError(
                    f"Row {row_num} ({word!r}): valid YYYY-MM-DD date is required for status {status!r} (got {date_str!r})."
                )
            entry["reviewStatus"] = "reviewed"
            entry["reviewedBy"] = reviewer
            entry["reviewedDate"] = date_str
            entry["flaggedIncorrect"] = False
            entry["hidden"] = False
            if status == "regional variant":
                entry["notes"] = _merge_notes(entry.get("notes", ""), notes, prefix="Regional variant: ")
                summary["markedReviewedRegionalVariant"] += 1
            else:
                if notes:
                    entry["notes"] = _merge_notes(entry.get("notes", ""), notes)
                summary["markedReviewedCorrect"] += 1
        elif status == "incorrect":
            if date_str and not ISO_DATE_RE.match(date_str):
                raise SignerReviewError(
                    f"Row {row_num} ({word!r}): date must be YYYY-MM-DD when provided (got {date_str!r})."
                )
            entry["reviewStatus"] = "unreviewed"
            entry["reviewedBy"] = reviewer or None
            entry["reviewedDate"] = date_str or None
            entry["flaggedIncorrect"] = True
            entry["hidden"] = True
            entry["notes"] = _merge_notes(entry.get("notes", ""), notes, prefix="Flagged incorrect: ")
            summary["flaggedIncorrectAndHidden"] += 1

        summary["processed"] += 1

    final_errors = validate_isl_vocabulary_config(updated)
    if final_errors:
        raise SignerReviewError("Updated config failed validation:\n- " + "\n- ".join(final_errors))

    return updated, summary


def apply_review_csv(
    csv_path: Path,
    config_path: Path,
    out_path: Optional[Path] = None,
    dry_run: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read signer review CSV, apply updates to config_path, and write output unless dry_run."""
    with config_path.open("r", encoding="utf-8") as fh:
        config = json.load(fh)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise SignerReviewError(f"CSV file {csv_path} is missing a header row.")
        normalized_headers = [h.strip().lower() for h in reader.fieldnames]
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in normalized_headers]
        if missing:
            raise SignerReviewError(
                f"CSV file {csv_path} is missing required columns: {', '.join(missing)}. "
                f"Expected header: {','.join(REQUIRED_CSV_COLUMNS)}"
            )
        rows = [
            {k.strip().lower(): (v or "") for k, v in raw_row.items() if k is not None}
            for raw_row in reader
        ]

    updated, summary = apply_review_rows(config, rows)

    if not dry_run:
        target = out_path or config_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return updated, summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply fluent Deaf ISL signer review results from CSV to src/config/islVocabulary.json."
    )
    parser.add_argument("--csv", required=True, type=Path, help="Path to signer review CSV file.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("src/config/islVocabulary.json"),
        help="Path to islVocabulary.json (default: src/config/islVocabulary.json).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (ignored if --in-place is passed).",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite --config in place.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report changes without writing any file.",
    )
    args = parser.parse_args(argv)

    if not args.dry_run and not args.in_place and args.out is None:
        parser.error("Specify --in-place, --out <path>, or --dry-run.")

    out_path = args.config if args.in_place else args.out
    try:
        _, summary = apply_review_csv(
            csv_path=args.csv,
            config_path=args.config,
            out_path=out_path,
            dry_run=args.dry_run,
        )
    except SignerReviewError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
