"""Streaming admission checks for instruction/answer JSONL datasets.

This module does not execute data, fetch sources, or certify licensing.  It keeps
IDs, group IDs, and normalized prompt digests for corpus-wide leakage checks; it
does not retain prompts or answers.  Agent trajectories require a separate
schema and are not interchangeable with these instruction/answer records.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any


_SPLITS = ("train", "dev", "test")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError("nonstandard JSON constant")


def _nonempty_string(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _prompt_digest(prompt: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def audit_dataset(
    paths: list[Path], allowed_licenses: set[str] | None = None
) -> dict[str, Any]:
    """Validate a corpus globally and hash each input's exact bytes.

    ``record_count`` counts parsed JSON objects, including objects with schema
    errors.  Invalid JSON, non-object JSON, and blank lines do not count as
    records and each produces an error.  ``split_counts`` counts objects with a
    recognized split, and ``synthetic_records`` counts literal ``true`` flags.
    Synthetic teacher/generated data is legitimate training data, distinct
    from optional ``fixture=true`` examples counted in ``fixture_records``.
    All reported errors and warnings use file/line locations rather than data
    values.  An unreadable or incompletely read file has a null SHA256.

    Prompts use Unicode NFKC, case folding, and whitespace normalization before
    hashing.  Repetition within a split is a warning; reuse across splits is an
    error even when answers differ.  Supplied ``group_id`` values must remain
    in one split.  These checks do not detect semantic or fuzzy paraphrases.
    """
    errors: list[str] = []
    warnings: list[str] = []
    files: list[dict[str, str | None]] = []
    split_counts = dict.fromkeys(_SPLITS, 0)
    record_count = 0
    synthetic_records = 0
    fixture_records = 0
    seen_ids: dict[str, str] = {}
    seen_prompts: dict[str, dict[str, str]] = {}
    seen_groups: dict[str, dict[str, str]] = {}

    if allowed_licenses is None:
        warnings.append(
            "No license allowlist supplied: only license presence is checked; "
            "this report makes no legal-compliance determination."
        )
    else:
        warnings.append(
            "License labels are checked against the supplied allowlist; source "
            "accuracy, usage rights, and legal compliance are not verified."
        )

    for supplied_path in paths:
        path = Path(supplied_path)
        file_hash = hashlib.sha256()
        file_entry: dict[str, str | None] = {"path": str(path), "sha256": None}
        files.append(file_entry)
        try:
            with path.open("rb") as stream:
                for line_number, raw_line in enumerate(stream, start=1):
                    file_hash.update(raw_line)
                    location = f"{path}:{line_number}"
                    try:
                        line = raw_line.decode("utf-8")
                    except UnicodeDecodeError:
                        errors.append(f"{location}: invalid UTF-8")
                        continue
                    if not line.strip():
                        errors.append(f"{location}: blank JSONL line")
                        continue
                    try:
                        record = json.loads(
                            line,
                            object_pairs_hook=_strict_object,
                            parse_constant=_reject_constant,
                        )
                    except (ValueError, RecursionError):
                        errors.append(f"{location}: invalid JSON or duplicate object key")
                        continue
                    if not isinstance(record, dict):
                        errors.append(f"{location}: record must be a JSON object")
                        continue

                    record_count += 1
                    valid_strings: dict[str, bool] = {}
                    for field in ("id", "task_family", "split", "prompt", "answer"):
                        valid_strings[field] = _nonempty_string(record.get(field))
                        if not valid_strings[field]:
                            errors.append(
                                f"{location}: {field} must be a nonempty UTF-8 string"
                            )

                    split = record.get("split")
                    valid_split = isinstance(split, str) and split in _SPLITS
                    if valid_split:
                        split_counts[split] += 1
                    elif valid_strings["split"]:
                        errors.append(f"{location}: split must be train, dev, or test")

                    synthetic = record.get("synthetic")
                    if not isinstance(synthetic, bool):
                        errors.append(f"{location}: synthetic must be a JSON boolean")
                    elif synthetic:
                        synthetic_records += 1

                    fixture = record.get("fixture", False)
                    if not isinstance(fixture, bool):
                        errors.append(f"{location}: fixture must be a JSON boolean when supplied")
                    elif fixture:
                        fixture_records += 1

                    source = record.get("source")
                    if not isinstance(source, dict):
                        errors.append(f"{location}: source must be a provenance object")
                    else:
                        for field in ("uri", "revision", "license"):
                            if not _nonempty_string(source.get(field)):
                                errors.append(
                                    f"{location}: source.{field} must be a nonempty UTF-8 string"
                                )
                        license_label = source.get("license")
                        if (
                            allowed_licenses is not None
                            and _nonempty_string(license_label)
                            and license_label.strip() not in allowed_licenses
                        ):
                            errors.append(f"{location}: source.license is not allowlisted")

                    if valid_strings["id"]:
                        record_id = record["id"].strip()
                        if record_id in seen_ids:
                            errors.append(
                                f"{location}: duplicate id; first seen at {seen_ids[record_id]}"
                            )
                        else:
                            seen_ids[record_id] = location

                    if valid_split and valid_strings["prompt"]:
                        digest = _prompt_digest(record["prompt"])
                        prior_splits = seen_prompts.setdefault(digest, {})
                        for prior_split, prior_location in prior_splits.items():
                            if prior_split != split:
                                errors.append(
                                    f"{location}: cross-split prompt leakage "
                                    f"({prior_split}/{split}); first seen at {prior_location}"
                                )
                            else:
                                warnings.append(
                                    f"{location}: duplicate normalized prompt within {split}; "
                                    f"first seen at {prior_location}"
                                )
                        prior_splits.setdefault(split, location)

                    if "group_id" in record:
                        if not _nonempty_string(record["group_id"]):
                            errors.append(
                                f"{location}: group_id must be a nonempty UTF-8 string when supplied"
                            )
                        elif valid_split:
                            group_id = record["group_id"].strip()
                            prior_splits = seen_groups.setdefault(group_id, {})
                            for prior_split, prior_location in prior_splits.items():
                                if prior_split != split:
                                    errors.append(
                                        f"{location}: cross-split group leakage "
                                        f"({prior_split}/{split}); first seen at {prior_location}"
                                    )
                            prior_splits.setdefault(split, location)
            file_entry["sha256"] = file_hash.hexdigest()
        except OSError as exc:
            errors.append(f"{path}: unable to read complete input file ({type(exc).__name__})")

    if record_count == 0:
        errors.append("Dataset contains no JSON object records")

    return {
        "ok": not errors,
        "record_count": record_count,
        "split_counts": split_counts,
        "errors": errors,
        "warnings": warnings,
        "files": files,
        "synthetic_records": synthetic_records,
        "fixture_records": fixture_records,
    }
