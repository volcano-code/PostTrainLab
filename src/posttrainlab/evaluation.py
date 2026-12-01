"""Strict, offline summaries of one preselected test attempt per task.

This module reads recorded outcomes; it does not run a model or verify that the
records came from independent held-out tasks. Wilson intervals quantify binomial
sampling uncertainty conditional on the supplied tasks, not seed-to-seed training
variation. A caller must predeclare attempt selection and task independence.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path


_REQUIRED = (
    "task_id", "task_family", "success", "completion_tokens", "split",
    "model_revision", "protocol_sha256",
)
_HASH_LENGTHS = {"model_revision": 40, "protocol_sha256": 64}
_Z95 = 1.959963984540054


def _failure(errors: list[str]) -> dict:
    return {
        "ok": False,
        "task_count": None,
        "correct": None,
        "pass_at_1": None,
        "pass_at_1_ci95": None,
        "macro_task_family_pass_at_1": None,
        "family_metrics": {},
        "mean_completion_tokens": None,
        "mean_tool_calls": None,
        "errors": errors,
    }


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite JSON constant")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite JSON number")
    return parsed


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate object key")
        result[key] = value
    return result


def _text(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def _count(value: object) -> bool:
    if type(value) is not int or value < 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _wilson_interval(correct: int, total: int) -> list[float]:
    proportion = correct / total
    z_squared = _Z95 * _Z95
    denominator = 1.0 + z_squared / total
    center = (proportion + z_squared / (2.0 * total)) / denominator
    half_width = (
        _Z95
        * math.sqrt(proportion * (1.0 - proportion) / total + z_squared / (4.0 * total * total))
        / denominator
    )
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def summarize_results(path: Path) -> dict:
    """Summarize validated JSONL; return no metrics if any record is invalid.

    Required record fields: task_id, task_family, success (a JSON boolean),
    completion_tokens (nonnegative integer), split="test", model_revision
    (40 hex characters), protocol_sha256 (64 hex characters). tool_calls is an
    optional nonnegative integer, defaulting to zero. Hash case is immaterial;
    task IDs and family names are used exactly as supplied. Repeated task IDs
    are rejected even if they represent distinct attempts or random seeds.

    Overall pass_at_1 weights each task equally; the macro statistic weights
    each family equally. pass_at_1_ci95 contains [lower, upper] Wilson bounds.
    Extra metadata is permitted, but no best-of-k selection is performed.
    """
    errors: list[str] = []
    records: list[dict] = []
    seen_ids: dict[str, int] = {}
    shared_hashes: dict[str, str] = {}
    try:
        handle = path.open("rb")
    except OSError as exc:
        return _failure([f"cannot read evaluation file: {exc.strerror or type(exc).__name__}"])

    with handle:
        try:
            for line_number, raw_line in enumerate(handle, start=1):
                prefix = f"line {line_number}: "
                try:
                    line = raw_line.decode("utf-8")
                    if not line.strip():
                        errors.append(prefix + "blank JSONL line")
                        continue
                    item = json.loads(
                        line, parse_constant=_reject_constant,
                        parse_float=_finite_float, object_pairs_hook=_unique_object,
                    )
                except UnicodeError:
                    errors.append(prefix + "invalid UTF-8")
                    continue
                except (ValueError, RecursionError) as exc:
                    detail = str(exc) if type(exc) is ValueError else "malformed JSON"
                    errors.append(prefix + detail)
                    continue
                if not isinstance(item, dict):
                    errors.append(prefix + "record must be a JSON object")
                    continue
                row_errors = []
                for field in _REQUIRED:
                    if field not in item:
                        row_errors.append(f"missing required field {field}")
                for field in ("task_id", "task_family"):
                    if field in item and not _text(item[field]):
                        row_errors.append(f"{field} must be a nonempty UTF-8 string")
                if "success" in item and type(item["success"]) is not bool:
                    row_errors.append("success must be a JSON boolean for one attempt")
                for field in ("completion_tokens", "tool_calls"):
                    if field in item and not _count(item[field]):
                        row_errors.append(f"{field} must be a nonnegative finite integer, not a boolean")
                if "split" in item and item["split"] != "test":
                    row_errors.append('split must be "test"')
                for field, length in _HASH_LENGTHS.items():
                    if field not in item:
                        continue
                    value = item[field]
                    if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-fA-F]{{{length}}}", value):
                        row_errors.append(f"{field} must contain exactly {length} hex characters")
                    elif field in shared_hashes and value.lower() != shared_hashes[field]:
                        row_errors.append(f"mixed {field} values are not comparable")
                    else:
                        shared_hashes[field] = value.lower()
                task_id = item.get("task_id")
                if _text(task_id):
                    if task_id in seen_ids:
                        row_errors.append(
                            f"duplicate task_id from line {seen_ids[task_id]}; "
                            "pass@1 requires one preselected attempt per task"
                        )
                    else:
                        seen_ids[task_id] = line_number
                if row_errors:
                    errors.extend(prefix + message for message in row_errors)
                else:
                    records.append(item)
        except OSError as exc:
            errors.append(f"cannot finish reading evaluation file: {exc.strerror or type(exc).__name__}")
    if not records:
        errors.append("no valid evaluation records")
    if errors:
        return _failure(errors)

    families: dict[str, list[dict]] = {}
    for item in records:
        families.setdefault(item["task_family"], []).append(item)
    family_metrics = {}
    for name, members in sorted(families.items()):
        correct = sum(item["success"] for item in members)
        family_metrics[name] = {
            "task_count": len(members),
            "correct": correct,
            "pass_at_1": correct / len(members),
            "pass_at_1_ci95": _wilson_interval(correct, len(members)),
        }
    total = len(records)
    correct = sum(item["success"] for item in records)
    return {
        "ok": True,
        "task_count": total,
        "correct": correct,
        "pass_at_1": correct / total,
        "pass_at_1_ci95": _wilson_interval(correct, total),
        "macro_task_family_pass_at_1": math.fsum(
            metrics["pass_at_1"] for metrics in family_metrics.values()
        ) / len(family_metrics),
        "family_metrics": family_metrics,
        "mean_completion_tokens": sum(item["completion_tokens"] for item in records) / total,
        "mean_tool_calls": sum(item.get("tool_calls", 0) for item in records) / total,
        "errors": [],
    }
