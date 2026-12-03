"""Pinned MBPP admission, without executing any dataset-supplied Python.

This is a small historical coding baseline, not evidence of novel-task or
multi-turn generalization. Reference code and tests may already be present in
model pretraining data. The official split is preserved except for explicitly
quarantined cross-split duplicates; the resulting protocol is named separately.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
import urllib.error
import urllib.request
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

from .data import audit_dataset
from .provenance import canonical_sha256, file_sha256

PROTOCOL = "mbpp-sanitized-official-splits-dedup-v1"
_SPLITS = ("train", "dev", "test")
_PRIORITY = {"train": 0, "dev": 1, "test": 2}
_MAX_BYTES = 16 * 1024 * 1024


def _source_errors(config: Any) -> list[str]:
    if not isinstance(config, dict):
        return ["source config must be an object"]
    errors = []
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        errors.append("source schema_version must be 1")
    revision = config.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        errors.append("source revision must be an immutable Git commit")
    expected_url = (
        "https://raw.githubusercontent.com/google-research/google-research/"
        f"{revision}/mbpp/sanitized-mbpp.json"
    )
    if config.get("url") != expected_url:
        errors.append("only the pinned official MBPP raw URL is accepted")
    if (
        config.get("repository") != "google-research/google-research"
        or config.get("path") != "mbpp/sanitized-mbpp.json"
    ):
        errors.append("unexpected source repository/path")
    digest = config.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        errors.append("source sha256 must be a 64-character digest")
    if config.get("license") != "CC-BY-4.0":
        errors.append("MBPP dataset license must be CC-BY-4.0")
    attribution = config.get("attribution")
    if not isinstance(attribution, dict) or any(
        not isinstance(attribution.get(k), str) or not attribution[k].strip()
        for k in ("title", "creators", "source_page", "license_url", "modifications")
    ):
        errors.append(
            "source attribution must retain title, creators, source, license, and modifications"
        )
    if type(config.get("expected_records")) is not int or config["expected_records"] < 1:
        errors.append("expected_records must be a positive integer")
    counts = config.get("expected_split_counts")
    if not isinstance(counts, dict) or set(counts) != {"train", "dev", "test", "prompt"}:
        errors.append("expected_split_counts must include train/dev/test/prompt")
    elif any(type(x) is not int or x < 0 for x in counts.values()):
        errors.append("expected split counts must be nonnegative integers")
    elif (
        type(config.get("expected_records")) is int
        and sum(counts.values()) != config["expected_records"]
    ):
        errors.append("expected split counts do not sum to expected_records")
    return errors


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, "redirect forbidden for pinned source", headers, fp
        )


def fetch_mbpp(source_config: dict, destination: Path) -> dict:
    """Download only the configured immutable HTTPS source and verify its bytes.

    A same-directory temporary file is linked into place only after verification;
    exclusive hard-link creation prevents races from overwriting an existing path.
    """
    config = source_config
    errors = _source_errors(config)
    if errors:
        return {"ok": False, "errors": errors}
    path = Path(destination)
    if path.exists() or path.is_symlink():
        return {"ok": False, "errors": ["download destination already exists"]}
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(config["url"], headers={"User-Agent": "PostTrainLab/0.2"})
        opener = urllib.request.build_opener(_NoRedirects())
        digest = hashlib.sha256()
        size = 0
        with opener.open(request, timeout=30) as response:
            if response.geturl() != config["url"]:
                raise ValueError("unexpected source URL after download")
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=".mbpp-download-", delete=False
            ) as handle:
                temporary = Path(handle.name)
                while True:
                    block = response.read(64 * 1024)
                    if not block:
                        break
                    size += len(block)
                    if size > _MAX_BYTES:
                        raise ValueError("source exceeds 16 MiB download limit")
                    handle.write(block)
                    digest.update(block)
        if digest.hexdigest() != config["sha256"]:
            raise ValueError("download SHA256 does not match the pinned source")
        os.link(temporary, path)
        return {
            "ok": True,
            "path": str(path),
            "bytes": size,
            "sha256": digest.hexdigest(),
            "errors": [],
        }
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return {"ok": False, "errors": [f"download failed: {type(exc).__name__}: {exc}"]}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _strict_object(pairs: list[tuple[str, Any]]) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def _no_constant(value: str) -> None:
    raise ValueError("nonstandard JSON constant")


def _nonempty(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _split(task_id: int) -> str:
    if task_id <= 10:
        return "prompt"
    if task_id <= 510:
        return "test"
    if task_id <= 600:
        return "dev"
    return "train"


def _load_source(raw_path: Path, config: dict) -> tuple[list[dict], dict[str, int]]:
    with raw_path.open("rb") as handle:
        raw = handle.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("source exceeds 16 MiB admission limit")
    if hashlib.sha256(raw).hexdigest() != config["sha256"]:
        raise ValueError("raw SHA256 mismatch; no source records admitted")
    try:
        records = json.loads(raw, object_pairs_hook=_strict_object, parse_constant=_no_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError("source must be a strict JSON array") from exc
    if not isinstance(records, list) or len(records) != config["expected_records"]:
        raise ValueError("source record count/array type differs from pinned config")
    seen: set[int] = set()
    counts = {k: 0 for k in (*_SPLITS, "prompt")}
    for row in records:
        if not isinstance(row, dict):
            raise TypeError("source row must be an object")
        task_id = row.get("task_id")
        if type(task_id) is not int or not 1 <= task_id <= 974 or task_id in seen:
            raise ValueError("source task IDs must be unique integers in 1..974")
        seen.add(task_id)
        for key in ("prompt", "code", "source_file"):
            if not _nonempty(row.get(key)):
                raise ValueError(f"task {task_id}: invalid {key}")
        for key in ("test_list", "test_imports"):
            values = row.get(key)
            if not isinstance(values, list) or any(not _nonempty(v) for v in values):
                raise ValueError(f"task {task_id}: invalid {key}")
        if not row["test_list"]:
            raise ValueError(f"task {task_id}: test_list must not be empty")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(row["code"])
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ValueError(f"task {task_id}: reference code is not parseable Python") from exc
        counts[_split(task_id)] += 1
    if counts != config["expected_split_counts"]:
        raise ValueError("source split counts differ from pinned config")
    return sorted(records, key=lambda r: r["task_id"]), counts


def _decontaminate(records: list[dict]) -> tuple[list[dict], list[dict], list[str]]:
    """Use transitive components, preserving the highest-priority split in each."""
    parents = {r["task_id"]: r["task_id"] for r in records}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row in records:
        prompt = " ".join(unicodedata.normalize("NFKC", row["prompt"]).casefold().split())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            normalized_code = ast.dump(ast.parse(row["code"]), include_attributes=False)
        for kind, value in (("normalized_prompt", prompt), ("ast_code", normalized_code)):
            buckets[(kind, hashlib.sha256(value.encode("utf-8")).hexdigest())].append(
                row["task_id"]
            )
    for ids in buckets.values():
        for other in ids[1:]:
            parents[find(other)] = find(ids[0])
    components: dict[int, list[int]] = defaultdict(list)
    for key in parents:
        components[find(key)].append(key)
    reasons: dict[int, set[str]] = defaultdict(set)
    same_split_duplicates = []
    for (kind, _), ids in buckets.items():
        if len(ids) < 2:
            continue
        reasons[find(ids[0])].add(kind)
        if len({_split(k) for k in ids}) == 1:
            same_split_duplicates.append((kind, ids))
    removed = set()
    quarantine = []
    for component, ids in components.items():
        priority = max(_PRIORITY[_split(i)] for i in ids)
        keep_ids = sorted(i for i in ids if _PRIORITY[_split(i)] == priority)
        for task_id in sorted(ids):
            if task_id not in keep_ids:
                removed.add(task_id)
                quarantine.append(
                    {
                        "task_id": task_id,
                        "split": _split(task_id),
                        "reasons": sorted(reasons[component]),
                        "retained_reference_ids": keep_ids,
                        "rule": "transitive_component_test_over_dev_over_train",
                    }
                )
    notes = []
    for kind, ids in same_split_duplicates:
        disposition = (
            "quarantined through cross-split component" if removed.intersection(ids) else "retained"
        )
        notes.append(f"same-split {kind} duplicate IDs {disposition}: {sorted(ids)}")
    return (
        [r for r in records if r["task_id"] not in removed],
        sorted(quarantine, key=lambda r: r["task_id"]),
        sorted(notes),
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            )


def import_mbpp(raw_path: Path, output_dir: Path, source_config: dict) -> dict:
    """Admit pinned MBPP bytes into a new directory or return an explicit error.

    Validation and overlap analysis finish before creating the output directory.
    No supplied Python is executed. Tests/imports remain separate from SFT rows.
    A failed emission cleans only the directory exclusively created by this call.
    """
    errors = _source_errors(source_config)
    if errors:
        return {"ok": False, "errors": errors}
    raw_path, output_dir = Path(raw_path), Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        return {"ok": False, "errors": ["admission output directory already exists"]}
    created = False
    try:
        records, original_counts = _load_source(raw_path, source_config)
        excluded = [r["task_id"] for r in records if _split(r["task_id"]) == "prompt"]
        eligible = [r for r in records if _split(r["task_id"]) != "prompt"]
        admitted, quarantine, notes = _decontaminate(eligible)
        by_split = {
            split: [r for r in admitted if _split(r["task_id"]) == split] for split in _SPLITS
        }
        if any(not rows for rows in by_split.values()):
            raise ValueError("all train/dev/test partitions must remain nonempty after quarantine")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(mode=0o700)
        created = True
        (output_dir / "verifiers").mkdir(mode=0o700)
        files = {}
        source = {
            key: source_config[key]
            for key in ("repository", "path", "revision", "url", "sha256", "license")
        }
        for split, rows in by_split.items():
            converted = [
                {
                    "id": f"mbpp:{r['task_id']}",
                    "task_family": "python_code",
                    "split": split,
                    "prompt": r["prompt"],
                    "answer": r["code"],
                    "source": {
                        "uri": source["url"],
                        "revision": source["revision"],
                        "license": source["license"],
                    },
                    "group_id": f"mbpp:{r['task_id']}",
                    "synthetic": False,
                    "fixture": False,
                    "upstream_task_id": r["task_id"],
                    "upstream_source_file": r["source_file"],
                }
                for r in rows
            ]
            verifier = [
                {
                    "id": f"mbpp:{r['task_id']}",
                    "task_id": r["task_id"],
                    "split": split,
                    "test_list": r["test_list"],
                    "test_imports": r["test_imports"],
                }
                for r in rows
            ]
            for relative, content, role in (
                (f"{split}.jsonl", converted, "sft_records"),
                (f"verifiers/{split}.jsonl", verifier, "verifier"),
            ):
                _write_jsonl(output_dir / relative, content)
                files[relative] = {
                    "sha256": file_sha256(output_dir / relative),
                    "records": len(content),
                    "split": split,
                    "role": role,
                }
        _write_jsonl(output_dir / "quarantine.jsonl", quarantine)
        files["quarantine.jsonl"] = {
            "sha256": file_sha256(output_dir / "quarantine.jsonl"),
            "records": len(quarantine),
            "role": "quarantine",
        }
        audit = audit_dataset([output_dir / f"{s}.jsonl" for s in _SPLITS], {"CC-BY-4.0"})
        if not audit["ok"]:
            raise ValueError("converted dataset failed the independent Phase 0 admission audit")
        # Paths in persistent provenance are portable and relative to this manifest.
        for entry in audit["files"]:
            entry["path"] = Path(entry["path"]).name
        audit["warnings"] = [w.replace(str(output_dir) + os.sep, "") for w in audit["warnings"]]
        manifest = {
            "schema_version": 1,
            "kind": "dataset_admission",
            "protocol": PROTOCOL,
            "ok": True,
            "fixture": False,
            "synthetic": False,
            "source": source,
            "source_record_count": len(records),
            "source_split_counts": original_counts,
            "split_counts": {k: len(v) for k, v in by_split.items()},
            "excluded_prompt_ids": excluded,
            "quarantined": quarantine,
            "warnings": notes,
            "output_files": files,
            "data_audit": audit,
            "attribution": source_config.get("attribution", {}),
            "limitations": [
                "historical public coding baseline; pretraining contamination not excluded",
                "exact normalized prompt and AST-code checks do not detect semantic paraphrases",
                "dataset tests are stored separately but are not secret from the public internet",
                "no reference solution or generated solution was executed during admission",
            ],
        }
        manifest["manifest_id"] = canonical_sha256(manifest)
        with (output_dir / "admission_manifest.json").open("x", encoding="utf-8") as handle:
            handle.write(
                json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                + "\n"
            )
        return manifest
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        if created:
            shutil.rmtree(output_dir)
        return {"ok": False, "errors": [f"admission failed: {type(exc).__name__}: {exc}"]}
