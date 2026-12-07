"""Bind an SFT invocation to admitted inputs without exposing held-out answers.

The admission manifest is an auditable claim, not a substitute for inspecting the
original source. This launcher checks its self-hash and the actual train/dev
files. It retains the declared test fingerprint without opening the test file;
independent evaluation must verify that fingerprint before using held-out data.
Optional training dependencies are imported only inside ``launch_sft`` through
the lightweight SFT module, whose validation path does not load a model.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .data import audit_dataset
from .provenance import canonical_sha256, file_sha256


_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_HASH = re.compile(r"[0-9a-f]{64}\Z")


def _object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError("non-finite JSON value")


def _read_hashed(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    result = json.loads(raw.decode("utf-8"),
                        object_pairs_hook=_object, parse_constant=_constant)
    if not isinstance(result, dict):
        raise ValueError("input must be a JSON object")
    canonical_sha256(result)  # Reject overflowed JSON numbers, too.
    return result, hashlib.sha256(raw).hexdigest()


def _read(path: Path) -> dict:
    return _read_hashed(path)[0]


def _environment() -> dict:
    packages = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            packages[name] = distribution.version
    return {"python": platform.python_version(), "packages": dict(sorted(packages.items()))}


def _contained(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("admission file paths must be nonempty relative strings")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("admission file path escapes its directory")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("admission file resolves outside its directory")
    return resolved


def _admitted_splits(manifest: dict, root: Path) -> dict:
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("unsupported admission schema_version")
    if manifest.get("kind") != "dataset_admission" or manifest.get("ok") is not True:
        raise ValueError("a successful dataset_admission manifest is required")
    if manifest.get("fixture") is not False:
        raise ValueError("the training launcher does not admit software fixtures")
    claimed_id = manifest.get("manifest_id")
    identity = dict(manifest)
    identity.pop("manifest_id", None)
    if not isinstance(claimed_id, str) or claimed_id != canonical_sha256(identity):
        raise ValueError("admission manifest self-hash mismatch")
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("admission source must be an object")
    for name, expression in (("revision", _COMMIT), ("sha256", _HASH)):
        if not isinstance(source.get(name), str) or not expression.fullmatch(source[name]):
            raise ValueError(f"admission source.{name} must be immutable")
    for name in ("repository", "path", "url", "license"):
        if not isinstance(source.get(name), str) or not source[name].strip():
            raise ValueError(f"admission source.{name} is required")
    if not isinstance(manifest.get("data_audit"), dict) or manifest["data_audit"].get("ok") is not True:
        raise ValueError("admission must include a successful data audit")
    output_files = manifest.get("output_files")
    counts = manifest.get("split_counts")
    if not isinstance(output_files, dict) or not isinstance(counts, dict):
        raise ValueError("admission output_files and split_counts must be objects")
    selected = {}
    used_paths = set()
    for relative, details in output_files.items():
        path = _contained(root, relative)
        if not isinstance(details, dict):
            raise ValueError("admission file metadata must be an object")
        if details.get("role") != "sft_records":
            continue
        split = details.get("split")
        if not isinstance(split, str) or split not in {"train", "dev", "test"}:
            raise ValueError("unknown SFT data split")
        if split in selected or path in used_paths:
            raise ValueError("train/dev/test must have distinct file paths and metadata")
        digest = details.get("sha256")
        if not isinstance(digest, str) or not _HASH.fullmatch(digest):
            raise ValueError("each SFT split needs a SHA256 fingerprint")
        count = details.get("records")
        if type(count) is not int or count <= 0 or type(counts.get(split)) is not int or count != counts[split]:
            raise ValueError("split record counts must be positive matching integers")
        selected[split] = {"path": path, "sha256": digest, "records": count}
        used_paths.add(path)
    if set(selected) != {"train", "dev", "test"}:
        raise ValueError("admission must declare separate train, dev, and test records")
    return selected


def _check_consumed_rows(selected: dict, source: dict, licenses: set[str]) -> dict:
    audit = audit_dataset([selected["train"]["path"], selected["dev"]["path"]], licenses)
    if not audit["ok"]:
        raise ValueError("train/dev admission failed: " + "; ".join(audit["errors"]))
    if audit["fixture_records"]:
        raise ValueError("software fixture rows cannot enter a real-data SFT run")
    for split in ("train", "dev"):
        expected = selected[split]
        count = 0
        with expected["path"].open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line, object_pairs_hook=_object, parse_constant=_constant)
                if row["split"] != split:
                    raise ValueError(f"{split} file contains a different split")
                if row["source"]["revision"] != source["revision"] or row["source"]["license"] != source["license"]:
                    raise ValueError(f"{split} row provenance differs from its admission source")
                count += 1
        if count != expected["records"]:
            raise ValueError(f"{split} row count differs from admission metadata")
    return audit


def _input_changes(tracked: dict[Path, str]) -> list[str]:
    errors = []
    for path, digest in tracked.items():
        try:
            if file_sha256(path) != digest:
                errors.append(f"input changed since validation: {path.name}")
        except OSError:
            errors.append(f"input disappeared since validation: {path.name}")
    return errors


def _postflight(tracked: dict[Path, str], code_revision: str) -> list[str]:
    errors = _input_changes(tracked)
    try:
        from .cli import code_checkout
        head, dirty = code_checkout()
        if head != code_revision or dirty:
            errors.append("source checkout changed during training")
    except Exception as exc:
        errors.append(f"could not recheck source checkout: {type(exc).__name__}")
    return errors


def launch_sft(config_path: Path, admission_manifest_path: Path, output_dir: Path,
               *, check_only: bool = False, repair_export_path: Path | None = None,
               repair_run_path: Path | None = None) -> dict:
    """Validate, optionally invoke SFT, then bind its result to unchanged inputs.

    A successful check-only result never executes training or creates the run
    directory. A failed invocation can have performed partial training; its
    ``training_executed`` is taken from the trainer's persisted failure report,
    or left unknown (null), never invented as a completed run.
    """
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "sft_launch", "ok": False,
        "status": "validation_failed", "training_executed": False,
        "training_attempted": False, "model_quality_evaluated": False,
        "check_only": check_only, "errors": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        config_path = Path(config_path).resolve()
        manifest_path = Path(admission_manifest_path).resolve()
        output_dir = Path(output_dir).resolve()
        if output_dir.exists():
            raise ValueError("output directory already exists; use a new run directory")
        config, config_hash = _read_hashed(config_path)
        manifest, manifest_hash = _read_hashed(manifest_path)
        from .sft import validate_sft_config, run_sft
        config_errors = validate_sft_config(config)
        if config_errors:
            raise ValueError("invalid SFT config: " + "; ".join(config_errors))
        variant = config.get("sft_variant", "admitted_single_turn")
        repair = variant == "repair_final_assistant"
        if repair and (repair_export_path is None or repair_run_path is None):
            raise ValueError("repair SFT requires both its exported examples and source repair run")
        if not repair and (repair_export_path is not None or repair_run_path is not None):
            raise ValueError("repair inputs require config.sft_variant=repair_final_assistant")
        selected = _admitted_splits(manifest, manifest_path.parent)
        licenses = set(config["allowed_data_licenses"])
        if manifest["source"]["license"] not in licenses:
            raise ValueError("admitted source license is not allowed by the training config")
        tracked = {config_path: config_hash, manifest_path: manifest_hash}
        for split in ("train", "dev"):
            entry = selected[split]
            actual = file_sha256(entry["path"])
            if actual != entry["sha256"]:
                raise ValueError(f"{split} file fingerprint differs from admission")
            tracked[entry["path"]] = actual
        audit = _check_consumed_rows(selected, manifest["source"], licenses)
        repair_lineage = None
        if repair:
            from .repair_training import inspect_repair_training_inputs
            _, _, _, repair_lineage, repair_plan = inspect_repair_training_inputs(
                Path(repair_export_path), Path(repair_run_path), selected["train"]["path"], selected["dev"]["path"],
                allowed_licenses=licenses, evidence_level="real_data_sft", admission_path=manifest_path,
            )
            tracked.update({path: digest for path, (_, digest) in repair_plan.items()})
        from .cli import code_checkout
        head, dirty = code_checkout()
        if dirty or not isinstance(head, str) or not _COMMIT.fullmatch(head):
            raise ValueError("training requires a clean committed PostTrainLab checkout")
        environment = _environment()
        identity = {
            "code_revision": head, "config_sha256": tracked[config_path],
            "admission_sha256": tracked[manifest_path], "admission_id": manifest["manifest_id"],
            "data": {split: {"sha256": selected[split]["sha256"], "records": selected[split]["records"]}
                     for split in ("train", "dev", "test")},
            "model": copy.deepcopy(config["model"]), "environment": environment,
            "sft_variant": variant,
        }
        if repair:
            identity["repair_sft"] = repair_lineage
        report.update(identity=identity, run_identity=canonical_sha256(identity),
                      train_dev_audit=audit, test_contents_opened=False,
                      held_out_fingerprint_verified=False,
                      verification_scope="config, admission self-hash, and train/dev bytes and schemas; test fingerprint retained only")
        preflight_changes = _input_changes(tracked)
        if preflight_changes:
            raise ValueError("; ".join(preflight_changes))
        if check_only:
            report.update(ok=True, status="validated")
            return report
        report.update(training_attempted=True, training_executed=None, status="running")
        trainer_result = None
        invocation_errors = []
        try:
            repair_kwargs = ({"repair_export_path": repair_export_path, "repair_run_path": repair_run_path,
                              "repair_admission_path": manifest_path} if repair else {})
            trainer_result = run_sft(config, selected["train"]["path"], selected["dev"]["path"], output_dir,
                                     **repair_kwargs)
        except Exception as exc:
            invocation_errors.append(f"training invocation failed: {type(exc).__name__}: {exc}")
            failure_path = output_dir / "sft_result.json"
            if failure_path.is_file():
                try:
                    trainer_result = _read(failure_path)
                except (OSError, ValueError):
                    invocation_errors.append("trainer failure report is unreadable")
        changed = _postflight(tracked, head)
        if isinstance(trainer_result, dict):
            report["trainer_result"] = trainer_result
            report["training_executed"] = trainer_result.get("training_executed")
        else:
            invocation_errors.append("trainer did not produce a result object")
        if not invocation_errors and (
            trainer_result.get("status") != "completed"
            or trainer_result.get("training_executed") is not True
            or type(trainer_result.get("global_step")) is not int
            or trainer_result["global_step"] < 1
        ):
            invocation_errors.append("trainer did not verify a completed optimizer step")
        if not invocation_errors and repair:
            try:
                from .repair_training import validate_repair_training_lineage
                validate_repair_training_lineage(output_dir, trainer_result, identity)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                invocation_errors.append(f"repair trainer lineage verification failed: {type(exc).__name__}: {exc}")
        report["errors"] = invocation_errors + changed
        report["ok"] = not report["errors"]
        report["status"] = "invalidated" if changed else ("completed" if report["ok"] else "failed")
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        if output_dir.is_dir():
            try:
                rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
                with (output_dir / "training_run.json").open("x", encoding="utf-8") as handle:
                    handle.write(rendered)
            except (OSError, ValueError, TypeError) as exc:
                report["errors"].append(f"cannot persist launch report: {type(exc).__name__}")
                report.update(ok=False, status="failed")
        elif report["ok"]:
            report["errors"].append("trainer returned success without a run directory")
            report.update(ok=False, status="failed")
        return report
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report.update(ok=False, status="validation_failed" if not report["training_attempted"] else "failed")
        return report
