"""Freeze full-program repair tasks without exposing terminal scoring assertions.

The first source assertion is public feedback. Every remaining assertion is
retained by the controller for one terminal evaluation. These are historical
public MBPP assertions, not a new private benchmark or a contamination claim.
The complete source bundle is copied unchanged so the partition can be rebuilt
and checked by the controller. Public-only loading intentionally does not open
either source verifiers or final verifiers; it verifies public consistency but
cannot independently prove the partition without those controller-only bytes.
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

from .code_eval import (
    _candidate_names_from_prompt, _digest, _integer, _jsonl, _self_hash,
    _text, _write_json, _write_jsonl, load_eval_bundle,
)
from .ingestion import _split
from .provenance import canonical_sha256, file_sha256
from .rl_data import load_rl_bundle
from .training_run import _contained, _input_changes, _read_hashed
from .verifier import validate_verifier


_SCOPE = (
    "derived multi-turn full-program repair protocol; historical public assertions "
    "partitioned into public feedback and controller-only terminal scoring"
)
_WARNINGS = [
    "Controller-only assertions were public upstream; this is not a private or contamination-free benchmark.",
    "Duplicate assertions within the terminal partition are retained and counted; assertion counts do not imply independent tests.",
    "Public-only loading does not verify the assertion partition against controller-only source bytes.",
    "An environment bundle supplies neither model-quality evidence nor behavior log probabilities for RL.",
]
_SOURCE_KINDS = {
    "frozen_rl_train_bundle": "rl_manifest.json",
    "frozen_code_eval_bundle": "bundle_manifest.json",
}
_PUBLIC_FIELDS = {
    "task_id", "task_family", "split", "prompt", "public_tests", "public_imports",
    "candidate_names", "task_sha256",
}
_PROTOCOL_CONSTANTS = {
    "kind": "code_repair_protocol",
    "environment": "full_program_revision_v1",
    "feedback_policy": "public_status_counts_v1",
    "public_test_policy": "first_assertion_v1",
    "final_test_policy": "remaining_assertions_once_after_stop_v1",
}
_PROTOCOL_INTEGERS = {
    "max_turns", "max_public_tool_calls", "max_new_tokens_per_turn",
    "max_generated_tokens", "max_prompt_tokens",
}
_MANIFEST_FIELDS = {
    "schema_version", "kind", "ok", "fixture", "evidence_level", "split", "train_only",
    "dev_content_consumed", "test_content_consumed", "model_quality_evaluated",
    "rl_training_ready", "scope", "warnings", "task_count", "task_ids", "protocol",
    "protocol_sha256", "sandbox", "sandbox_sha256", "source_bundle", "source_files",
    "files", "partition", "bundle_id",
}


def validate_repair_protocol(protocol: Any) -> list[str]:
    """Validate only the repair contract; the sandbox is inherited from source."""
    if not isinstance(protocol, dict):
        return ["repair protocol must be an object"]
    fields = {"schema_version", "max_episode_seconds"} | set(_PROTOCOL_CONSTANTS) | _PROTOCOL_INTEGERS
    errors = []
    if set(protocol) != fields:
        errors.append("repair protocol must contain exactly the documented fields")
    if type(protocol.get("schema_version")) is not int or protocol["schema_version"] != 1:
        errors.append("repair protocol schema_version must be 1")
    for name, value in _PROTOCOL_CONSTANTS.items():
        if protocol.get(name) != value:
            errors.append(f"repair protocol {name} must be {value}")
    for name in sorted(_PROTOCOL_INTEGERS):
        if not _integer(protocol.get(name), 1):
            errors.append(f"repair protocol {name} must be a positive integer")
    seconds = protocol.get("max_episode_seconds")
    try:
        valid_seconds = type(seconds) in (int, float) and math.isfinite(seconds) and 0 < seconds <= 86400
    except OverflowError:
        valid_seconds = False
    if not valid_seconds:
        errors.append("repair protocol max_episode_seconds must be finite and in (0, 86400]")
    return errors


def _bundle_file(root: Path, relative: str) -> Path:
    """Declared paths must remain literal regular files when snapshot-copied."""
    target = _contained(root, relative)
    cursor = root
    for component in Path(relative).parts:
        cursor = cursor / component
        if cursor.is_symlink():
            raise ValueError("repair bundle files/directories cannot be symlinks")
    return target


def _source_metadata(source: dict, public: list[dict]) -> None:
    """Add strict split/provenance checks to the original evaluation reader."""
    if source["fixture"]:
        return
    identity = source.get("source")
    if (not isinstance(identity, dict)
            or identity.get("repository") != "google-research/google-research"
            or identity.get("path") != "mbpp/sanitized-mbpp.json"
            or not isinstance(identity.get("revision"), str)
            or not re.fullmatch(r"[0-9a-f]{40}", identity["revision"])
            or not _digest(identity.get("sha256")) or identity.get("license") != "CC-BY-4.0"
            or identity.get("url") != (
                "https://raw.githubusercontent.com/google-research/google-research/"
                + identity["revision"] + "/mbpp/sanitized-mbpp.json")):
        raise ValueError("repair source must retain immutable official MBPP identity and license")
    for row in public:
        match = re.fullmatch(r"mbpp:([0-9]+)", row["task_id"])
        if (not match or not 11 <= int(match.group(1)) <= 974
                or row["task_id"] != f"mbpp:{int(match.group(1))}"
                or _split(int(match.group(1))) != source["split"]):
            raise ValueError("repair source task ID does not belong to its official split")


def _load_source(path: Path, *, allow_fixture: bool, include_private: bool):
    raw, digest = _read_hashed(path)
    _bundle_file(path.parent, "public_tasks.jsonl")
    if include_private:
        _bundle_file(path.parent, "verifiers.jsonl")
    kind = raw.get("kind")
    if kind == "frozen_rl_train_bundle":
        source, public, private = load_rl_bundle(path, allow_fixture=allow_fixture,
                                                include_private=include_private)
    elif kind == "frozen_code_eval_bundle":
        source, public, private = load_eval_bundle(path, include_private=include_private)
        if source["fixture"] and not allow_fixture:
            raise ValueError("software-fixture repair sources require explicit allow_fixture")
    else:
        raise ValueError("repair source must be a frozen RL train or code evaluation bundle")
    _source_metadata(source, public)
    if source != raw or file_sha256(path) != digest:
        raise ValueError("source manifest changed during validation")
    return source, public, private, digest


def _partition(public: list[dict], private: list[dict]) -> tuple[list[dict], list[dict]]:
    public_output, final_output = [], []
    if len(public) != len(private):
        raise ValueError("source task/verifier count differs")
    for task, verifier in zip(public, private, strict=True):
        tests = verifier.get("test_list")
        if (verifier.get("task_id") != task["task_id"] or verifier.get("split") != task["split"]
                or not isinstance(tests, list) or len(tests) < 2
                or any(not _text(test) for test in tests)):
            raise ValueError(f"repair task {task['task_id']} requires at least two source assertions")
        # Keep duplicates entirely within the terminal partition unchanged so
        # upstream task coverage and bytes remain intact. They are counted in
        # metadata and never described as independent tests. A repeated public
        # assertion in the terminal set would cross the feedback boundary.
        if tests[0] in tests[1:]:
            raise ValueError(f"repair task {task['task_id']} has a public/final duplicate assertion")
        names = _candidate_names_from_prompt(task["prompt"])
        if verifier.get("candidate_names") != names:
            raise ValueError("repair source candidate names differ from the public interface")
        imports = verifier.get("test_imports")
        for subset in (tests[:1], tests[1:]):
            errors = validate_verifier(subset, imports, candidate_names=names)
            if errors:
                raise ValueError("unsupported repair verifier partition: " + "; ".join(errors))
        row = {key: task[key] for key in ("task_id", "task_family", "split", "prompt")}
        row.update(public_tests=tests[:1], public_imports=imports, candidate_names=names)
        row["task_sha256"] = canonical_sha256(row)
        public_output.append(row)
        final_output.append({"task_id": task["task_id"], "split": task["split"],
                             "final_tests": tests[1:], "final_imports": imports,
                             "candidate_names": names})
    return public_output, final_output


def _evidence_level(source: dict) -> str:
    if source["fixture"]:
        return "software_fixture"
    return "admitted_train_data" if source["split"] == "train" else "admitted_heldout_data"


def _partition_metadata(public: list[dict], private: list[dict]) -> dict:
    return {"public_test_policy": _PROTOCOL_CONSTANTS["public_test_policy"],
            "final_test_policy": _PROTOCOL_CONSTANTS["final_test_policy"],
            "public_assertion_count": len(public),
            "final_assertion_count": sum(len(row["final_tests"]) for row in private),
            "final_duplicate_assertions": sum(len(row["final_tests"]) - len(set(row["final_tests"]))
                                              for row in private)}


def prepare_repair_bundle(source_manifest_path: Path, protocol_path: Path, output_dir: Path,
                          *, allow_fixture: bool = False) -> dict:
    """Copy the entire source split and deterministically partition its assertions.

    Reject any unsupported/underspecified task rather than silently reducing
    coverage. An exception leaves no new output directory; existing output is
    never overwritten. Preparation does not execute candidate/reference code.
    """
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("repair bundle directory already exists")
    path = Path(source_manifest_path).resolve()
    protocol_path = Path(protocol_path).resolve()
    protocol, protocol_digest = _read_hashed(protocol_path)
    errors = validate_repair_protocol(protocol)
    if errors:
        raise ValueError("; ".join(errors))
    source, source_public, source_private, source_digest = _load_source(
        path, allow_fixture=allow_fixture, include_private=True)
    public, private = _partition(source_public, source_private)
    source_name = _SOURCE_KINDS[source["kind"]]
    source_files = {"source/" + source_name: source_digest}
    tracked = {path: source_digest, protocol_path: protocol_digest}
    copies = {"source/" + source_name: path}
    for name, info in source["files"].items():
        origin = _bundle_file(path.parent, name)
        tracked[origin] = info["sha256"]
        copies["source/" + name] = origin
        source_files["source/" + name] = info["sha256"]
    if _input_changes(tracked):
        raise ValueError("repair inputs changed before emission")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        (output / "source").mkdir(mode=0o700)
        for relative, origin in copies.items():
            target = output / relative
            with target.open("xb") as handle:
                handle.write(origin.read_bytes())
            if relative.endswith("verifiers.jsonl"):
                target.chmod(0o600)
            if file_sha256(target) != source_files[relative]:
                raise ValueError("source bundle changed during copy")
        public_hash = _write_jsonl(output / "public_tasks.jsonl", public)
        private_hash = _write_jsonl(output / "final_verifiers.jsonl", private)
        (output / "final_verifiers.jsonl").chmod(0o600)
        manifest = {
            "schema_version": 1, "kind": "frozen_code_repair_bundle", "ok": True,
            "fixture": source["fixture"], "evidence_level": _evidence_level(source),
            "split": source["split"], "train_only": source["split"] == "train",
            "dev_content_consumed": source["split"] == "dev",
            "test_content_consumed": source["split"] == "test",
            "model_quality_evaluated": False, "rl_training_ready": False,
            "scope": _SCOPE, "warnings": list(_WARNINGS),
            "task_count": len(public), "task_ids": [row["task_id"] for row in public],
            "protocol": protocol, "protocol_sha256": canonical_sha256(protocol),
            "sandbox": source["protocol"]["sandbox"],
            "sandbox_sha256": canonical_sha256(source["protocol"]["sandbox"]),
            "source_bundle": {"kind": source["kind"], "path": "source/" + source_name,
                              "sha256": source_digest, "bundle_id": source["bundle_id"]},
            "source_files": source_files,
            "files": {
                "public_tasks.jsonl": {"sha256": public_hash, "records": len(public), "role": "public_tasks"},
                "final_verifiers.jsonl": {"sha256": private_hash, "records": len(private), "role": "terminal_verifiers"},
            },
            "partition": _partition_metadata(public, private),
        }
        manifest["bundle_id"] = canonical_sha256(manifest)
        _write_json(output / "repair_manifest.json", manifest)
        if _input_changes(tracked):
            raise ValueError("repair inputs changed during emission")
        return manifest
    except BaseException:
        shutil.rmtree(output)
        raise


def load_repair_bundle(manifest_path: Path, *, allow_fixture: bool = False,
                       include_private: bool = True) -> tuple[dict, list[dict], list[dict] | None]:
    """Check the frozen bundle; full loading also reconstructs its partition."""
    path = Path(manifest_path).resolve()
    manifest, _ = _read_hashed(path)
    if (set(manifest) != _MANIFEST_FIELDS or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1 or manifest.get("kind") != "frozen_code_repair_bundle"
            or manifest.get("ok") is not True or type(manifest.get("fixture")) is not bool
            or manifest.get("split") not in ("train", "dev", "test")
            or manifest.get("train_only") is not (manifest["split"] == "train")
            or manifest.get("dev_content_consumed") is not (manifest["split"] == "dev")
            or manifest.get("test_content_consumed") is not (manifest["split"] == "test")
            or manifest.get("model_quality_evaluated") is not False
            or manifest.get("rl_training_ready") is not False
            or manifest.get("scope") != _SCOPE or manifest.get("warnings") != _WARNINGS):
        raise ValueError("a strict frozen code repair bundle is required")
    _self_hash(manifest, "bundle_id")
    if manifest["fixture"] and not allow_fixture:
        raise ValueError("software-fixture repair bundles require explicit allow_fixture")
    errors = validate_repair_protocol(manifest.get("protocol"))
    if errors or manifest.get("protocol_sha256") != canonical_sha256(manifest["protocol"]):
        raise ValueError("invalid repair protocol or fingerprint: " + "; ".join(errors))
    source_info = manifest.get("source_bundle")
    if (not isinstance(source_info, dict) or set(source_info) != {"kind", "path", "sha256", "bundle_id"}
            or source_info.get("kind") not in _SOURCE_KINDS
            or source_info.get("path") != "source/" + _SOURCE_KINDS[source_info["kind"]]
            or not _digest(source_info.get("sha256")) or not _digest(source_info.get("bundle_id"))):
        raise ValueError("invalid copied source manifest identity")
    source_path = _bundle_file(path.parent, source_info["path"])
    if file_sha256(source_path) != source_info["sha256"]:
        raise ValueError("copied source manifest fingerprint differs")
    source, source_public, source_private, source_digest = _load_source(
        source_path, allow_fixture=allow_fixture, include_private=include_private)
    expected_source = {source_info["path"]: source_digest,
                       **{"source/" + name: info["sha256"] for name, info in source["files"].items()}}
    if (source["kind"] != source_info["kind"] or source["bundle_id"] != source_info["bundle_id"]
            or manifest.get("source_files") != expected_source
            or manifest["fixture"] != source["fixture"] or manifest["split"] != source["split"]
            or manifest.get("evidence_level") != _evidence_level(source)
            or manifest.get("sandbox") != source["protocol"]["sandbox"]
            or manifest.get("sandbox_sha256") != canonical_sha256(source["protocol"]["sandbox"])):
        raise ValueError("repair source provenance, split or sandbox differs")
    if (not _integer(manifest.get("task_count"), 1) or manifest["task_count"] != source["task_count"]
            or manifest.get("task_ids") != source["task_ids"]):
        raise ValueError("repair requires the entire frozen source task set/order")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"public_tasks.jsonl", "final_verifiers.jsonl"}:
        raise ValueError("repair bundle requires separate public and terminal verifier files")
    for name, role in (("public_tasks.jsonl", "public_tasks"), ("final_verifiers.jsonl", "terminal_verifiers")):
        info = files[name]
        if (not isinstance(info, dict) or set(info) != {"sha256", "records", "role"}
                or info.get("role") != role or not _digest(info.get("sha256"))
                or type(info.get("records")) is not int or info["records"] != manifest["task_count"]):
            raise ValueError("invalid repair file metadata")
    public, _ = _jsonl(_bundle_file(path.parent, "public_tasks.jsonl"), files["public_tasks.jsonl"]["sha256"])
    if len(public) != len(source_public):
        raise ValueError("repair public task count differs")
    for row, original in zip(public, source_public, strict=True):
        if (set(row) != _PUBLIC_FIELDS
                or any(row.get(key) != original[key] for key in ("task_id", "task_family", "split", "prompt"))
                or row.get("candidate_names") != _candidate_names_from_prompt(original["prompt"])
                or not isinstance(row.get("public_tests"), list) or len(row["public_tests"]) != 1):
            raise ValueError("repair public task differs from its frozen source interface")
        _self_hash(row, "task_sha256")
        errors = validate_verifier(row["public_tests"], row.get("public_imports"), candidate_names=row["candidate_names"])
        if errors:
            raise ValueError("unsupported public repair assertion: " + "; ".join(errors))
    partition = manifest.get("partition")
    if (not isinstance(partition, dict) or set(partition) != {"public_test_policy", "final_test_policy", "public_assertion_count", "final_assertion_count", "final_duplicate_assertions"}
            or partition.get("public_test_policy") != _PROTOCOL_CONSTANTS["public_test_policy"]
            or partition.get("final_test_policy") != _PROTOCOL_CONSTANTS["final_test_policy"]
            or type(partition.get("public_assertion_count")) is not int
            or partition["public_assertion_count"] != len(public)
            or not _integer(partition.get("final_assertion_count"), len(public))
            or not _integer(partition.get("final_duplicate_assertions"))
            or partition["final_duplicate_assertions"] > partition["final_assertion_count"] - len(public)):
        raise ValueError("invalid repair assertion partition counts/policy")
    private = None
    if include_private:
        private, _ = _jsonl(_bundle_file(path.parent, "final_verifiers.jsonl"), files["final_verifiers.jsonl"]["sha256"])
        expected_public, expected_private = _partition(source_public, source_private)
        if (public != expected_public or private != expected_private
                or partition != _partition_metadata(expected_public, expected_private)):
            raise ValueError("repair assertion partition differs from the complete copied source")
    return manifest, public, private


def repair_bundle_files(manifest_path: Path, manifest: dict) -> dict[Path, str]:
    """Bind all public/controller-only bytes for a run's end-of-run recheck."""
    path = Path(manifest_path).resolve()
    current, digest = _read_hashed(path)
    if canonical_sha256(current) != canonical_sha256(manifest):
        raise ValueError("repair manifest changed between validation and input binding")
    tracked = {path: digest,
               **{_bundle_file(path.parent, name): info["sha256"] for name, info in manifest["files"].items()},
               **{_bundle_file(path.parent, name): sha for name, sha in manifest["source_files"].items()}}
    if _input_changes(tracked):
        raise ValueError("repair bundle changed between validation and input binding")
    return tracked
