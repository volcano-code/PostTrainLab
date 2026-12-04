"""Freeze verified reinforcement-learning tasks from admitted TRAIN bytes only.

The admission manifest is a claim with its own hash. This module validates that
claim, the exact train records and their verifier sidecar. It does not open dev
or test records/verifiers; their declared identities are retained for a later,
independent evaluation. Candidate source is parsed, never executed on the host.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import Any

from .code_eval import (
    _PROMPT, _PUBLIC_FIELDS, _candidate_names_from_prompt, _digest, _integer,
    _jsonl, _self_hash, _text, _write_json, _write_jsonl, public_signatures,
    validate_eval_protocol,
)
from .data import audit_dataset
from .ingestion import PROTOCOL, _split
from .provenance import canonical_sha256
from .training_run import _admitted_splits, _contained, _input_changes, _read_hashed
from .verifier import validate_verifier

_PRIVATE_FIELDS = {"task_id", "split", "test_list", "test_imports", "candidate_names"}
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_SCOPE = "train-only verified outcome rewards; no dev/test content consumed"


def _source_and_attribution(source: Any, attribution: Any) -> None:
    if (not isinstance(source, dict) or source.get("repository") != "google-research/google-research"
            or source.get("path") != "mbpp/sanitized-mbpp.json"
            or not isinstance(source.get("revision"), str) or not _REVISION.fullmatch(source["revision"])
            or not _digest(source.get("sha256")) or source.get("license") != "CC-BY-4.0"):
        raise ValueError("RL source must retain immutable official MBPP identity and CC-BY-4.0 license")
    expected_url = ("https://raw.githubusercontent.com/google-research/google-research/"
                    f"{source['revision']}/mbpp/sanitized-mbpp.json")
    if source.get("url") != expected_url:
        raise ValueError("RL source URL differs from its immutable repository/path/revision")
    if not isinstance(attribution, dict) or any(not _text(attribution.get(key)) for key in
                                               ("title", "creators", "source_page", "license_url", "modifications")):
        raise ValueError("RL admission must retain the dataset attribution and modification statement")


def _verifier_entries(admission: dict, root: Path, selected: dict) -> dict:
    """Validate all *metadata*, without reading any held-out file."""
    entries = {}
    paths = {item["path"] for item in selected.values()}
    for relative, details in admission["output_files"].items():
        if details.get("role") != "verifier":
            continue
        split = details.get("split")
        path = _contained(root, relative)
        if (split not in ("train", "dev", "test") or split in entries or path in paths
                or not _digest(details.get("sha256")) or type(details.get("records")) is not int
                or details["records"] != selected[split]["records"]):
            raise ValueError("all verifier splits need separate, fingerprinted, count-matched metadata")
        entries[split] = {"path": path, "sha256": details["sha256"], "records": details["records"]}
        paths.add(path)
    if set(entries) != {"train", "dev", "test"}:
        raise ValueError("admission must declare one verifier file for each split")
    return entries


def _public_and_private(rows: list[dict], verifiers: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    public, private = [], []
    for row in rows:
        verifier = verifiers[row["id"]]
        prompt = _PROMPT.format(description=row["prompt"],
                                signatures=public_signatures(row["answer"], verifier["test_list"]))
        names = _candidate_names_from_prompt(prompt)
        errors = validate_verifier(verifier["test_list"], verifier["test_imports"], candidate_names=names)
        if errors:
            raise ValueError(f"unsupported train verifier for {row['id']}: " + "; ".join(errors))
        task = {"task_id": row["id"], "task_family": row["task_family"], "split": "train", "prompt": prompt}
        task["task_sha256"] = canonical_sha256(task)
        public.append(task)
        private.append({"task_id": row["id"], "split": "train", "test_list": verifier["test_list"],
                        "test_imports": verifier["test_imports"], "candidate_names": names})
    return public, private


def _emit(output: Path, public: list[dict], private: list[dict], metadata: dict) -> dict:
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    try:
        public_hash = _write_jsonl(output / "public_tasks.jsonl", public)
        private_hash = _write_jsonl(output / "verifiers.jsonl", private)
        (output / "verifiers.jsonl").chmod(0o600)
        manifest = {
            **metadata, "schema_version": 1, "kind": "frozen_rl_train_bundle", "ok": True,
            "split": "train", "scope": _SCOPE, "train_only": True,
            "dev_content_consumed": False, "test_content_consumed": False,
            "model_quality_evaluated": False, "task_count": len(public),
            "task_ids": [row["task_id"] for row in public],
            "files": {
                "public_tasks.jsonl": {"sha256": public_hash, "records": len(public), "role": "public_tasks"},
                "verifiers.jsonl": {"sha256": private_hash, "records": len(private), "role": "train_verifiers"},
            },
            "prompt_template_sha256": hashlib.sha256(_PROMPT.encode()).hexdigest(),
            "public_interface_policy": "same signature-public interface as frozen code evaluation; no answer bodies, annotations, decorators, default values or assertions",
        }
        manifest["protocol_sha256"] = canonical_sha256(manifest["protocol"])
        manifest["bundle_id"] = canonical_sha256(manifest)
        _write_json(output / "rl_manifest.json", manifest)
        return manifest
    except BaseException:
        shutil.rmtree(output)
        raise


def _prepare_rl_inputs(admission_path: Path, protocol_path: Path) -> tuple[list[dict], list[dict], dict, dict[Path, str]]:
    """One read-only validation path shared by check-only and bundle emission."""
    admission_path, protocol_path = Path(admission_path).resolve(), Path(protocol_path).resolve()
    admission, admission_hash = _read_hashed(admission_path)
    protocol, protocol_hash = _read_hashed(protocol_path)
    errors = validate_eval_protocol(protocol)
    if errors:
        raise ValueError("; ".join(errors))
    selected = _admitted_splits(admission, admission_path.parent)
    if admission.get("protocol") != PROTOCOL or admission.get("synthetic") is not False:
        raise ValueError("RL admission must use the real MBPP official-splits deduplication protocol")
    _source_and_attribution(admission["source"], admission.get("attribution"))
    verifier_entries = _verifier_entries(admission, admission_path.parent, selected)
    entry, verifier_entry = selected["train"], verifier_entries["train"]
    rows, train_hash = _jsonl(entry["path"], entry["sha256"])
    private_rows, verifier_hash = _jsonl(verifier_entry["path"], verifier_entry["sha256"])
    if len(rows) != entry["records"] or len(private_rows) != entry["records"]:
        raise ValueError("complete admitted train records/verifiers are required")
    audit = audit_dataset([entry["path"]], {"CC-BY-4.0"})
    if not audit["ok"] or audit["fixture_records"] or audit["synthetic_records"]:
        raise ValueError("train records failed the real-source license/schema audit")
    private = {}
    for row in private_rows:
        upstream = row.get("task_id")
        if (type(upstream) is not int or not 601 <= upstream <= 974 or _split(upstream) != "train"
                or row.get("id") != f"mbpp:{upstream}" or row["id"] in private or row.get("split") != "train"
                or not isinstance(row.get("test_list"), list) or not row["test_list"]
                or not isinstance(row.get("test_imports"), list)
                or any(not _text(item) for item in row["test_list"] + row["test_imports"])):
            raise ValueError("private reward tasks must be unique official TRAIN IDs with nonempty assertions")
        private[row["id"]] = row
    if set(private) != {row["id"] for row in rows}:
        raise ValueError("complete train task and verifier identities differ")
    for row in rows:
        upstream = row.get("upstream_task_id")
        source = row["source"]
        if (type(upstream) is not int or not 601 <= upstream <= 974
                or row["id"] != f"mbpp:{upstream}" or row["split"] != "train"
                or row.get("fixture") is not False or row.get("synthetic") is not False
                or row.get("task_family") != "python_code"
                or source["uri"] != admission["source"]["url"]
                or source["revision"] != admission["source"]["revision"]
                or source["license"] != admission["source"]["license"]
                or upstream != private[row["id"]]["task_id"]):
            raise ValueError("train task ID/split/source differs from the admitted official TRAIN partition")
    public, private_output = _public_and_private(rows, private)
    tracked = {admission_path: admission_hash, protocol_path: protocol_hash,
               entry["path"]: train_hash, verifier_entry["path"]: verifier_hash}
    if _input_changes(tracked):
        raise ValueError("RL train inputs changed during preparation")
    metadata = {
        "fixture": False, "evidence_level": "admitted_train_data", "protocol": protocol,
        "source": admission["source"], "attribution": admission["attribution"],
        "admission_id": admission["manifest_id"], "admission_sha256": admission_hash,
        "admission_protocol": PROTOCOL, "source_split_sha256": train_hash,
        "source_verifiers_sha256": verifier_hash,
        "unconsumed_splits": {
            split: {"records": selected[split]["records"], "sha256": selected[split]["sha256"],
                    "verifiers_sha256": verifier_entries[split]["sha256"], "content_consumed": False}
            for split in ("dev", "test")
        },
        "warnings": [
            "Historical public coding TRAIN tasks may occur in pretraining; RL training reward is not a held-out quality score.",
            "Signature-public prompt policy is shared with evaluation; RL sampling settings belong to the separately frozen training config.",
            "Held-out identities are admission declarations only; their contents were not opened or revalidated here.",
        ],
    }
    return public, private_output, metadata, tracked


def preflight_rl_tasks(admission_path: Path, protocol_path: Path) -> dict:
    """Check the full TRAIN corpus/verifiers without writing or loading models.

    The returned identity contains hashes and task IDs, never candidate answers
    or private assertions. Declared dev/test identities are not content reads.
    """
    try:
        public, _, metadata, tracked = _prepare_rl_inputs(admission_path, protocol_path)
        return {
            "schema_version": 1, "kind": "rl_input_preflight", "ok": True,
            "status": "inputs_validated", "train_only": True,
            "dev_content_consumed": False, "test_content_consumed": False,
            "model_quality_evaluated": False, "task_count": len(public),
            "task_ids": [row["task_id"] for row in public],
            "admission_id": metadata["admission_id"],
            "source_split_sha256": metadata["source_split_sha256"],
            "source_verifiers_sha256": metadata["source_verifiers_sha256"],
            "unconsumed_splits": metadata["unconsumed_splits"],
            "tracked_sha256": {str(path): digest for path, digest in tracked.items()},
            "errors": [],
        }
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, RecursionError) as exc:
        return {"ok": False, "status": "validation_failed", "errors": [f"{type(exc).__name__}: {exc}"]}


def prepare_rl_tasks(admission_path: Path, protocol_path: Path, output_dir: Path) -> dict:
    """Freeze the entire admitted training partition; never select held-out tasks."""
    output = Path(output_dir)
    try:
        if output.exists() or output.is_symlink():
            raise ValueError("RL bundle directory already exists")
        public, private_output, metadata, _ = _prepare_rl_inputs(admission_path, protocol_path)
        return _emit(output, public, private_output, metadata)
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, RecursionError) as exc:
        return {"ok": False, "status": "validation_failed", "errors": [f"{type(exc).__name__}: {exc}"]}


def prepare_fixture_rl_tasks(output_dir: Path, tasks: list[dict], *, protocol: dict) -> dict:
    """Explicit software-fixture constructor; never claims admission or quality.

    Inputs: task_id, description, reference, test_list and optional test_imports.
    Actual tiny-model sampling may use this bundle, but it is not corpus evidence.
    """
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("RL fixture directory already exists")
    errors = validate_eval_protocol(protocol)
    if errors:
        raise ValueError("; ".join(errors))
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("fixture tasks must be nonempty")
    rows, private = [], {}
    for task in tasks:
        if (not isinstance(task, dict) or any(not _text(task.get(key)) for key in
                                             ("task_id", "description", "reference"))
                or not task["task_id"].startswith("fixture:") or task["task_id"] in private
                or task.get("split", "train") != "train"
                or not isinstance(task.get("test_list"), list) or not task["test_list"]
                or not isinstance(task.get("test_imports", []), list)
                or any(not _text(item) for item in task["test_list"] + task.get("test_imports", []))):
            raise ValueError("invalid explicit fixture train task")
        rows.append({"id": task["task_id"], "task_family": "python_code", "prompt": task["description"],
                     "answer": task["reference"]})
        private[task["task_id"]] = {"test_list": task["test_list"], "test_imports": task.get("test_imports", [])}
    public, private_output = _public_and_private(rows, private)
    identity = canonical_sha256(tasks)
    return _emit(output, public, private_output, {
        "fixture": True, "evidence_level": "software_fixture", "protocol": protocol,
        "source": {"kind": "software_fixture", "sha256": identity}, "attribution": {},
        "admission_id": None, "admission_sha256": None, "admission_protocol": None,
        "source_split_sha256": canonical_sha256(rows), "source_verifiers_sha256": canonical_sha256(private),
        "unconsumed_splits": {},
        "warnings": ["Explicit software fixture; no admitted corpus, held-out performance or model-quality claim."],
    })


def load_rl_bundle(manifest_path: Path, *, allow_fixture: bool = False,
                   include_private: bool = True) -> tuple[dict, list[dict], list[dict] | None]:
    """Verify a complete train bundle, optionally without opening private tests."""
    path = Path(manifest_path).resolve()
    manifest, _ = _read_hashed(path)
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("kind") != "frozen_rl_train_bundle" or manifest.get("ok") is not True
            or type(manifest.get("fixture")) is not bool or manifest.get("split") != "train"
            or manifest.get("train_only") is not True or manifest.get("dev_content_consumed") is not False
            or manifest.get("test_content_consumed") is not False or manifest.get("model_quality_evaluated") is not False
            or manifest.get("scope") != _SCOPE):
        raise ValueError("a successful TRAIN-only RL bundle with no held-out consumption is required")
    _self_hash(manifest, "bundle_id")
    if manifest["fixture"] and not allow_fixture:
        raise ValueError("software-fixture train bundles require explicit allow_fixture")
    errors = validate_eval_protocol(manifest.get("protocol"))
    if errors:
        raise ValueError("; ".join(errors))
    if (manifest.get("protocol_sha256") != canonical_sha256(manifest["protocol"])
            or manifest.get("prompt_template_sha256") != hashlib.sha256(_PROMPT.encode()).hexdigest()):
        raise ValueError("RL protocol/prompt fingerprints differ")
    for key in ("source_split_sha256", "source_verifiers_sha256"):
        if not _digest(manifest.get(key)):
            raise ValueError(f"RL {key} must be a SHA256")
    if manifest["fixture"]:
        if (manifest.get("evidence_level") != "software_fixture" or manifest.get("admission_id") is not None
                or manifest.get("admission_sha256") is not None or manifest.get("admission_protocol") is not None
                or manifest.get("unconsumed_splits") != {} or not isinstance(manifest.get("source"), dict)
                or manifest["source"].get("kind") != "software_fixture" or not _digest(manifest["source"].get("sha256"))):
            raise ValueError("fixture identity cannot claim admitted data or held-out evidence")
    else:
        _source_and_attribution(manifest.get("source"), manifest.get("attribution"))
        if (manifest.get("evidence_level") != "admitted_train_data" or manifest.get("admission_protocol") != PROTOCOL
                or not _digest(manifest.get("admission_id")) or not _digest(manifest.get("admission_sha256"))):
            raise ValueError("real train bundle must retain its admission identity")
        unconsumed = manifest.get("unconsumed_splits")
        if not isinstance(unconsumed, dict) or set(unconsumed) != {"dev", "test"}:
            raise ValueError("declared unconsumed dev/test identities are required")
        for entry in unconsumed.values():
            if (not isinstance(entry, dict) or set(entry) != {"records", "sha256", "verifiers_sha256", "content_consumed"}
                    or not _integer(entry.get("records"), 1) or not _digest(entry.get("sha256"))
                    or not _digest(entry.get("verifiers_sha256")) or entry.get("content_consumed") is not False):
                raise ValueError("held-out metadata must explicitly remain unconsumed")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"public_tasks.jsonl", "verifiers.jsonl"}:
        raise ValueError("RL bundle requires separate public task and private verifier files")
    if not _integer(manifest.get("task_count"), 1):
        raise ValueError("RL task_count must be positive")
    for filename, role in (("public_tasks.jsonl", "public_tasks"), ("verifiers.jsonl", "train_verifiers")):
        info = files[filename]
        if (not isinstance(info, dict) or set(info) != {"sha256", "records", "role"}
                or info.get("role") != role or not _digest(info.get("sha256"))
                or type(info.get("records")) is not int or info["records"] != manifest["task_count"]):
            raise ValueError("invalid frozen RL file metadata")
    public, _ = _jsonl(_contained(path.parent, "public_tasks.jsonl"), files["public_tasks.jsonl"]["sha256"])
    ids = []
    for row in public:
        if (set(row) != _PUBLIC_FIELDS or row.get("split") != "train" or row.get("task_family") != "python_code"
                or any(not _text(row.get(key)) for key in ("task_id", "prompt"))):
            raise ValueError("invalid public RL train task")
        if manifest["fixture"]:
            if not row["task_id"].startswith("fixture:"):
                raise ValueError("fixture task IDs must explicitly use fixture: namespace")
        else:
            match = re.fullmatch(r"mbpp:([0-9]+)", row["task_id"])
            if not match or not 601 <= int(match.group(1)) <= 974 or row["task_id"] != f"mbpp:{int(match.group(1))}":
                raise ValueError("only official MBPP TRAIN IDs are reward-eligible")
        identity = dict(row)
        digest = identity.pop("task_sha256")
        if not _digest(digest) or digest != canonical_sha256(identity):
            raise ValueError("RL public task fingerprint differs")
        _candidate_names_from_prompt(row["prompt"])
        ids.append(row["task_id"])
    if ids != manifest.get("task_ids") or len(ids) != manifest["task_count"] or len(set(ids)) != len(ids):
        raise ValueError("entire frozen RL task set/order is required")
    private = None
    if include_private:
        private, _ = _jsonl(_contained(path.parent, "verifiers.jsonl"), files["verifiers.jsonl"]["sha256"])
        if [row.get("task_id") for row in private] != ids:
            raise ValueError("private RL verifier set/order differs from frozen train tasks")
        for task, row in zip(public, private, strict=True):
            if set(row) != _PRIVATE_FIELDS or row.get("split") != "train":
                raise ValueError("private reward verifiers must have the strict TRAIN schema")
            names = _candidate_names_from_prompt(task["prompt"])
            if row.get("candidate_names") != names:
                raise ValueError("private candidate names differ from frozen public signatures")
            errors = validate_verifier(row.get("test_list"), row.get("test_imports"), candidate_names=names)
            if errors:
                raise ValueError("unsupported train reward verifier: " + "; ".join(errors))
    return manifest, public, private


def rl_bundle_files(manifest_path: Path, manifest: dict) -> dict[Path, str]:
    """Identities to recheck during an RL run; no source dev/test paths included."""
    path = Path(manifest_path).resolve()
    current, digest = _read_hashed(path)
    if canonical_sha256(current) != canonical_sha256(manifest):
        raise ValueError("RL bundle manifest changed between validation and input binding")
    tracked = {path: digest, **{
        _contained(path.parent, name): info["sha256"] for name, info in manifest["files"].items()
    }}
    if _input_changes(tracked):
        raise ValueError("RL bundle files changed between validation and input binding")
    return tracked


# Readable compatibility spelling for callers that describe the data as tasks.
load_rl_tasks = load_rl_bundle
