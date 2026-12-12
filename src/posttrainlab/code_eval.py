"""Frozen public coding tasks and fail-closed isolated, single-attempt evaluation.

Reference bodies are used only to derive the explicitly public callable
interfaces. Expected assertions remain in a separate file. No candidate or
verifier Python is evaluated by this module on the host.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
import shutil
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .data import audit_dataset
from .evaluation import _wilson_interval
from .provenance import canonical_sha256, file_sha256
from .training_run import _admitted_splits, _contained, _input_changes, _read_hashed

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_REV = re.compile(r"[0-9a-f]{40}\Z")
_PROMPT = (
    "Solve this Python programming task:\n\n{description}\n\n"
    "Required public function interface(s):\n```python\n{signatures}\n```\n\n"
    "Return complete Python code implementing these interfaces. Include any required "
    "standard-library imports. Return code only, with no explanation or tests."
)
_PUBLIC_FIELDS = {"task_id", "task_family", "split", "prompt", "task_sha256"}
_MODEL_FAILURES = {"assertion_failed", "runtime_error", "timeout", "output_limit", "memory_limit", "syntax_error"}


def _text(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def _integer(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value <= 2**53


def _number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _digest(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA.fullmatch(value))


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("nonfinite JSON value")


def _jsonl(path: Path, expected_hash: str | None = None, *,
           max_bytes: int = 32 * 1024 * 1024) -> tuple[list[dict], str]:
    with path.open("rb") as handle:
        payload = handle.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError(f"JSONL input exceeds {max_bytes} bytes")
    digest = hashlib.sha256(payload).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"file fingerprint mismatch: {path.name}")
    lines = payload.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"blank JSONL row {number}")
        row = json.loads(line.decode("utf-8"), object_pairs_hook=_object, parse_constant=_constant)
        if not isinstance(row, dict):
            raise ValueError(f"JSONL row {number} must be an object")
        canonical_sha256(row)
        rows.append(row)
    if not rows:
        raise ValueError("empty JSONL input")
    return rows, digest


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    return file_sha256(path)


def _self_hash(value: dict, field: str) -> None:
    identity = dict(value)
    claimed = identity.pop(field, None)
    if not _digest(claimed) or claimed != canonical_sha256(identity):
        raise ValueError(f"{field} self-hash mismatch")


def validate_eval_protocol(protocol: Any) -> list[str]:
    errors = []
    if not isinstance(protocol, dict):
        return ["protocol must be an object"]
    if type(protocol.get("schema_version")) is not int or protocol["schema_version"] != 1:
        errors.append("protocol schema_version must be 1")
    if protocol.get("name") != "mbpp-sanitized-signatures-v1":
        errors.append("protocol name must disclose the derived signature-public MBPP protocol")
    if protocol.get("candidate_name_resolution") != "frozen-public-signatures-first-v1":
        errors.append("protocol must declare frozen-public-signatures-first-v1 candidate name resolution")
    if type(protocol.get("attempts_per_task")) is not int or protocol["attempts_per_task"] != 1:
        errors.append("exactly one preselected attempt per task is required")
    generation = protocol.get("generation")
    if not isinstance(generation, dict):
        errors.append("generation must be an object")
    else:
        if generation.get("do_sample") is not False or generation.get("enable_thinking") is not False:
            errors.append("this frozen baseline requires greedy generation with thinking disabled")
        for key in ("max_new_tokens", "max_prompt_tokens"):
            if not _integer(generation.get(key), 1):
                errors.append(f"generation.{key} must be a positive integer")
        if not _integer(generation.get("seed")):
            errors.append("generation.seed must be a nonnegative integer")
    sandbox = protocol.get("sandbox")
    if not isinstance(sandbox, dict):
        errors.append("sandbox must be an object")
    else:
        image = sandbox.get("image")
        if not isinstance(image, str) or not re.fullmatch(r"(?:[A-Za-z0-9_./:-]+@)?sha256:[0-9a-f]{64}", image):
            errors.append("sandbox.image must use an immutable digest")
        for key in ("memory_mb", "pids_limit", "output_bytes"):
            if not _integer(sandbox.get(key), 1):
                errors.append(f"sandbox.{key} must be a positive integer")
        for key in ("wall_time_seconds", "cpus"):
            if not _number(sandbox.get(key)) or sandbox[key] == 0:
                errors.append(f"sandbox.{key} must be finite and positive")
    try:
        canonical_sha256(protocol)
    except (ValueError, TypeError, OverflowError, RecursionError):
        errors.append("protocol must contain finite JSON values")
    return errors


def public_signatures(reference: str, tests: list[str]) -> str:
    """Expose only names/arguments of functions actually called by the tests.

    Defaults become ellipses; annotations, decorators and reference bodies are
    discarded. Auxiliary function names and implementation imports are omitted.
    No Python is executed, including annotations or default expressions.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        module = ast.parse(reference)
    called = {
        node.func.id for statement in tests for node in ast.walk(ast.parse(statement))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    selected = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in called]
    if not selected or len({node.name for node in selected}) != len(selected):
        raise ValueError("unsupported or ambiguous public callable interface")
    signatures = []
    for original in selected:
        node = copy.deepcopy(original)
        node.decorator_list = []
        node.returns = None
        node.type_comment = None
        if hasattr(node, "type_params"):
            node.type_params = []
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            arg.annotation = None
            arg.type_comment = None
        for arg in (node.args.vararg, node.args.kwarg):
            if arg is not None:
                arg.annotation = None
                arg.type_comment = None
        node.args.defaults = [ast.Constant(value=Ellipsis) for _ in node.args.defaults]
        node.args.kw_defaults = [None if item is None else ast.Constant(value=Ellipsis) for item in node.args.kw_defaults]
        node.body = [ast.Expr(value=ast.Constant(value=Ellipsis))]
        signatures.append(ast.unparse(ast.fix_missing_locations(node)))
    return "\n\n".join(signatures)


def _candidate_names_from_prompt(prompt: str) -> list[str]:
    """Recover only the frozen interface declarations, never candidate source."""
    opening = "Required public function interface(s):\n```python\n"
    closing = _PROMPT.split("{signatures}", 1)[1]
    _, marker, tail = prompt.rpartition(opening)
    if not marker or not tail.endswith(closing):
        raise ValueError("public task lacks its frozen signature interface block")
    module = ast.parse(tail[:-len(closing)])
    names = []
    for node in module.body:
        if (not isinstance(node, ast.FunctionDef) or node.decorator_list or node.returns is not None
                or len(node.body) != 1 or not isinstance(node.body[0], ast.Expr)
                or not isinstance(node.body[0].value, ast.Constant) or node.body[0].value.value is not Ellipsis):
            raise ValueError("public interface block must contain only sanitized function signatures")
        names.append(node.name)
    if not names or len(set(names)) != len(names):
        raise ValueError("public interface names must be nonempty and unique")
    return names


def prepare_eval_bundle(admission_path: Path, protocol_path: Path, output_dir: Path, *, split: str = "test") -> dict:
    """Freeze an entire admitted split; never sample, repair, or silently omit tasks."""
    output = Path(output_dir)
    owned = False
    try:
        if split not in ("test", "dev"):
            raise ValueError("evaluation split must explicitly be test or dev")
        if output.exists() or output.is_symlink():
            raise ValueError("evaluation bundle directory already exists")
        admission_path = Path(admission_path).resolve()
        admission, admission_hash = _read_hashed(admission_path)
        protocol, protocol_file_hash = _read_hashed(Path(protocol_path).resolve())
        errors = validate_eval_protocol(protocol)
        if errors:
            raise ValueError("; ".join(errors))
        selected = _admitted_splits(admission, admission_path.parent)
        source_entry = selected[split]
        rows, source_hash = _jsonl(source_entry["path"], source_entry["sha256"])
        verifier_entries = [(relative, details) for relative, details in admission["output_files"].items()
                            if details.get("role") == "verifier" and details.get("split") == split]
        if len(verifier_entries) != 1:
            raise ValueError("exactly one admitted verifier file per evaluation split is required")
        relative, details = verifier_entries[0]
        verifier_path = _contained(admission_path.parent, relative)
        if verifier_path == source_entry["path"] or not _digest(details.get("sha256")):
            raise ValueError("verifiers must have a separate fingerprinted file")
        private_rows, verifier_hash = _jsonl(verifier_path, details["sha256"])
        if (len(rows) != source_entry["records"] or len(private_rows) != details.get("records")
                or len(rows) != len(private_rows)):
            raise ValueError("admitted task/verifier counts differ")
        audit = audit_dataset([source_entry["path"]], {admission["source"]["license"]})
        if not audit["ok"] or audit["fixture_records"]:
            raise ValueError("evaluation source records failed admission")
        private = {}
        for row in private_rows:
            if not _text(row.get("id")) or row["id"] in private or row.get("split") != split:
                raise ValueError("verifier IDs must be unique and belong to the selected split")
            if type(row.get("task_id")) is not int:
                raise ValueError("upstream verifier task ID must be an integer")
            for key in ("test_list", "test_imports"):
                if not isinstance(row.get(key), list) or any(not _text(x) for x in row[key]):
                    raise ValueError("verifier tests/imports must be string lists")
            if not row["test_list"]:
                raise ValueError("each task requires nonempty verifier assertions")
            private[row["id"]] = row
        if set(private) != {row["id"] for row in rows}:
            raise ValueError("task and verifier IDs do not match")
        from .verifier import validate_verifier
        public = []
        private_output = []
        for row in rows:
            verifier = private[row["id"]]
            source = row["source"]
            if (row["split"] != split or row.get("fixture") is not False
                    or source["uri"] != admission["source"]["url"]
                    or source["revision"] != admission["source"]["revision"]
                    or source["license"] != admission["source"]["license"]
                    or row.get("upstream_task_id") != verifier["task_id"]):
                raise ValueError("task provenance differs from its admitted source/verifier")
            prompt = _PROMPT.format(description=row["prompt"], signatures=public_signatures(row["answer"], verifier["test_list"]))
            candidate_names = _candidate_names_from_prompt(prompt)
            verifier_errors = validate_verifier(verifier["test_list"], verifier["test_imports"],
                                                candidate_names=candidate_names)
            if verifier_errors:
                raise ValueError(f"unsupported verifier for {row['id']}: " + "; ".join(verifier_errors))
            item = {"task_id": row["id"], "task_family": row["task_family"], "split": split, "prompt": prompt}
            item["task_sha256"] = canonical_sha256(item)
            public.append(item)
            private_output.append({"task_id": row["id"], "split": split,
                                   "test_list": verifier["test_list"], "test_imports": verifier["test_imports"],
                                   "candidate_names": candidate_names})
        tracked = {admission_path: admission_hash, Path(protocol_path).resolve(): protocol_file_hash,
                   source_entry["path"]: source_hash, verifier_path: verifier_hash}
        if _input_changes(tracked):
            raise ValueError("evaluation source changed during preparation")
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
        owned = True
        public_hash = _write_jsonl(output / "public_tasks.jsonl", public)
        private_hash = _write_jsonl(output / "verifiers.jsonl", private_output)
        manifest = {
            "schema_version": 1, "kind": "frozen_code_eval_bundle", "ok": True,
            "fixture": False, "split": split, "task_count": len(public),
            "task_ids": [row["task_id"] for row in public],
            "protocol": protocol, "protocol_sha256": canonical_sha256(protocol),
            "generation_config_sha256": canonical_sha256(protocol["generation"]),
            "source": admission["source"], "admission_id": admission["manifest_id"],
            "admission_sha256": admission_hash, "source_split_sha256": source_hash,
            "source_verifiers_sha256": verifier_hash,
            "files": {
                "public_tasks.jsonl": {"sha256": public_hash, "records": len(public), "role": "public_tasks"},
                "verifiers.jsonl": {"sha256": private_hash, "records": len(public), "role": "verifiers"},
            },
            "public_interface_policy": "top-level functions called by assertions; names and arguments only; no body/decorators/annotations; default values replaced by ellipses",
            "prompt_template_sha256": hashlib.sha256(_PROMPT.encode()).hexdigest(),
            "warnings": admission.get("warnings", []) + [
                "Derived signature-public protocol; not an unmodified official MBPP score.",
                "Public historical tasks may occur in pretraining; task independence is not established.",
            ],
        }
        manifest["bundle_id"] = canonical_sha256(manifest)
        _write_json(output / "bundle_manifest.json", manifest)
        return manifest
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        if owned:
            shutil.rmtree(output)
        return {"ok": False, "status": "validation_failed", "errors": [f"{type(exc).__name__}: {exc}"]}


def load_eval_bundle(manifest_path: Path, *, include_private: bool = False) -> tuple[dict, list[dict], list[dict] | None]:
    """Verify immutable bundle/public bytes; never open verifiers unless requested."""
    path = Path(manifest_path).resolve()
    manifest, _ = _read_hashed(path)
    if (manifest.get("schema_version") != 1 or type(manifest.get("schema_version")) is not int
            or manifest.get("kind") != "frozen_code_eval_bundle" or manifest.get("ok") is not True
            or type(manifest.get("fixture")) is not bool or manifest.get("split") not in ("test", "dev")):
        raise ValueError("a successful frozen evaluation bundle is required")
    _self_hash(manifest, "bundle_id")
    errors = validate_eval_protocol(manifest.get("protocol"))
    if errors:
        raise ValueError("; ".join(errors))
    if (manifest.get("protocol_sha256") != canonical_sha256(manifest["protocol"])
            or manifest.get("generation_config_sha256") != canonical_sha256(manifest["protocol"]["generation"])):
        raise ValueError("bundle protocol fingerprints differ")
    if not isinstance(manifest.get("source"), dict) or not _digest(manifest["source"].get("sha256")):
        raise ValueError("bundle source fingerprint is required")
    for field in ("admission_id", "admission_sha256", "source_split_sha256", "source_verifiers_sha256"):
        if not _digest(manifest.get(field)):
            raise ValueError(f"bundle {field} must be a SHA256")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"public_tasks.jsonl", "verifiers.jsonl"}:
        raise ValueError("bundle must declare separate public and verifier files")
    if not _integer(manifest.get("task_count"), 1):
        raise ValueError("bundle task_count must be positive")
    for name, role in (("public_tasks.jsonl", "public_tasks"), ("verifiers.jsonl", "verifiers")):
        info = files[name]
        if (not isinstance(info, dict) or info.get("role") != role or not _digest(info.get("sha256"))
                or type(info.get("records")) is not int or info["records"] != manifest["task_count"]):
            raise ValueError("invalid bundle file metadata")
    public, _ = _jsonl(_contained(path.parent, "public_tasks.jsonl"), files["public_tasks.jsonl"]["sha256"])
    ids = []
    for row in public:
        if (set(row) != _PUBLIC_FIELDS or any(not _text(row.get(k)) for k in ("task_id", "task_family", "prompt"))
                or row.get("split") != manifest["split"]):
            raise ValueError("invalid public task schema")
        identity = dict(row)
        digest = identity.pop("task_sha256")
        if digest != canonical_sha256(identity):
            raise ValueError("public task fingerprint differs")
        ids.append(row["task_id"])
    if ids != manifest.get("task_ids") or len(ids) != manifest["task_count"] or len(set(ids)) != len(ids):
        raise ValueError("public task set/order differs from frozen bundle")
    private = None
    if include_private:
        private, _ = _jsonl(_contained(path.parent, "verifiers.jsonl"), files["verifiers.jsonl"]["sha256"])
        if [row.get("task_id") for row in private] != ids or any(row.get("split") != manifest["split"] for row in private):
            raise ValueError("private verifier task set/order differs from frozen bundle")
        from .verifier import validate_verifier
        for task, row in zip(public, private, strict=True):
            declared = row.get("candidate_names")
            if declared != _candidate_names_from_prompt(task["prompt"]):
                raise ValueError("private candidate names differ from the frozen public interface")
            errors = validate_verifier(row.get("test_list"), row.get("test_imports"), candidate_names=declared)
            if errors:
                raise ValueError("unsupported private verifier: " + "; ".join(errors))
    return manifest, public, private


def extract_code(completion: str) -> str:
    """Accept raw valid Python or exactly one Python fence, without repair/retry."""
    if not isinstance(completion, str) or len(completion.encode("utf-8")) > 128 * 1024:
        raise ValueError("completion must be Python text within 128 KiB")
    code = completion.strip()
    if code.startswith("```"):
        matched = re.fullmatch(r"```(?:python|py)?[ \t]*\r?\n([\s\S]*?)\r?\n```", code)
        if not matched or "```" in matched.group(1):
            raise ValueError("completion must contain exactly one Python fence and no prose")
        code = matched.group(1)
    if not code.strip():
        raise ValueError("empty completion")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        ast.parse(code)
    return code


def _validate_resolved_config(config, fingerprint, generation: dict, *, required: bool) -> None:
    """Bind checkpoint defaults as well as the public five-field token budget."""
    if config is None and fingerprint is None and not required:
        return
    if not isinstance(config, dict) or not config or canonical_sha256(config) != fingerprint:
        raise ValueError("resolved generation configuration fingerprint mismatch or missing")
    if (config.get("do_sample") is not False
            or type(config.get("max_new_tokens")) is not int
            or config["max_new_tokens"] != generation["max_new_tokens"]
            or type(config.get("num_beams")) is not int or config["num_beams"] != 1
            or type(config.get("num_return_sequences")) is not int or config["num_return_sequences"] != 1):
        raise ValueError("resolved generation configuration contradicts the frozen single greedy attempt")


def _validate_generation(manifest: dict, bundle: dict, prediction_hash: str, count: int, allow_fixture: bool) -> None:
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("kind") != "code_generation" or manifest.get("ok") is not True
            or manifest.get("status") != "completed"):
        raise ValueError("a successful completed generation manifest is required")
    _self_hash(manifest, "manifest_id")
    if type(manifest.get("fixture")) is not bool or type(manifest.get("model_execution_verified")) is not bool:
        raise ValueError("generation fixture/model execution status must be explicit booleans")
    scope = manifest.get("evidence_level")
    if scope not in ("model_generation", "software_fixture", "reference_code"):
        raise ValueError("unsupported generation evidence level")
    if manifest["fixture"]:
        if not allow_fixture or scope == "model_generation":
            raise ValueError("fixture/reference evaluation requires explicit allow_fixture and truthful scope")
    elif scope != "model_generation" or manifest["model_execution_verified"] is not True:
        raise ValueError("model-quality evaluation requires verified real generation")
    elif not isinstance(manifest.get("code_revision"), str) or not _REV.fullmatch(manifest["code_revision"]):
        raise ValueError("real generation must record its committed source revision")
    if bundle["fixture"] and not manifest["fixture"]:
        raise ValueError("fixture evaluation tasks cannot support a real-model quality claim")
    for field, expected in (("bundle_id", bundle["bundle_id"]), ("protocol_sha256", bundle["protocol_sha256"]),
                            ("generation_config_sha256", bundle["generation_config_sha256"]),
                            ("public_tasks_sha256", bundle["files"]["public_tasks.jsonl"]["sha256"])):
        if manifest.get(field) != expected:
            raise ValueError(f"generation {field} differs from the frozen evaluation bundle")
    predictions = manifest.get("predictions")
    if (not isinstance(predictions, dict) or predictions.get("sha256") != prediction_hash
            or type(predictions.get("records")) is not int or predictions["records"] != count):
        raise ValueError("prediction file differs from generation manifest")
    policy = manifest.get("policy")
    if not isinstance(policy, dict) or canonical_sha256(policy) != manifest.get("policy_sha256"):
        raise ValueError("policy identity fingerprint mismatch")
    if not _text(policy.get("base_model_id")) or not isinstance(policy.get("base_model_revision"), str) or not _REV.fullmatch(policy["base_model_revision"]):
        raise ValueError("policy must bind an immutable base model")
    if not isinstance(policy.get("tokenizer_revision"), str) or not _REV.fullmatch(policy["tokenizer_revision"]):
        raise ValueError("policy tokenizer revision must be immutable")
    if policy.get("adapter_sha256") is not None and not _digest(policy["adapter_sha256"]):
        raise ValueError("adapter fingerprint must be null or SHA256")
    if not _digest(policy.get("chat_template_sha256")):
        raise ValueError("policy must fingerprint its actual chat template")
    execution = manifest.get("execution_config")
    if not isinstance(execution, dict) or canonical_sha256(execution) != manifest.get("execution_config_sha256"):
        raise ValueError("generation execution configuration fingerprint mismatch")
    costs = manifest.get("costs", {})
    if not isinstance(costs, dict):
        raise ValueError("generation costs must be an object")
    _validate_resolved_config(costs.get("resolved_generation_config"),
                              costs.get("resolved_generation_config_sha256"), bundle["protocol"]["generation"],
                              required=manifest["model_execution_verified"])


def _metrics(rows: list[dict], split: str, scope: str) -> dict:
    total = len(rows)
    correct = sum(row["success"] for row in rows)
    families = {}
    for name in sorted({row["task_family"] for row in rows}):
        members = [row for row in rows if row["task_family"] == name]
        success = sum(row["success"] for row in members)
        families[name] = {"task_count": len(members), "correct": success, "pass_at_1": success / len(members)}
    return {
        "task_count": total, "correct": correct, "pass_at_1": correct / total,
        "pass_at_1_ci95": _wilson_interval(correct, total), "split": split,
        "macro_task_family_pass_at_1": math.fsum(x["pass_at_1"] for x in families.values()) / len(families),
        "family_metrics": families, "status_counts": dict(sorted(Counter(row["status"] for row in rows).items())),
        "mean_completion_tokens": None if scope == "reference_code" else sum(row["completion_tokens"] for row in rows) / total,
        "total_execution_wall_seconds": math.fsum(row["execution_wall_seconds"] for row in rows),
        "uncertainty_scope": "task-level descriptive Wilson interval; task independence and training-seed variation are not established",
    }


def evaluate_candidates(bundle_manifest_path: Path, predictions_path: Path, generation_manifest_path: Path,
                        output_dir: Path, *, sandbox=None, allow_fixture: bool = False) -> dict:
    """Evaluate exactly one frozen attempt per task. Infrastructure errors suppress metrics."""
    output = Path(output_dir)
    owned = False
    results = []
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "code_evaluation", "ok": False,
        "status": "validation_failed", "model_quality_evaluated": False,
        "execution_attempted": False, "metrics": None, "errors": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        if output.exists() or output.is_symlink():
            raise ValueError("evaluation output directory already exists")
        bundle_path, candidates_path, generation_path = map(lambda x: Path(x).resolve(),
                                                          (bundle_manifest_path, predictions_path, generation_manifest_path))
        bundle_bytes_hash = file_sha256(bundle_path)
        bundle, tasks, private = load_eval_bundle(bundle_path, include_private=True)
        generation, generation_hash = _read_hashed(generation_path)
        candidates, predictions_hash = _jsonl(candidates_path)
        _validate_generation(generation, bundle, predictions_hash, len(candidates), allow_fixture)
        if sandbox is not None and (not allow_fixture or generation["fixture"] is not True):
            raise ValueError("sandbox injection is reserved for explicit software-fixture evaluation")
        by_id = {}
        for row in candidates:
            task_id = row.get("task_id")
            if not _text(task_id) or task_id in by_id:
                raise ValueError("candidate task IDs must be unique")
            by_id[task_id] = row
        if set(by_id) != set(bundle["task_ids"]):
            raise ValueError("candidate task set must exactly equal the entire frozen split")
        config = bundle["protocol"]["generation"]
        public_hash = bundle["files"]["public_tasks.jsonl"]["sha256"]
        for task in tasks:
            candidate = by_id[task["task_id"]]
            for field, expected in (("task_sha256", task["task_sha256"]), ("policy_sha256", generation["policy_sha256"]),
                                    ("protocol_sha256", bundle["protocol_sha256"]), ("public_tasks_sha256", public_hash)):
                if candidate.get(field) != expected:
                    raise ValueError(f"candidate {field} differs from frozen provenance")
            for field, expected in (("bundle_id", bundle["bundle_id"]), ("generation_config_sha256", bundle["generation_config_sha256"]),
                                    ("task_family", task["task_family"]), ("split", bundle["split"]),
                                    ("fixture", generation["fixture"]), ("evidence_level", generation["evidence_level"])):
                if field in candidate and candidate[field] != expected:
                    raise ValueError(f"candidate optional {field} contradicts its manifest")
            if not isinstance(candidate.get("completion"), str):
                raise ValueError("candidate completion must be a string")
            for field, limit in (("completion_tokens", config["max_new_tokens"]), ("prompt_tokens", config["max_prompt_tokens"])):
                if not _integer(candidate.get(field)) or candidate[field] > limit:
                    raise ValueError(f"candidate {field} exceeds the frozen generation budget")
            if not generation["fixture"] and (candidate["prompt_tokens"] < 1 or "completion_token_ids" not in candidate):
                raise ValueError("real generation requires positive prompt tokens and actual completion token IDs")
            if "completion_token_ids" in candidate:
                tokens = candidate["completion_token_ids"]
                if (not isinstance(tokens, list) or len(tokens) != candidate["completion_tokens"]
                        or any(not _integer(x) for x in tokens)):
                    raise ValueError("completion token IDs do not match their declared count")
            if "attempt" in candidate and (type(candidate["attempt"]) is not int or candidate["attempt"] != 1):
                raise ValueError("only the first preselected attempt is admitted")
            if "wall_seconds" in candidate and not _number(candidate["wall_seconds"]):
                raise ValueError("generation wall_seconds must be finite and nonnegative")
        from .cli import code_checkout
        code_revision, dirty = code_checkout()
        if dirty or not isinstance(code_revision, str) or not _REV.fullmatch(code_revision):
            raise ValueError("evaluation requires clean committed source")
        tracked = {bundle_path: bundle_bytes_hash, candidates_path: predictions_hash, generation_path: generation_hash}
        for relative, metadata in bundle["files"].items():
            tracked[_contained(bundle_path.parent, relative)] = metadata["sha256"]
        if _input_changes(tracked):
            raise ValueError("evaluation inputs changed during validation")
        report.update({
            "code_revision": code_revision, "bundle_id": bundle["bundle_id"], "split": bundle["split"],
            "protocol_sha256": bundle["protocol_sha256"], "generation_config_sha256": bundle["generation_config_sha256"],
            "public_tasks_sha256": public_hash, "source_sha256": bundle["source"]["sha256"],
            "policy": generation["policy"], "policy_sha256": generation["policy_sha256"],
            "generation_manifest_sha256": generation_hash, "generation_manifest_id": generation["manifest_id"],
            "generation_code_revision": generation.get("code_revision"),
            "execution_config": generation["execution_config"], "execution_config_sha256": generation["execution_config_sha256"],
            "resolved_generation_config": generation.get("costs", {}).get("resolved_generation_config"),
            "resolved_generation_config_sha256": generation.get("costs", {}).get("resolved_generation_config_sha256"),
            "fixture": generation["fixture"], "evidence_level": generation["evidence_level"],
            "task_ids": bundle["task_ids"], "generation_config": config,
            "warnings": bundle.get("warnings", []),
        })
        if sandbox is None:
            from .sandbox import DockerSandbox
            sandbox = DockerSandbox(bundle["protocol"]["sandbox"])
        preflight = sandbox.preflight()
        report["sandbox_preflight"] = preflight
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
        owned = True
        if not isinstance(preflight, dict) or preflight.get("ok") is not True:
            raise RuntimeError("isolated execution backend failed preflight; no host fallback")
        if (not _digest(preflight.get("implementation_sha256"))
                or not isinstance(preflight.get("image_id"), str)
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", preflight["image_id"])):
            raise RuntimeError("isolated backend must fingerprint the actual image and verifier implementation")
        report.update(status="running", execution_attempted=True)
        private_by_id = {row["task_id"]: row for row in private}
        for task in tasks:
            candidate = by_id[task["task_id"]]
            verifier = private_by_id[task["task_id"]]
            try:
                code = extract_code(candidate["completion"])
            except (ValueError, SyntaxError, UnicodeError, RecursionError):
                outcome = {"ok": True, "success": False, "status": "syntax_error", "wall_seconds": 0.0}
            else:
                outcome = sandbox.run(code, verifier["test_list"], verifier["test_imports"],
                                      candidate_names=verifier["candidate_names"])
            if not isinstance(outcome, dict) or outcome.get("ok") is not True:
                raise RuntimeError(f"isolated evaluation infrastructure/verifier failed for {task['task_id']}")
            status = outcome.get("status")
            success = outcome.get("success")
            if type(success) is not bool or (success and status != "passed") or (not success and status not in _MODEL_FAILURES):
                raise RuntimeError("sandbox returned an inconsistent outcome")
            wall = outcome.get("wall_seconds")
            if not _number(wall):
                raise RuntimeError("sandbox returned invalid execution cost")
            results.append({
                "task_id": task["task_id"], "task_family": task["task_family"], "split": task["split"],
                "task_sha256": task["task_sha256"], "success": success, "status": status,
                "completion_tokens": candidate["completion_tokens"], "prompt_tokens": candidate["prompt_tokens"],
                "tool_calls": 0, "model_revision": generation["policy"]["base_model_revision"],
                "policy_sha256": generation["policy_sha256"], "protocol_sha256": bundle["protocol_sha256"],
                "generation_config_sha256": bundle["generation_config_sha256"], "bundle_id": bundle["bundle_id"],
                "public_tasks_sha256": public_hash, "source_sha256": bundle["source"]["sha256"],
                "execution_wall_seconds": wall, "generation_wall_seconds": candidate.get("wall_seconds"),
                "fixture": generation["fixture"], "evidence_level": generation["evidence_level"],
            })
        changes = _input_changes(tracked)
        after_revision, after_dirty = code_checkout()
        if after_dirty or after_revision != code_revision:
            changes.append("source checkout changed during evaluation")
        if changes:
            report["status"] = "invalidated"
            raise RuntimeError("; ".join(changes))
        report.update(ok=True, status="completed", metrics=_metrics(results, bundle["split"], generation["evidence_level"]),
                      model_quality_evaluated=not generation["fixture"])
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, RecursionError) as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report.update(ok=False, metrics=None, model_quality_evaluated=False)
        if report["status"] != "invalidated":
            report["status"] = "failed" if report["execution_attempted"] else "validation_failed"
    if owned:
        report["results"] = {"path": "results.jsonl", "records": len(results), "sha256": _write_jsonl(output / "results.jsonl", results)}
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        report["manifest_id"] = canonical_sha256(report)
        _write_json(output / "evaluation_manifest.json", report)
    return report
