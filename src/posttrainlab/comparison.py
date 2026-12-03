"""Paired comparisons of complete, provenance-matched coding evaluations.

The bootstrap resamples paired task outcomes, not independent success totals.
These conditional task-level intervals do not estimate variation across training
seeds and may be optimistic when tasks share templates or duplicated prompts.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from .code_eval import _REV, _digest, _integer, _jsonl, _self_hash, _validate_resolved_config
from .provenance import canonical_sha256, file_sha256
from .training_run import _contained, _read_hashed


def _controller_identity(sandbox: dict) -> dict:
    version = sandbox.get("controller_python")
    if not isinstance(version, str) or len(version.split(".")) < 2 or not all(part.isdigit() for part in version.split(".")[:2]):
        raise ValueError("sandbox must record its controller Python version")
    identity = {"python_major_minor": ".".join(version.split(".")[:2])}
    for field in ("controller_implementation", "controller_machine", "image_architecture"):
        if not isinstance(sandbox.get(field), str) or not sandbox[field]:
            raise ValueError("sandbox must record controller and image runtime identities")
        identity[field] = sandbox[field]
    if type(sandbox.get("controller_pointer_bits")) is not int or sandbox["controller_pointer_bits"] not in (32, 64):
        raise ValueError("sandbox must record controller pointer width")
    identity["controller_pointer_bits"] = sandbox["controller_pointer_bits"]
    return identity


def _load_run(path: Path) -> tuple[dict, list[dict]]:
    path = Path(path).resolve()
    manifest, manifest_hash = _read_hashed(path)
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("kind") != "code_evaluation" or manifest.get("ok") is not True
            or manifest.get("status") != "completed" or manifest.get("split") not in ("test", "dev")):
        raise ValueError("comparison requires completed successful evaluation manifests")
    _self_hash(manifest, "manifest_id")
    if type(manifest.get("fixture")) is not bool or type(manifest.get("model_quality_evaluated")) is not bool:
        raise ValueError("evaluation evidence scope must be explicit")
    if manifest["fixture"]:
        if manifest["model_quality_evaluated"] or manifest.get("evidence_level") not in ("software_fixture", "reference_code"):
            raise ValueError("fixture evaluation cannot claim model quality")
    elif not manifest["model_quality_evaluated"] or manifest.get("evidence_level") != "model_generation":
        raise ValueError("real evaluations need verified model-generation evidence")
    for field in ("bundle_id", "protocol_sha256", "generation_config_sha256", "public_tasks_sha256", "source_sha256", "policy_sha256", "execution_config_sha256"):
        if not _digest(manifest.get(field)):
            raise ValueError(f"invalid evaluation {field}")
    if not isinstance(manifest.get("policy"), dict) or canonical_sha256(manifest["policy"]) != manifest["policy_sha256"]:
        raise ValueError("evaluation policy identity mismatch")
    policy = manifest["policy"]
    for field in ("base_model_revision", "tokenizer_revision"):
        if not isinstance(policy.get(field), str) or not _REV.fullmatch(policy[field]):
            raise ValueError("paired policy model/tokenizer revisions must be immutable")
    if not _digest(policy.get("chat_template_sha256")):
        raise ValueError("paired policy must fingerprint its actual chat template")
    if policy.get("adapter_sha256") is not None and not _digest(policy["adapter_sha256"]):
        raise ValueError("paired adapter fingerprint must be null or SHA256")
    if not isinstance(manifest.get("execution_config"), dict) or canonical_sha256(manifest["execution_config"]) != manifest["execution_config_sha256"]:
        raise ValueError("execution configuration identity mismatch")
    if not isinstance(manifest.get("generation_config"), dict) or canonical_sha256(manifest["generation_config"]) != manifest["generation_config_sha256"]:
        raise ValueError("generation configuration identity mismatch")
    _validate_resolved_config(manifest.get("resolved_generation_config"),
                              manifest.get("resolved_generation_config_sha256"), manifest["generation_config"],
                              required=not manifest["fixture"])
    sandbox = manifest.get("sandbox_preflight")
    if (not isinstance(sandbox, dict) or sandbox.get("ok") is not True
            or not _digest(sandbox.get("implementation_sha256"))
            or not isinstance(sandbox.get("image_id"), str)
            or not sandbox["image_id"].startswith("sha256:")
            or not _digest(sandbox["image_id"][7:])):
        raise ValueError("evaluation must bind the actual sandbox image and verifier implementation")
    _controller_identity(sandbox)
    metadata = manifest.get("results")
    if (not isinstance(metadata, dict) or not _digest(metadata.get("sha256"))
            or not _integer(metadata.get("records"), 1)):
        raise ValueError("evaluation result file metadata is invalid")
    result_path = _contained(path.parent, metadata.get("path"))
    rows, _ = _jsonl(result_path, metadata["sha256"])
    ids = manifest.get("task_ids")
    if (not isinstance(ids, list) or any(not isinstance(x, str) or not x for x in ids)
            or len(set(ids)) != len(ids) or len(ids) != metadata["records"]
            or len(rows) != metadata["records"] or [row.get("task_id") for row in rows] != ids):
        raise ValueError("evaluation results must cover the entire declared task set exactly once")
    for row in rows:
        if type(row.get("success")) is not bool or not isinstance(row.get("task_family"), str) or not row["task_family"]:
            raise ValueError("invalid paired task outcome")
        if ((row["success"] and row.get("status") != "passed")
                or (not row["success"] and row.get("status") not in {"assertion_failed", "runtime_error", "timeout", "output_limit", "memory_limit", "syntax_error"})):
            raise ValueError("paired result success/status is inconsistent")
        if not _digest(row.get("task_sha256")):
            raise ValueError("per-task prompt fingerprint is required")
        for field in ("split", "bundle_id", "protocol_sha256", "generation_config_sha256", "public_tasks_sha256", "source_sha256", "policy_sha256", "fixture", "evidence_level"):
            if row.get(field) != manifest.get(field):
                raise ValueError(f"result {field} contradicts its evaluation manifest")
        if not _integer(row.get("completion_tokens")):
            raise ValueError("completion cost must be a nonnegative integer")
    if file_sha256(path) != manifest_hash:
        raise ValueError("evaluation manifest changed while reading")
    return manifest, rows


def _percentile(values: list[float], q: float) -> float:
    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _mcnemar_exact(wins: int, losses: int) -> float:
    """Two-sided conditional binomial p-value, using integer arithmetic until division."""
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1.0, (2 * tail) / (1 << discordant))


def compare_evaluations(left_run_manifest: Path, right_run_manifest: Path,
                        *, bootstrap_samples: int = 10000, seed: int = 20261203) -> dict:
    """Compare right minus left after full paired identity and precision checks."""
    try:
        if type(bootstrap_samples) is not int or not 100 <= bootstrap_samples <= 20000:
            raise ValueError("bootstrap_samples must be an integer in 100..20000")
        if not _integer(seed):
            raise ValueError("bootstrap seed must be a nonnegative integer")
        left, a = _load_run(left_run_manifest)
        right, b = _load_run(right_run_manifest)
        for field in ("split", "bundle_id", "protocol_sha256", "generation_config_sha256", "public_tasks_sha256", "source_sha256", "execution_config_sha256", "fixture", "evidence_level"):
            if left[field] != right[field]:
                raise ValueError(f"paired evaluations differ in {field}")
        if left.get("resolved_generation_config_sha256") != right.get("resolved_generation_config_sha256"):
            raise ValueError("paired evaluations differ in resolved_generation_config_sha256")
        if left["policy_sha256"] == right["policy_sha256"]:
            raise ValueError("comparison requires distinct policies")
        for field in ("image_id", "implementation_sha256"):
            if left["sandbox_preflight"][field] != right["sandbox_preflight"][field]:
                raise ValueError(f"paired evaluations differ in sandbox {field}")
        controller = _controller_identity(left["sandbox_preflight"])
        if controller != _controller_identity(right["sandbox_preflight"]):
            raise ValueError("paired verifier controller runtimes differ")
        for field in ("base_model_id", "base_model_revision", "tokenizer_revision", "chat_template_sha256"):
            if not isinstance(left["policy"].get(field), str) or left["policy"][field] != right["policy"].get(field):
                raise ValueError(f"same-base comparison requires identical policy {field}")
        if set(left["task_ids"]) != set(right["task_ids"]):
            raise ValueError("paired evaluations must cover exactly the same full task set")
        left_by_id = {row["task_id"]: row for row in a}
        right_by_id = {row["task_id"]: row for row in b}
        paired = []
        for task_id in left["task_ids"]:
            ar, br = left_by_id[task_id], right_by_id[task_id]
            if ar["task_family"] != br["task_family"] or ar["task_sha256"] != br["task_sha256"]:
                raise ValueError("paired task family or actual prompt fingerprint differs")
            paired.append((ar["success"], br["success"]))
        count = len(paired)
        both_pass = sum(x and y for x, y in paired)
        both_fail = sum(not x and not y for x, y in paired)
        wins = sum(not x and y for x, y in paired)
        losses = sum(x and not y for x, y in paired)
        differences = [int(y) - int(x) for x, y in paired]
        rng = random.Random(seed)
        resamples = sorted(sum(differences[rng.randrange(count)] for _ in range(count)) / count
                           for _ in range(bootstrap_samples))
        left_rate = sum(x for x, _ in paired) / count
        right_rate = sum(y for _, y in paired) / count
        source_warnings = list(dict.fromkeys(left.get("warnings", []) + right.get("warnings", [])))
        return {
            "schema_version": 1, "kind": "paired_code_comparison", "ok": True,
            "direction": "right_minus_left", "split": left["split"], "task_count": count,
            "left_manifest_id": left["manifest_id"], "right_manifest_id": right["manifest_id"],
            "left_policy_sha256": left["policy_sha256"], "right_policy_sha256": right["policy_sha256"],
            "bundle_id": left["bundle_id"], "protocol_sha256": left["protocol_sha256"],
            "generation_config_sha256": left["generation_config_sha256"],
            "resolved_generation_config_sha256": left.get("resolved_generation_config_sha256"),
            "execution_config_sha256": left["execution_config_sha256"],
            "sandbox_image_id": left["sandbox_preflight"]["image_id"],
            "verifier_implementation_sha256": left["sandbox_preflight"]["implementation_sha256"],
            "verifier_runtime": controller,
            "fixture": left["fixture"], "evidence_level": left["evidence_level"],
            "model_quality_comparison": not left["fixture"],
            "left_pass_at_1": left_rate, "right_pass_at_1": right_rate,
            "pass_at_1_difference": right_rate - left_rate,
            "both_pass": both_pass, "both_fail": both_fail, "right_wins": wins, "right_losses": losses,
            "paired_bootstrap_ci95": [_percentile(resamples, 0.025), _percentile(resamples, 0.975)],
            "bootstrap": {"samples": bootstrap_samples, "seed": seed, "unit": "paired_task", "method": "percentile"},
            "mcnemar_exact_two_sided_p": _mcnemar_exact(wins, losses),
            "cost_comparison": {
                "left_mean_completion_tokens": None if left["evidence_level"] == "reference_code" else sum(row["completion_tokens"] for row in a) / count,
                "right_mean_completion_tokens": None if right["evidence_level"] == "reference_code" else sum(row["completion_tokens"] for row in b) / count,
                "latency_speedup_claimed": False,
            },
            "warnings": source_warnings + [
                "Task-level bootstrap/McNemar calculations are descriptive: duplicated or related tasks can violate independence.",
                "No training-seed variance, causal algorithm attribution, or latency speedup is established.",
            ],
            "errors": [],
        }
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        return {"schema_version": 1, "kind": "paired_code_comparison", "ok": False,
                "model_quality_comparison": False, "pass_at_1_difference": None,
                "paired_bootstrap_ci95": None, "mcnemar_exact_two_sided_p": None,
                "errors": [f"{type(exc).__name__}: {exc}"]}
