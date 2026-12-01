"""Immutable experiment identities. A plan is never evidence of a completed run."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REVISION = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
PACKAGES = ("posttrainlab", "torch", "transformers", "trl", "peft", "accelerate", "datasets", "vllm")


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def validate_config(config: dict) -> list[str]:
    errors = []
    if not isinstance(config, dict):
        return ["config must be a JSON object"]
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        errors.append("schema_version must be 1")
    model = config.get("model", {})
    if not isinstance(model, dict):
        return errors + ["model must be an object"]
    if not isinstance(model.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["id"]):
        errors.append("model.id must be a Hub owner/model identifier")
    if not isinstance(model.get("revision"), str) or not REVISION.fullmatch(model["revision"]):
        errors.append("model.revision must be an immutable 40-character commit")
    if not isinstance(model.get("license"), str) or not model["license"].strip():
        errors.append("model.license must be recorded")
    if model.get("trust_remote_code") is not False:
        errors.append("Phase 0 profiles require trust_remote_code=false")
    training = config.get("training", {})
    if not isinstance(training, dict):
        return errors + ["training must be an object"]
    if training.get("backend") != "trl" or training.get("version") != "1.19.0":
        errors.append("the selected API baseline is trl==1.19.0")
    if not isinstance(training.get("method"), str) or training["method"] not in {"sft", "dpo", "grpo", "distillation", "async_grpo"}:
        errors.append("unsupported training.method")
    if training.get("method") == "grpo" and (not isinstance(training.get("loss_type"), str) or training["loss_type"] not in {"grpo", "dapo", "gspo"}):
        errors.append("GRPO profiles require explicit loss_type: grpo/dapo/gspo")
    resources = config.get("resources", {})
    if not isinstance(resources, dict):
        return errors + ["resources must be an object"]
    for name in ("gpu_count", "max_sequence_tokens", "max_new_tokens", "rollout_group_size", "max_tool_calls"):
        if type(resources.get(name)) is not int or resources[name] < 1:
            errors.append(f"resources.{name} must be a positive integer")
    if training.get("method") in ("grpo", "async_grpo") and (type(resources.get("rollout_group_size")) is not int or resources["rollout_group_size"] < 2):
        errors.append("group-relative optimization requires rollout_group_size >= 2")
    if type(resources.get("max_sequence_tokens")) is int and type(resources.get("max_new_tokens")) is int:
        if resources["max_new_tokens"] >= resources["max_sequence_tokens"]:
            errors.append("max_new_tokens must leave room for the prompt")
    if training.get("method") == "async_grpo" and (type(resources.get("gpu_count")) is not int or resources["gpu_count"] < 2):
        errors.append("TRL AsyncGRPO requires separate generation/training GPUs")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        errors.append("seed must be a nonnegative integer")
    licenses = config.get("allowed_data_licenses")
    if not isinstance(licenses, list) or not licenses or any(not isinstance(x, str) or not x.strip() for x in licenses):
        errors.append("allowed_data_licenses must be a nonempty string list")
    try:
        canonical_sha256(config)
    except (TypeError, ValueError):
        errors.append("config must contain finite JSON values")
    return errors


def build_run_manifest(config: dict, dataset_paths: list[Path], protocol: dict,
                       code_revision: str, *, dirty: bool = False,
                       allow_fixture: bool = False) -> dict:
    from .data import audit_dataset

    errors = validate_config(config)
    if not isinstance(code_revision, str) or not REVISION.fullmatch(code_revision):
        errors.append("code_revision must be a 40-character Git commit")
    if dirty:
        errors.append("commit the code before creating a reproducible run plan")
    if not isinstance(protocol, dict) or type(protocol.get("schema_version")) is not int or protocol["schema_version"] != 1:
        errors.append("evaluation protocol must be a schema_version=1 object")
    elif type(protocol.get("attempts_per_task")) is not int or protocol["attempts_per_task"] != 1 or protocol.get("split") != "test":
        errors.append("pass@1 protocol must select exactly one attempt per test task")
    if errors:
        return {"ok": False, "errors": errors}
    data = audit_dataset(dataset_paths, set(config["allowed_data_licenses"]))
    errors.extend(data["errors"])
    for split in ("train", "dev", "test"):
        if data["split_counts"].get(split, 0) == 0:
            errors.append(f"the plan must include the {split} partition")
    if data["fixture_records"] and not allow_fixture:
        errors.append("test fixtures require --allow-fixture and cannot substantiate model quality")
    try:
        protocol_hash = canonical_sha256(protocol)
    except (ValueError, TypeError):
        return {"ok": False, "errors": errors + ["protocol must contain finite JSON values"]}
    if errors:
        return {"ok": False, "errors": errors}
    # A location-independent set of file hashes: copies of the same bytes have the same identity.
    identity = {
        "config_sha256": canonical_sha256(config),
        "data_sha256": sorted(entry["sha256"] for entry in data["files"]),
        "protocol_sha256": protocol_hash,
        "code_revision": code_revision,
        "package_versions": package_versions(),
    }
    return {
        "ok": True, "schema_version": 1, "status": "planned",
        "evidence_level": "synthetic_fixture" if data["fixture_records"] else "admitted_inputs",
        "manifest_id": canonical_sha256(identity),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "identity": identity, "config": config, "protocol": protocol,
        "data_audit": data, "training_executed": False,
        "gpu_compatibility_verified": False, "errors": [],
    }


def inspect_upstream_snapshot(path: Path, as_of: str, max_age_days: int = 30) -> dict:
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"ok": False, "errors": [f"cannot read evidence: {type(exc).__name__}"]}
    errors = []
    if not isinstance(snapshot, dict):
        return {"ok": False, "errors": ["snapshot must be an object"]}
    if type(snapshot.get("schema_version")) is not int or snapshot["schema_version"] != 1:
        errors.append("snapshot.schema_version must be 1")
    if type(max_age_days) is not int or max_age_days < 0:
        return {"ok": False, "errors": errors + ["max_age_days must be a nonnegative integer"]}
    try:
        if not isinstance(snapshot.get("observed_at"), str) or not isinstance(as_of, str):
            raise ValueError("invalid timestamp types")
        observed = datetime.fromisoformat(snapshot["observed_at"].replace("Z", "+00:00"))
        if observed.tzinfo is None:
            raise ValueError("timestamp must include timezone")
        audit_date = datetime.fromisoformat(as_of).date()
    except (ValueError, TypeError):
        return {"ok": False, "errors": errors + ["invalid observed_at/as_of timestamps"]}
    age = (audit_date - observed.date()).days
    if age < 0 or age > max_age_days:
        errors.append("snapshot is future-dated or older than the allowed evidence window")
    repositories = snapshot.get("repositories", [])
    if not isinstance(repositories, list) or not repositories:
        return {"ok": False, "errors": errors + ["repositories must be nonempty"]}
    names = set()
    for repo in repositories:
        if not isinstance(repo, dict):
            errors.append("each repository must be an object")
            continue
        name = repo.get("repository", "")
        if not isinstance(name, str) or not name or name in names:
            errors.append("repository identifiers must be unique and nonempty")
            continue
        names.add(name)
        if type(repo.get("stars")) is not int or repo["stars"] < 0:
            errors.append(f"{name}: invalid stars")
        head = repo.get("default_branch_head")
        if not isinstance(head, dict) or not isinstance(head.get("sha"), str) or not REVISION.fullmatch(head["sha"]):
            errors.append(f"{name}: missing immutable default-branch revision")
        urls = repo.get("evidence_urls")
        if not isinstance(urls, list) or not urls or any(not isinstance(x, str) or not x.startswith("https://") for x in urls) or not isinstance(repo.get("license_spdx"), str) or not repo["license_spdx"]:
            errors.append(f"{name}: missing provenance or license metadata")
        release = repo.get("latest_release")
        if release is not None and (not isinstance(release, dict) or not isinstance(release.get("commit_sha"), str) or not REVISION.fullmatch(release["commit_sha"])):
            errors.append(f"{name}: release must resolve to a commit, not just a mutable tag")
    return {"ok": not errors, "age_days": age, "repository_count": len(repositories),
            "observed_at": snapshot["observed_at"], "as_of": as_of, "errors": errors,
            "note": "Validates the saved evidence contract; does not re-query GitHub or measure star growth."}

