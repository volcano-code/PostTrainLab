"""Synchronous, train-only, verifiable-reward GRPO on the pinned TRL API.

Only :func:`run_grpo` imports the optional model stack.  The production path
samples from the full vocabulary with Transformers, grades those exact samples
in the Docker verifier, and saves the actual optimizer and LoRA state.  A tiny
restricted-vocabulary fixture is separately labelled and never admitted by the
production launcher.

API baseline: TRL 1.19.0 / 39c749ed9ce139c594b4e8540fecd0b3cbcf19c9.
https://huggingface.co/docs/trl/v1.19.0/grpo_trainer
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .provenance import canonical_sha256, file_sha256
from .training_run import _environment, _input_changes, _postflight, _read_hashed


_VERSIONS = {"trl": "1.19.0", "transformers": "5.25.1", "peft": "0.22.0"}
_FIELDS = {
    "max_prompt_tokens", "max_completion_length", "max_steps", "batch_size",
    "gradient_accumulation_steps", "num_generations", "learning_rate", "seed",
    "device", "dtype", "temperature", "top_p", "top_k", "beta", "num_iterations",
    "loss_type", "scale_rewards", "epsilon", "epsilon_high",
    "mask_truncated_completions", "activation_checkpointing", "lora",
}
_TASK_FIELDS = {"task_id", "task_family", "split", "prompt", "task_sha256"}


def _finite(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_grpo_config(config: Any) -> list[str]:
    """Validate the complete supported configuration without importing torch."""
    if not isinstance(config, dict):
        return ["config must be an object"]
    errors: list[str] = []
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        errors.append("schema_version must be 1")
    model = config.get("model")
    if not isinstance(model, dict):
        errors.append("model must be an object")
    else:
        if not isinstance(model.get("id"), str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["id"]
        ):
            errors.append("model.id must be a Hub owner/model identifier")
        if not isinstance(model.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            errors.append("model.revision must be an immutable lowercase 40-character commit")
        if model.get("trust_remote_code") is not False:
            errors.append("model.trust_remote_code must be false")
    if "mixed_train_preferences" in config:
        prior = config["mixed_train_preferences"]
        if (not isinstance(prior, dict) or set(prior) != {"manifest", "sha256"}
                or not isinstance(prior["manifest"], str) or not prior["manifest"].strip()
                or not isinstance(prior["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", prior["sha256"])):
            errors.append("mixed_train_preferences requires a manifest path and its pinned sha256")
    licenses = config.get("allowed_data_licenses")
    if not isinstance(licenses, list) or not licenses or any(
        not isinstance(value, str) or not value.strip() for value in licenses
    ):
        errors.append("allowed_data_licenses must be a nonempty string list")
    grpo = config.get("grpo")
    if not isinstance(grpo, dict):
        errors.append("grpo must be an object")
    else:
        if set(grpo) != _FIELDS:
            errors.append("grpo must declare exactly the supported explicit settings; unknown overrides are rejected")
        for key in ("max_prompt_tokens", "max_completion_length", "max_steps", "batch_size",
                    "gradient_accumulation_steps", "num_generations"):
            minimum = 2 if key == "num_generations" else 1
            if type(grpo.get(key)) is not int or grpo[key] < minimum:
                errors.append(f"grpo.{key} must be an integer >= {minimum}")
        if all(type(grpo.get(key)) is int and grpo[key] > 0 for key in (
            "batch_size", "gradient_accumulation_steps", "num_generations"
        )) and grpo["batch_size"] * grpo["gradient_accumulation_steps"] % grpo["num_generations"]:
            errors.append("batch_size * gradient_accumulation_steps must be divisible by num_generations")
        if type(grpo.get("seed")) is not int or not 0 <= grpo["seed"] < 2**32:
            errors.append("grpo.seed must be an integer in [0, 2**32-1]")
        if not _finite(grpo.get("learning_rate")) or grpo["learning_rate"] <= 0:
            errors.append("grpo.learning_rate must be finite and positive")
        for key, expected in (("temperature", 1.0), ("top_p", 1.0), ("beta", 0.0)):
            if not _finite(grpo.get(key)) or grpo[key] != expected:
                errors.append(f"this synchronous profile requires grpo.{key}={expected}")
        for key, expected in (("top_k", 0), ("num_iterations", 1)):
            if type(grpo.get(key)) is not int or grpo[key] != expected:
                errors.append(f"this synchronous profile requires grpo.{key}={expected}")
        if grpo.get("loss_type") not in ("grpo", "dr_grpo", "dapo"):
            errors.append("grpo.loss_type must be grpo, dr_grpo, or dapo")
        if grpo.get("scale_rewards") not in ("group", "batch", "none"):
            errors.append("grpo.scale_rewards must be group, batch, or none")
        for key in ("epsilon", "epsilon_high"):
            if not _finite(grpo.get(key)) or not 0 < grpo[key] < 1:
                errors.append(f"grpo.{key} must be finite and in (0, 1)")
        for key in ("mask_truncated_completions", "activation_checkpointing"):
            if type(grpo.get(key)) is not bool:
                errors.append(f"grpo.{key} must be boolean")
        if grpo.get("device") not in ("cpu", "cuda"):
            errors.append("grpo.device must be cpu or cuda")
        if grpo.get("dtype") not in ("float32", "bfloat16"):
            errors.append("grpo.dtype must be float32 or bfloat16")
        if grpo.get("device") == "cpu" and grpo.get("dtype") != "float32":
            errors.append("the CPU profile requires float32")
        lora = grpo.get("lora")
        if not isinstance(lora, dict) or set(lora) != {"enabled", "r", "alpha", "dropout", "target_modules"}:
            errors.append("grpo.lora must declare enabled, r, alpha, dropout, target_modules")
        else:
            if lora.get("enabled") is not True:
                errors.append("this profile requires LoRA")
            for key in ("r", "alpha"):
                if type(lora.get(key)) is not int or lora[key] < 1:
                    errors.append(f"grpo.lora.{key} must be a positive integer")
            if not _finite(lora.get("dropout")) or lora["dropout"] != 0:
                errors.append("LoRA dropout must be zero to match the rollout policy")
            targets = lora.get("target_modules")
            if not isinstance(targets, list) or not targets or any(
                not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.]+", value) for value in targets
            ):
                errors.append("grpo.lora.target_modules must be a nonempty module-name list")
            elif len(set(targets)) != len(targets):
                errors.append("grpo.lora.target_modules must be unique")
    try:
        canonical_sha256(config)
    except (ValueError, TypeError, OverflowError, RecursionError):
        errors.append("config must contain finite JSON values")
    return errors


def prepare_grpo_rows(tasks: list[dict], tokenizer: Any, max_prompt_tokens: int) -> tuple[list[dict], dict]:
    """Validate every frozen train prompt, with no filtering or truncation."""
    if type(max_prompt_tokens) is not int or max_prompt_tokens < 1:
        raise ValueError("max_prompt_tokens must be positive")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("the complete frozen train set is required")
    rows, token_ids = [], {}
    for task in tasks:
        if not isinstance(task, dict) or set(task) != _TASK_FIELDS or task.get("split") != "train":
            raise ValueError("GRPO accepts only the exact public train-task schema")
        if any(not isinstance(task.get(key), str) or not task[key].strip()
               for key in ("task_id", "task_family", "prompt")):
            raise ValueError("public train-task fields must be nonempty strings")
        if task["task_id"] in token_ids:
            raise ValueError("duplicate public train-task ID")
        if task["task_sha256"] != canonical_sha256({k: v for k, v in task.items() if k != "task_sha256"}):
            raise ValueError("public train-task content differs from its identity")
        messages = [{"role": "user", "content": task["prompt"]}]
        try:
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False, truncation=False, return_dict=False)
        except Exception as exc:
            raise ValueError(f"train chat template failed ({type(exc).__name__}); text withheld") from exc
        if not isinstance(ids, list) or not ids or any(type(value) is not int or value < 0 for value in ids):
            raise ValueError("chat template must return nonempty integer token IDs")
        if len(ids) > max_prompt_tokens:
            raise ValueError("a frozen train prompt exceeds max_prompt_tokens; the entire input is rejected")
        token_ids[task["task_id"]] = ids
        rows.append({"prompt": messages, "task_id": task["task_id"]})
    return rows, {
        "input_records": len(tasks), "accepted_records": len(tasks), "rejected_records": 0,
        "truncation": "reject_entire_dataset_on_any_overlength_prompt", "enable_thinking": False,
        "max_observed_prompt_tokens": max(map(len, token_ids.values())), "token_ids": token_ids,
    }


def reward_group_statistics(task_ids: list[str], rewards: list[float], advantages: list[float], group_size: int) -> list[dict]:
    """Audit actual TRL group ordering and nonzero advantages, including all-zero groups."""
    if type(group_size) is not int or group_size < 2:
        raise ValueError("group size must be >= 2")
    if not task_ids or len(task_ids) != len(rewards) or len(rewards) != len(advantages) or len(rewards) % group_size:
        raise ValueError("rollout/reward/advantage group lengths differ")
    if any(not _finite(value) for value in [*rewards, *advantages]):
        raise ValueError("nonfinite reward or advantage")
    groups = []
    for start in range(0, len(task_ids), group_size):
        ids, values, adv = task_ids[start:start + group_size], rewards[start:start + group_size], advantages[start:start + group_size]
        if len(set(ids)) != 1:
            raise ValueError("TRL generation group contains different task IDs")
        groups.append({
            "task_id": ids[0], "sample_count": group_size, "rewards": values,
            "mean_reward": statistics.mean(values), "sample_reward_variance": statistics.variance(values),
            "zero_variance": min(values) == max(values), "all_zero_reward": all(value == 0 for value in values),
            "advantages": adv, "nonzero_advantages": sum(value != 0 for value in adv),
        })
    return groups


def _decode_reward_completions(tokenizer: Any, completion_ids: list[list[int]]) -> list[str]:
    """Grade the sampled decoded text, never parsed/stripped reasoning fields."""
    if (not isinstance(completion_ids, list) or not completion_ids
            or any(not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids)
                   for ids in completion_ids)):
        raise ValueError("reward decoding requires nonempty sampled integer token sequences")
    texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if not isinstance(texts, list) or len(texts) != len(completion_ids) or any(not isinstance(text, str) for text in texts):
        raise ValueError("tokenizer did not return one decoded text per sampled completion")
    for text in texts:
        text.encode("utf-8")
    return texts


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _bundle_inputs(path: Path, config: dict, *, fixture: bool = False) -> tuple[dict, list[dict], dict[Path, str]]:
    from .rl_data import load_rl_bundle, rl_bundle_files
    # Private train verifiers are validated here and passed only to the reward
    # backend. Their source is never included in the trainer Dataset.
    manifest, public, _ = load_rl_bundle(path, allow_fixture=fixture, include_private=True)
    if not manifest.get("fixture") and manifest.get("source", {}).get("license") not in config["allowed_data_licenses"]:
        raise ValueError("RL bundle source license is not allowed by the training config")
    tracked = rl_bundle_files(path, manifest)
    grpo = config["grpo"]
    prompts_per_generation = grpo["batch_size"] * grpo["gradient_accumulation_steps"] // grpo["num_generations"]
    if len(public) % prompts_per_generation:
        raise ValueError("prompts per generation batch must divide the full train set; dropping a sampler tail is forbidden")
    return manifest, public, tracked


def mixed_train_tasks(public: list[dict], source_id: str, adapter: dict | None,
                      prior: dict, pairs: list[dict], prompts_per_batch: int) -> list[dict]:
    """Restrict the prompt pool using a validated TRAIN bundle. Never reuse responses."""
    if (prior["source_rl_bundle_id"] != source_id or prior["fixture"] is not False
            or prior["train_only"] is not True or prior["split"] != "train"
            or prior["task_ids"] != [row["task_id"] for row in public]
            or any(row["split"] != "train" for row in public)):
        raise ValueError("mixed-reward curriculum must match the frozen TRAIN source")
    origin = {k: v for k, v in prior["initial_sft_adapter"].items() if k != "source_kind"}
    if not adapter or origin != adapter:
        raise ValueError("mixed-reward curriculum requires the exact reloaded SFT origin")
    keys = {pair["task_id"] for pair in pairs}
    chosen = [task for task in public if task["task_id"] in keys]
    if (not chosen or len(chosen) != len(keys) or len(keys) != len(pairs)
            or len(chosen) % prompts_per_batch):
        raise ValueError("empty, duplicated, foreign or incomplete mixed-reward groups")
    return chosen


def _training_pool(config: dict, bundle: dict, public: list[dict], adapter: dict | None,
                   tracked: dict[Path, str]) -> list[dict]:
    if "mixed_train_preferences" not in config:
        return public
    from .preferences import load_preference_bundle
    spec = config["mixed_train_preferences"]
    path = Path(spec["manifest"]).resolve()
    if file_sha256(path) != spec["sha256"]:
        raise ValueError("mixed TRAIN manifest differs from its pin")
    prior, pairs, files = load_preference_bundle(path)
    if (files.get(path) != spec["sha256"] or any(k in tracked and tracked[k] != v for k, v in files.items())):
        raise ValueError("mixed TRAIN inputs changed while opening the bundle")
    tracked.update(files)
    g = config["grpo"]
    prompts = g["batch_size"] * g["gradient_accumulation_steps"] // g["num_generations"]
    return mixed_train_tasks(public, bundle["bundle_id"], adapter, prior, pairs, prompts)


def _checked_adapter(sft_run: Path | None, sft_reload: Path | None, config: dict) -> tuple[Path | None, dict | None, dict[Path, str]]:
    if sft_run is None:
        if sft_reload is not None:
            raise ValueError("an SFT reload report requires its matching SFT run")
        return None, None, {}
    if sft_reload is None:
        raise ValueError("SFT initialization requires its independent successful reload report")
    from .generation import _adapter_from_run
    path, metadata, tracked = _adapter_from_run(Path(sft_run).resolve(), config["model"])
    adapter, _ = _read_hashed(path / "adapter_config.json")
    expected = config["grpo"]["lora"]
    if (adapter.get("r") != expected["r"] or adapter.get("lora_alpha") != expected["alpha"]
            or adapter.get("lora_dropout") != expected["dropout"]
            or sorted(adapter.get("target_modules") or []) != sorted(expected["target_modules"])):
        raise ValueError("SFT adapter LoRA settings differ from the GRPO configuration")
    from .reload import validate_sft_reload_evidence
    reload_identity, reload_tracked = validate_sft_reload_evidence(Path(sft_run).resolve(), Path(sft_reload).resolve())
    if any(reload_identity.get("runtime", {}).get(name) != config["grpo"][name] for name in ("device", "dtype")):
        raise ValueError("SFT reload runtime must match the GRPO continuation device and dtype")
    metadata["reload_verification"] = reload_identity
    tracked.update(reload_tracked)
    return path, metadata, tracked


def launch_grpo(config_path: str | Path, rl_bundle: str | Path, output_dir: str | Path,
                *, check_only: bool = False, sft_run: str | Path | None = None,
                sft_reload: str | Path | None = None) -> dict:
    """Validate a committed real-data run, or execute and bind its evidence.

    Check-only neither imports the training stack nor creates the output path.
    Only train bundle bytes are opened; dev/test are not an input to this API.
    """
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "grpo_launch", "ok": False, "status": "validation_failed",
        "check_only": check_only, "training_attempted": False, "training_executed": False,
        "model_quality_evaluated": False, "dev_contents_opened": False, "test_contents_opened": False,
        "created_at": datetime.now(timezone.utc).isoformat(), "errors": [],
    }
    try:
        config_path, bundle_path, output = Path(config_path).resolve(), Path(rl_bundle).resolve(), Path(output_dir).resolve()
        if output.exists():
            raise ValueError("output directory already exists; use a new run directory")
        config, digest = _read_hashed(config_path)
        errors = validate_grpo_config(config)
        if errors:
            raise ValueError("invalid GRPO configuration: " + "; ".join(errors))
        bundle, public, tracked = _bundle_inputs(bundle_path, config)
        tracked[config_path] = digest
        _, adapter, adapter_files = _checked_adapter(None if sft_run is None else Path(sft_run),
                                                     None if sft_reload is None else Path(sft_reload), config)
        tracked.update(adapter_files)
        public = _training_pool(config, bundle, public, adapter, tracked)
        from .cli import code_checkout
        head, dirty = code_checkout()
        if dirty or not isinstance(head, str) or not re.fullmatch(r"[0-9a-f]{40}", head):
            raise ValueError("training requires a clean committed PostTrainLab checkout")
        identity = {
            "code_revision": head, "config_sha256": digest, "model": copy.deepcopy(config["model"]),
            "rl_bundle_sha256": tracked[bundle_path], "rl_bundle_id": bundle["bundle_id"],
            "rl_bundle_files": copy.deepcopy(bundle["files"]), "train_task_ids": [row["task_id"] for row in public],
            "initial_sft_adapter": adapter, "environment": _environment(),
        }
        report.update(identity=identity, run_identity=canonical_sha256(identity))
        errors = _input_changes(tracked)
        if errors:
            raise ValueError("; ".join(errors))
        if check_only:
            report.update(ok=True, status="validated")
            return report
        report.update(status="running", training_attempted=True, training_executed=None)
        result, invocation_errors = None, []
        try:
            result = run_grpo(config, bundle_path, output, sft_run=sft_run, sft_reload=sft_reload)
        except Exception as exc:
            invocation_errors.append(f"training invocation failed: {type(exc).__name__}: {exc}")
            if (output / "grpo_result.json").is_file():
                try:
                    result, _ = _read_hashed(output / "grpo_result.json")
                except (OSError, ValueError):
                    invocation_errors.append("trainer failure report is unreadable")
        changed = _postflight(tracked, head)
        if isinstance(result, dict):
            report.update(trainer_result=result, training_executed=result.get("training_executed"))
            if not invocation_errors and (result.get("status") != "completed" or result.get("training_executed") is not True
                                          or type(result.get("global_step")) is not int or result["global_step"] < 1):
                invocation_errors.append("trainer did not verify a completed optimizer update")
        else:
            invocation_errors.append("trainer did not produce a result object")
        report["errors"] = invocation_errors + changed
        report.update(ok=not report["errors"], status="invalidated" if changed else ("completed" if not report["errors"] else "failed"),
                      completed_at=datetime.now(timezone.utc).isoformat())
        if output.is_dir():
            with (output / "training_run.json").open("x", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report.update(ok=False, status="failed" if report["training_attempted"] else "validation_failed")
    return report


def run_grpo(config: dict, rl_bundle: str | Path, output_dir: str | Path, *,
             model: Any = None, tokenizer: Any = None, evidence_level: str = "real_data_grpo",
             sft_run: str | Path | None = None, sft_reload: str | Path | None = None,
             fixture_code_token_ids: list[int] | None = None,
             fixture_sandbox: Any = None,
             fixture_base_path: str | Path | None = None) -> dict:
    """Run actual GRPO; injection is confined to explicit software fixtures.

    ``fixture_sandbox`` exists solely for tests of integration plumbing. The
    canonical CPU smoke leaves it unset and requires real Docker. Fixed rolls,
    reward replacement, held-out data, and custom rollout callbacks are not
    accepted. Failures persist partial evidence and are re-raised.
    """
    errors = validate_grpo_config(config)
    if errors:
        raise ValueError("invalid GRPO configuration: " + "; ".join(errors))
    if evidence_level not in ("real_data_grpo", "software_fixture"):
        raise ValueError("unsupported evidence_level")
    fixture = evidence_level == "software_fixture"
    injected = model is not None or tokenizer is not None
    if injected and (not fixture or model is None or tokenizer is None):
        raise ValueError("model/tokenizer injection together requires software_fixture evidence")
    if (fixture_code_token_ids is not None or fixture_sandbox is not None) and (not fixture or not injected):
        raise ValueError("restricted sampling or backend injection requires an explicit injected software fixture")
    if fixture and (sft_run is not None or sft_reload is not None):
        raise ValueError("a software fixture cannot claim production SFT initialization")
    if fixture_base_path is not None and (not fixture or not injected):
        raise ValueError("a local fixture base requires explicit injected software_fixture evidence")
    fixture_base = None
    if fixture_base_path is not None:
        from .reload import artifact_inventory
        fixture_path = Path(fixture_base_path).resolve()
        files = artifact_inventory(fixture_path)
        if not {"config.json", "model.safetensors"}.issubset(files):
            raise ValueError("the fixture base must contain saved config and safetensors weights")
        fixture_base = {"path": str(fixture_path), "files": files, "sha256": canonical_sha256(files)}
    config = copy.deepcopy(config)
    output, bundle_path = Path(output_dir).resolve(), Path(rl_bundle).resolve()
    if output.exists():
        raise FileExistsError("GRPO output directory must not already exist")
    bundle, public, tracked = _bundle_inputs(bundle_path, config, fixture=fixture)
    implementation_path = Path(__file__).resolve()
    tracked[implementation_path] = file_sha256(implementation_path)
    adapter_path, adapter_metadata, adapter_tracked = _checked_adapter(None if sft_run is None else Path(sft_run),
                                                                      None if sft_reload is None else Path(sft_reload), config)
    tracked.update(adapter_tracked)
    public = _training_pool(config, bundle, public, adapter_metadata, tracked)
    from .cli import code_checkout
    head, dirty = code_checkout()
    if not re.fullmatch(r"[0-9a-f]{40}", head) or (dirty and not fixture):
        raise ValueError("production GRPO requires clean committed source")
    identity = {
        "model": copy.deepcopy(config["model"]), "config_sha256": canonical_sha256(config),
        "rl_bundle_id": bundle["bundle_id"], "rl_bundle_sha256": tracked[bundle_path],
        "code_revision": head, "source_dirty": dirty, "initial_sft_adapter": adapter_metadata,
        "evidence_level": evidence_level, "grpo_implementation_sha256": tracked[implementation_path],
    }
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {
        "schema_version": 1, "kind": "grpo_training", "status": "running",
        "training_attempted": False, "training_executed": False, "model_quality_evaluated": False,
        "gpu_compatibility_verified": False, "pretrained_qwen35_validated": False,
        "evidence_level": evidence_level, "identity": identity, "run_identity": canonical_sha256(identity),
        "config": config, "config_sha256": canonical_sha256(config),
        "model": {**config["model"], "injected_fixture": injected},
        "initial_sft_adapter": adapter_metadata, "admitted_train_task_ids": [row["task_id"] for row in public],
        "dev_data_consumed": False, "test_data_consumed": False, "consumed_ids": {"train": []},
        "fixture_restricted_vocabulary": fixture_code_token_ids,
        "injected_fixture_sandbox": fixture_sandbox is not None,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    started, timings = time.perf_counter(), {}
    generated, forward = Counter(), Counter()
    sampled_tasks, trained_tasks = Counter(), Counter()
    current_rollout_rows, consumed_probe_rows = {}, {}
    group_records, gradient_steps = [], []
    reward, trainer = None, None
    _atomic_json(output / "grpo_result.json", result)
    if fixture_base is not None:
        result["fixture_base"] = fixture_base

    def capture_cost() -> None:
        result["consumed_ids"]["train"] = list(trained_tasks)
        result["cost"] = {
            "scope": "actual generated samples and successful policy-loss forwards; verifier wall time is included in training wall time",
            "generation": dict(generated), "loss_forwards": dict(forward),
            "sampled_task_exposures": dict(sampled_tasks), "trained_task_exposures": dict(trained_tasks),
            "wall_seconds": {**timings, "total": time.perf_counter() - started},
            "gpu_memory": {"measured": False, "peak_allocated_bytes": None, "peak_reserved_bytes": None},
        }
        result["group_statistics"] = {
            "groups": len(group_records), "all_zero_reward_groups": sum(item["all_zero_reward"] for item in group_records),
            "zero_variance_groups": sum(item["zero_variance"] for item in group_records),
            "nonzero_advantages": sum(item["nonzero_advantages"] for item in group_records),
            "records": group_records,
        }
        result["gradient_steps"] = gradient_steps

    try:
        os.environ["USE_HUB_KERNELS"] = "NO"
        versions = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "trl", "peft", "datasets", "accelerate")}
        if any(versions[name] != expected for name, expected in _VERSIONS.items()):
            raise RuntimeError("GRPO requires the exact pinned TRL/Transformers/PEFT API versions")
        result["environment_versions"] = versions
        # Reward preflight precedes expensive model loading. No execution of a
        # candidate ever falls back to host Python when Docker is unavailable.
        from .rewards import VerifiedCodeReward
        reward = VerifiedCodeReward(bundle_path, output / "rewards.jsonl", policy_identity=identity,
                                    sandbox=fixture_sandbox, allow_fixture=fixture,
                                    evidence_level="software_fixture" if fixture else "model_training")
        result["reward_preflight"] = reward.preflight()
        if result["reward_preflight"].get("ok") is not True:
            raise RuntimeError("reward sandbox preflight did not succeed")
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, TrainerCallback, set_seed
        from trl import GRPOConfig, GRPOTrainer
        from .generation import _eos_token_ids
        from .reload import reload_probe_prefix_sha256

        grpo = config["grpo"]
        if os.environ.get("WORLD_SIZE", "1") != "1":
            raise RuntimeError("this GRPO adapter requires exactly one training process")
        if grpo["device"] == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            if grpo["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("bfloat16 requested but unsupported by this CUDA device")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        set_seed(grpo["seed"])
        loading_started = time.perf_counter()
        if not injected:
            model = AutoModelForCausalLM.from_pretrained(
                config["model"]["id"], revision=config["model"]["revision"], trust_remote_code=False,
                dtype=torch.float32 if grpo["dtype"] == "float32" else torch.bfloat16,
                use_safetensors=True, use_kernels=False, attn_implementation="sdpa",
            )
            tokenizer = AutoTokenizer.from_pretrained(config["model"]["id"], revision=config["model"]["revision"], trust_remote_code=False)
        if model.use_kernels:
            raise RuntimeError("the fixture must be loaded with use_kernels=False before injection")
        model.set_attn_implementation("sdpa")
        if model.config._attn_implementation != "sdpa":
            raise RuntimeError("the frozen profile requires SDPA attention")
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("tokenizer needs an existing pad or EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        template = tokenizer.get_chat_template()
        if not isinstance(template, str) or not template:
            raise ValueError("a nonempty tokenizer chat template is required")
        result["chat_template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
        if adapter_metadata is not None and result["chat_template_sha256"] != adapter_metadata["chat_template_sha256"]:
            raise ValueError("SFT and GRPO chat-template identities differ")
        rows, preparation = prepare_grpo_rows(public, tokenizer, grpo["max_prompt_tokens"])
        prompt_ids_by_task = preparation.pop("token_ids")
        result["row_preparation"] = preparation
        max_positions = getattr(model.config, "max_position_embeddings", None)
        if isinstance(max_positions, int) and preparation["max_observed_prompt_tokens"] + grpo["max_completion_length"] > max_positions:
            raise ValueError("prompt plus completion budget exceeds the model context window")
        eos = sorted(_eos_token_ids(model.generation_config.eos_token_id, tokenizer.eos_token_id))
        allowed = fixture_code_token_ids
        if allowed is not None:
            if (not isinstance(allowed, list) or len(allowed) < 2 or len(set(allowed)) != len(allowed)
                    or any(type(token) is not int or not 0 <= token < model.config.vocab_size for token in allowed)
                    or set(allowed) & (set(tokenizer.all_special_ids) | set(eos))):
                raise ValueError("fixture code token IDs must be distinct ordinary vocabulary tokens")
            if grpo["max_completion_length"] != 1 or grpo["mask_truncated_completions"]:
                raise ValueError("the restricted software fixture requires one-token completions and explicit retention of length-capped samples")
        # Start from *all* pinned GenerationConfig defaults, not a checkpoint's
        # optional sampling/filtering/forcing rules. Record the complete result.
        decoding = GenerationConfig().to_dict()
        decoding.update(max_new_tokens=grpo["max_completion_length"], do_sample=True, temperature=1.0,
                        top_p=1.0, top_k=0, min_p=None, repetition_penalty=1.0, num_beams=1,
                        pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
                        eos_token_id=eos, use_cache=True, return_dict_in_generate=False,
                        suppress_tokens=None if allowed is None else [token for token in range(model.config.vocab_size) if token not in allowed])
        decoding.pop("disable_compile", None)  # TRL explicitly supplies this keyword.
        model.generation_config = GenerationConfig(**decoding, disable_compile=True)
        result["model"].update(class_name=type(model).__name__, model_type=model.config.model_type,
                               loading_api="injected_offline_fixture" if injected else "AutoModelForCausalLM",
                               hub_kernels=False, attention_implementation="sdpa", text_only=True,
                               model_config_sha256=canonical_sha256(model.config.to_dict()))
        lora = grpo["lora"]
        modules = [name for name, _ in model.named_modules()]
        matched = {target: [name for name in modules if name == target or name.endswith("." + target)] for target in lora["target_modules"]}
        if any(not names for names in matched.values()):
            raise ValueError("a configured LoRA module does not exist in the loaded model")
        peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=0.0,
                                 target_modules=lora["target_modules"], bias="none", task_type="CAUSAL_LM",
                                 revision=config["model"]["revision"])
        if adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True,
                                              local_files_only=True, use_safetensors=True)
            peft_config = None  # Continue the saved adapter; do not create another.
        timings["model_and_tokenizer_loading"] = time.perf_counter() - loading_started

        class Gradients(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
                values = [parameter.grad.detach().float().norm() for parameter in model.parameters() if parameter.grad is not None]
                if not values:
                    raise RuntimeError("optimizer step has no gradients")
                norm = torch.stack(values).norm().item()
                if not math.isfinite(norm):
                    raise RuntimeError("optimizer step has nonfinite gradients")
                gradient_steps.append({"optimizer_step": state.global_step + 1, "gradient_l2_norm": norm})

            def on_optimizer_step(self, args, state, control, **kwargs):
                result["training_executed"] = True
                result["optimizer_steps_completed"] = state.global_step + 1

        class MeasuredGRPOTrainer(GRPOTrainer):
            def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
                if completion_ids_list != self._posttrainlab_generated[1]:
                    raise RuntimeError("reward token IDs differ from the actual generated completions")
                # Qwen response parsing can add reasoning_content/tool fields
                # even when enable_thinking=False. This code-only profile grades
                # all decoded sample text, so reasoning/prose is a model format
                # failure instead of an infrastructure error or hidden repair.
                texts = _decode_reward_completions(self._tokenizer, completion_ids_list)
                self._posttrainlab_reward_texts = texts
                raw_messages = [[{"role": "assistant", "content": text}] for text in texts]
                return super()._calculate_rewards(inputs, prompts, raw_messages, completion_ids_list)

            def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, *args, **kwargs):
                values = super()._get_per_token_logps_and_entropies(
                    model, input_ids, attention_mask, logits_to_keep, *args, **kwargs)
                if allowed is not None and "fixture_logprob_comparison" not in result:
                    support = kwargs.get("sampling_mask")
                    if support is None or support.shape[-1] != len(allowed):
                        raise RuntimeError("restricted fixture sampling support did not reach the policy loss")
                    # A tiny fixture-only independent numerical check of TRL's
                    # fused head against explicit restricted log_softmax. This
                    # does not replace the real differentiable training forward.
                    with torch.no_grad():
                        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
                        logits = logits[:, :-1, :][:, -logits_to_keep:, :].float()[..., allowed]
                        targets = input_ids[:, -logits_to_keep:]
                        indices = torch.zeros_like(targets)
                        for position, token in enumerate(allowed):
                            indices[targets == token] = position
                        expected_logps = torch.log_softmax(logits, dim=-1).gather(-1, indices.unsqueeze(-1)).squeeze(-1)
                        difference = (values[0].detach().float() - expected_logps).abs().max().item()
                        if not torch.allclose(values[0].detach().float(), expected_logps, atol=1e-6, rtol=1e-6):
                            raise RuntimeError("fixture policy logprobs do not match the actual sampling support")
                    result["fixture_logprob_comparison"] = {
                        "verified": True, "maximum_absolute_difference": difference,
                        "method": "TRL fused support_ids logprobs compared with explicit log_softmax over the same sampled vocabulary",
                        "entropy_metric_scope": "TRL reports full-vocabulary entropy even with support_ids; entropy bonus is disabled",
                    }
                return values

            def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
                expected = [prompt_ids_by_task[row["task_id"]] for row in self._posttrainlab_inputs]
                if prompt_ids != expected:
                    raise RuntimeError("TRL tokenized prompts differ from the validated complete train prompts")
                before_generation = time.perf_counter()
                completions, logps, support = super()._generate_single_turn(
                    prompt_ids, images, multimodal_fields, num_generations, has_tool_images=has_tool_images)
                timings["generation"] = timings.get("generation", 0.0) + time.perf_counter() - before_generation
                if len(completions) != len(expected) or any(not ids or len(ids) > grpo["max_completion_length"] for ids in completions):
                    raise RuntimeError("generation returned an invalid sample count or token budget")
                if allowed is not None:
                    if any(token not in allowed for ids in completions for token in ids):
                        raise RuntimeError("fixture sampling violated its recorded token support")
                    # TRL's fused head accepts per-position support_ids. This
                    # makes both sampling and the policy gradient use the same
                    # normalized distribution instead of a biased full-vocab loss.
                    support = [[list(allowed) for _ in ids] for ids in completions]
                self._posttrainlab_generated = (prompt_ids, completions)
                generated.update(batches=1, samples=len(completions), prompt_tokens=sum(map(len, prompt_ids)), completion_tokens=sum(map(len, completions)))
                sampled_tasks.update(row["task_id"] for row in self._posttrainlab_inputs)
                return completions, logps, support

            def _generate_and_score_completions(self, inputs):
                self._posttrainlab_inputs = inputs
                scored = super()._generate_and_score_completions(inputs)
                ids = [row["task_id"] for row in inputs]
                advantages = scored["advantages"].detach().float().cpu().tolist()
                groups = reward_group_statistics(ids, reward.last_batch_rewards, advantages, grpo["num_generations"])
                batch_index = generated["batches"]
                group_records.extend({"generation_batch": batch_index, **group} for group in groups)
                prompt_ids, completion_ids = self._posttrainlab_generated
                ledger = reward.last_batch_records
                if len(ledger) != len(ids):
                    raise RuntimeError("reward ledger lost a generated completion")
                rollout_ids = []
                current_rollout_rows.clear()
                with (output / "rollouts.jsonl").open("a", encoding="utf-8") as handle:
                    for index, task_id in enumerate(ids):
                        decoded_hash = hashlib.sha256(self._posttrainlab_reward_texts[index].encode("utf-8")).hexdigest()
                        if (ledger[index].get("task_id") != task_id
                                or ledger[index].get("completion_token_ids_sha256") != canonical_sha256(completion_ids[index])
                                or ledger[index].get("completion_sha256") != decoded_hash
                                or ledger[index].get("reward") != reward.last_batch_rewards[index]):
                            raise RuntimeError("reward ledger does not match the exact sampled task, tokens, decoded text and reward")
                        record = {
                            "generation_batch": batch_index, "sample_index": index, "task_id": task_id,
                            "prompt_tokens": len(prompt_ids[index]), "completion_token_ids": completion_ids[index],
                            "completion_tokens": len(completion_ids[index]),
                            "decoded_completion_sha256": decoded_hash,
                            "termination": "eos" if completion_ids[index][-1] in eos else "length",
                            "reward": reward.last_batch_rewards[index], "advantage": advantages[index],
                            "active_loss_tokens": int(scored["completion_mask"][index].sum().item()),
                            "reward_record_sha256": ledger[index]["record_sha256"],
                            "source_sequence_sha256": canonical_sha256(prompt_ids[index] + completion_ids[index]),
                            "prefix_plus_next_token_sha256": reload_probe_prefix_sha256(prompt_ids[index] + completion_ids[index]),
                        }
                        record["rollout_id"] = canonical_sha256({"run_identity": result["run_identity"], **record})
                        rollout_ids.append(record["rollout_id"])
                        if record["active_loss_tokens"] > 0:
                            current_rollout_rows[record["rollout_id"]] = {
                                "_posttrainlab_id": task_id, "rollout_id": record["rollout_id"],
                                "input_ids": list(prompt_ids[index]) + list(completion_ids[index]),
                            }
                        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                scored["_posttrainlab_task_ids"] = ids
                scored["_posttrainlab_rollout_ids"] = rollout_ids
                return scored

            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                copied = dict(inputs)
                task_ids = copied.pop("_posttrainlab_task_ids")
                rollout_ids = copied.pop("_posttrainlab_rollout_ids")
                loss = super().compute_loss(model, copied, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
                forward.update(batches=1, samples=len(task_ids), prompt_tokens=int(copied["prompt_mask"].sum().item()),
                               active_completion_tokens=int(copied["completion_mask"].sum().item()))
                trained_tasks.update(task_ids)
                for task_id, rollout_id in zip(task_ids, rollout_ids):
                    row = current_rollout_rows.get(rollout_id)
                    if row is not None and task_id not in consumed_probe_rows and len(consumed_probe_rows) < 2:
                        consumed_probe_rows[task_id] = row
                with (output / "loss_forwards.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"before_optimizer_step": self.state.global_step + 1, "rollout_ids": rollout_ids}) + "\n")
                return loss

        trainer = MeasuredGRPOTrainer(
            model=model, processing_class=tokenizer, train_dataset=Dataset.from_list(rows),
            reward_funcs=reward, peft_config=peft_config, callbacks=[Gradients()],
            args=GRPOConfig(
                output_dir=str(output), max_steps=grpo["max_steps"],
                per_device_train_batch_size=grpo["batch_size"], gradient_accumulation_steps=grpo["gradient_accumulation_steps"],
                steps_per_generation=grpo["gradient_accumulation_steps"], num_generations=grpo["num_generations"],
                max_completion_length=grpo["max_completion_length"], learning_rate=grpo["learning_rate"],
                seed=grpo["seed"], data_seed=grpo["seed"], temperature=1.0, top_p=1.0, top_k=0, min_p=None,
                beta=0.0, num_iterations=1, loss_type=grpo["loss_type"], scale_rewards=grpo["scale_rewards"],
                epsilon=grpo["epsilon"], epsilon_high=grpo["epsilon_high"],
                importance_sampling_level="token", multi_objective_aggregation="sum_then_normalize",
                mask_truncated_completions=grpo["mask_truncated_completions"], use_vllm=False,
                generation_kwargs=decoding, chat_template_kwargs={"enable_thinking": False, "truncation": False},
                disable_dropout=True, entropy_coef=0.0, use_adaptive_entropy=False, top_entropy_quantile=1.0,
                cast_lm_head_to_fp32=False, use_liger_kernel=False, shuffle_dataset=True,
                remove_unused_columns=False, optim="adamw_torch", weight_decay=0.0,
                lr_scheduler_type="constant", max_grad_norm=1.0, warmup_steps=0,
                activation_checkpointing=grpo["activation_checkpointing"],
                activation_checkpointing_kwargs={"use_reentrant": False},
                use_cpu=grpo["device"] == "cpu", bf16=grpo["dtype"] == "bfloat16", fp16=False,
                report_to="none", disable_tqdm=True, save_strategy="steps", save_steps=grpo["max_steps"],
                save_total_limit=1, save_only_model=False, eval_strategy="no", logging_strategy="steps", logging_steps=1,
                dataloader_num_workers=0, dataloader_drop_last=False, log_completions=False,
            ),
        )
        result["resolved_generation"] = trainer.generation_config.to_dict()
        result["resolved_generation_sha256"] = canonical_sha256(result["resolved_generation"])
        result["policy_sampling_alignment"] = {
            "temperature": 1.0, "full_vocabulary": allowed is None, "dropout_disabled": True,
            "fixture_support_ids_in_loss": allowed is not None, "num_iterations": 1,
            "off_policy_sampling_engine": False,
            "reward_decode": "raw sampled token batch_decode; skip_special_tokens=true; clean_up_tokenization_spaces=false; no reasoning-field extraction",
        }
        parameters = {name: parameter for name, parameter in trainer.model.named_parameters() if parameter.requires_grad}
        if not parameters:
            raise RuntimeError("model has no trainable parameters")

        def fingerprint(parameter):
            return hashlib.sha256(parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

        before = {name: fingerprint(parameter) for name, parameter in parameters.items()}
        result["trainable_parameters"] = {
            "count": sum(parameter.numel() for parameter in parameters.values()),
            "total_parameter_count": sum(parameter.numel() for parameter in trainer.model.parameters()),
            "tensor_names": list(parameters), "matched_lora_modules": matched, "before_sha256": before,
        }
        if _input_changes(tracked):
            raise RuntimeError("frozen inputs changed before the first optimizer step")
        result["training_attempted"] = True
        if grpo["device"] == "cuda":
            torch.cuda.synchronize()
        training_started = time.perf_counter()
        outcome = trainer.train()
        if grpo["device"] == "cuda":
            torch.cuda.synchronize()
        timings["optimizer_training_including_generation_and_reward"] = time.perf_counter() - training_started
        result["global_step"] = int(trainer.state.global_step)
        if result["global_step"] != grpo["max_steps"] or len(gradient_steps) != grpo["max_steps"]:
            raise RuntimeError("optimizer steps differ from the frozen budget")
        if not any(item["gradient_l2_norm"] > 0 for item in gradient_steps):
            raise RuntimeError("GRPO produced no nonzero gradient; zero-variance/truncated groups are not optimization success")
        if any(not torch.isfinite(parameter).all().item() for parameter in parameters.values()):
            raise RuntimeError("GRPO produced nonfinite trainable parameters")
        after = {name: fingerprint(parameter) for name, parameter in parameters.items()}
        changed = [name for name in parameters if before[name] != after[name]]
        if not changed:
            raise RuntimeError("GRPO changed no trainable parameter")
        optimizer_state = list(trainer.optimizer.state.values())
        optimizer_steps = sorted(set(int(entry["step"].item()) if hasattr(entry.get("step"), "item") else int(entry["step"])
                                     for entry in optimizer_state if "step" in entry))
        if not optimizer_steps or max(optimizer_steps) != grpo["max_steps"]:
            raise RuntimeError("actual Adam state does not prove the requested optimizer updates")
        result["reward_verification"] = reward.finish()
        if result["reward_verification"].get("ok") is not True:
            raise RuntimeError("reward final integrity verification failed")
        final_changes = _input_changes(tracked) if fixture else _postflight(tracked, head)
        if final_changes:
            raise RuntimeError("; ".join(final_changes))
        if any(isinstance(value, (int, float)) and not math.isfinite(value) for value in outcome.metrics.values()):
            raise RuntimeError("training produced a nonfinite aggregate metric")
        from .reload import artifact_inventory, bind_reload_probe, capture_reload_probe

        probe_started = time.perf_counter()
        probe = capture_reload_probe(
            trainer.model, consumed_probe_rows.values(), output, consumed_train_ids=trained_tasks,
            config=config, chat_template_sha256=result["chat_template_sha256"],
            evidence_level=evidence_level, trainable_parameter_sha256=after, training_kind="grpo",
        )
        timings["reload_probe_capture"] = time.perf_counter() - probe_started
        model_output = output / "model"
        trainer.save_model(str(model_output))
        tokenizer.save_pretrained(str(model_output))
        trainer.save_state()
        checkpoint = output / f"checkpoint-{result['global_step']}"
        if not all((checkpoint / name).is_file() for name in ("optimizer.pt", "scheduler.pt", "trainer_state.json")):
            raise RuntimeError("final optimizer checkpoint is incomplete")
        paths = list(model_output.rglob("*"))
        if any(path.is_symlink() for path in paths):
            raise RuntimeError("model artifacts must not include symlinks")
        inventory = {path.relative_to(model_output).as_posix(): file_sha256(path) for path in sorted(paths) if path.is_file()}
        if not {"adapter_config.json", "adapter_model.safetensors"}.issubset(inventory):
            raise RuntimeError("saved LoRA model is incomplete")
        result.update(model_artifact_sha256=inventory, model_artifact_identity=canonical_sha256(inventory))
        result["reload_probe"] = bind_reload_probe(probe, result["model_artifact_identity"])
        result["checkpoint_sha256"] = {path.relative_to(checkpoint).as_posix(): file_sha256(path) for path in sorted(checkpoint.rglob("*")) if path.is_file()}
        result["evidence_sha256"] = {name: file_sha256(output / name) for name in ("rewards.jsonl", "rollouts.jsonl", "loss_forwards.jsonl")}
        result["trainable_parameters"]["after_sha256"] = after
        if fixture_base is not None and artifact_inventory(Path(fixture_base["path"])) != fixture_base["files"]:
            raise RuntimeError("the original fixture base changed during GRPO training")
        if adapter_path is not None:
            _, current_adapter, current_adapter_files = _checked_adapter(Path(sft_run), Path(sft_reload), config)
            if current_adapter != adapter_metadata or current_adapter_files != adapter_tracked:
                raise RuntimeError("initial SFT model/probe inventory changed during GRPO training")
        final_changes = _input_changes(tracked) if fixture else _postflight(tracked, head)
        if final_changes:
            raise RuntimeError("; ".join(final_changes))
        capture_cost()
        if grpo["device"] == "cuda":
            device = torch.cuda.current_device()
            result["cost"]["gpu_memory"] = {
                "measured": True, "device_name": torch.cuda.get_device_properties(device).name,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "scope": "CUDA preflight through actual generation, reward, training and save",
            }
        result.update(status="completed", metrics=outcome.metrics,
                      gpu_compatibility_verified=grpo["device"] == "cuda", pretrained_qwen35_validated=not fixture and config["model"]["id"] == "Qwen/Qwen3.5-2B",
                      validation={"finite_nonzero_gradient_observed": True, "trainable_parameters_finite": True,
                                  "changed_parameter_tensor_count": len(changed), "changed_parameter_names": changed,
                                  "actual_optimizer_state_steps": optimizer_steps, "optimizer_checkpoint_present": True,
                                  "checkpoint_reload_verified": False, "model_quality_evaluated": False},
                      artifacts={"model": str(model_output), "checkpoint": str(checkpoint)},
                      finished_at=datetime.now(timezone.utc).isoformat())
        _atomic_json(output / "grpo_result.json", result)
        return result
    except BaseException as exc:
        if trainer is not None:
            result["global_step"] = int(trainer.state.global_step)
        capture_cost()
        if reward is not None and "reward_verification" not in result:
            try:
                result["reward_verification"] = reward.finish()
            except Exception as reward_error:
                result["reward_finalization_error"] = type(reward_error).__name__
        result.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)},
                      finished_at=datetime.now(timezone.utc).isoformat())
        _atomic_json(output / "grpo_result.json", result)
        raise
