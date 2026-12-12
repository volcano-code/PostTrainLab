"""Collect auditable TRAIN-only DPO pairs from one independently reloaded SFT.

The generation policy never trains. Every task receives the declared number of
stochastic samples; the first passing and first failing sample form one pair.
Equal-reward tasks remain in coverage and an infrastructure failure invalidates
the entire round. The reader is stdlib-only and never opens private verifiers.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .code_eval import _candidate_names_from_prompt, _digest, _integer, _jsonl, _number, _self_hash, _write_jsonl
from .provenance import canonical_sha256, file_sha256
from .training_run import _environment, _input_changes, _read_hashed

_SAMPLING_KEYS = {
    "samples_per_task", "max_prompt_tokens", "max_new_tokens", "seed",
    "temperature", "top_p", "top_k", "enable_thinking",
}
_FILE_ROLES = {
    "source_rl_manifest.json": "source_rl_manifest", "public_tasks.jsonl": "public_tasks",
    "candidates.jsonl": "all_candidates", "pairs.jsonl": "preference_pairs",
    "rewards.jsonl": "reward_ledger",
}
_SELECTION = "first_passed_first_failed_in_sampling_order; at_most_one_pair_per_task"
_MODEL_FAILURES = {"assertion_failed", "runtime_error", "timeout", "output_limit", "memory_limit", "syntax_error"}
_CANDIDATE_KEYS = {
    "schema_version", "task_id", "task_family", "split", "task_sha256", "prompt_input_ids",
    "prompt_sha256", "prompt_token_ids_sha256", "completion", "completion_sha256",
    "completion_input_ids", "completion_token_ids_sha256", "prompt_tokens", "completion_tokens",
    "sample_index", "rollout_index", "policy_sha256", "termination", "eos_emitted",
    "token_budget_reached", "generation_seconds", "reward", "status", "reward_record_sha256",
    "candidate_id",
}


def validate_preference_config(config: Any) -> list[str]:
    """Validate the deliberately narrow, unwarped full-vocabulary sampler."""
    if not isinstance(config, dict):
        return ["config must be a JSON object"]
    errors = []
    required = {"schema_version", "model", "runtime", "sampling", "allowed_data_licenses"}
    if not required.issubset(config) or set(config) - required - {"name"}:
        errors.append("config must contain only schema_version, model, runtime, sampling, allowed_data_licenses and optional name")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        errors.append("schema_version must be 1")
    if "name" in config and (not isinstance(config["name"], str) or not config["name"].strip()):
        errors.append("name must be a nonempty string")
    model = config.get("model")
    if not isinstance(model, dict) or set(model) != {"id", "revision", "trust_remote_code"}:
        errors.append("model must declare exactly id, revision and trust_remote_code")
    else:
        if not isinstance(model["id"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["id"]):
            errors.append("model.id must be an immutable Hub owner/model identity")
        if not isinstance(model["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            errors.append("model.revision must be a lowercase 40-character commit")
        if model["trust_remote_code"] is not False:
            errors.append("model.trust_remote_code must be false")
    runtime = config.get("runtime")
    if not isinstance(runtime, dict) or set(runtime) != {"device", "dtype"}:
        errors.append("runtime must declare exactly device and dtype")
    else:
        if runtime["device"] not in ("cpu", "cuda") or runtime["dtype"] not in ("float32", "bfloat16"):
            errors.append("runtime must use cpu/cuda and float32/bfloat16")
        if runtime["device"] == "cpu" and runtime["dtype"] != "float32":
            errors.append("CPU preferences require float32")
    settings = config.get("sampling")
    if not isinstance(settings, dict) or set(settings) != _SAMPLING_KEYS:
        errors.append("sampling must declare exactly the eight supported settings")
    else:
        for name, lower, upper in (("samples_per_task", 2, 64), ("max_prompt_tokens", 1, 131072),
                                   ("max_new_tokens", 1, 131072), ("seed", 0, 2**32 - 1)):
            if type(settings[name]) is not int or not lower <= settings[name] <= upper:
                errors.append(f"sampling.{name} must be an integer in [{lower}, {upper}]")
        if type(settings["temperature"]) not in (int, float) or settings["temperature"] != 1.0:
            errors.append("sampling.temperature must be 1.0")
        if type(settings["top_p"]) not in (int, float) or settings["top_p"] != 1.0:
            errors.append("sampling.top_p must be 1.0")
        if type(settings["top_k"]) is not int or settings["top_k"] != 0:
            errors.append("sampling.top_k must be 0 (full vocabulary)")
        if settings["enable_thinking"] is not False:
            errors.append("sampling.enable_thinking must be false")
    licenses = config.get("allowed_data_licenses")
    if (not isinstance(licenses, list) or not licenses or any(not isinstance(value, str) or not value.strip() for value in licenses)
            or len(set(licenses)) != len(licenses)):
        errors.append("allowed_data_licenses must be a nonempty unique string list")
    try:
        canonical_sha256(config)
    except (TypeError, ValueError, OverflowError, RecursionError):
        errors.append("config must contain finite JSON values")
    return errors


def checked_sft_source(sft_run: str | Path, sft_reload: str | Path, model_config: dict,
                       runtime: dict, *, fixture_base_path: str | Path | None = None) -> tuple[Path, dict, dict[Path, str]]:
    """Shared exact source identity for sampling, DPO initialization and reference.

    No numerical/model imports occur. Call again after work to detect additional
    files as well as changed or removed files in the full artifact inventories.
    """
    from .generation import _adapter_from_run
    from .reload import validate_fixture_sft_reload_evidence, validate_sft_reload_evidence

    if sft_run is None or sft_reload is None:
        raise ValueError("a saved SFT and its independent reload evidence are both required")
    run, reload_path = Path(sft_run).absolute(), Path(sft_reload).absolute()
    if run.is_symlink() or reload_path.is_symlink():
        raise ValueError("SFT source/reload report symlinks are forbidden")
    if fixture_base_path is None:
        adapter, metadata, tracked = _adapter_from_run(run, model_config)
        reload_identity, reload_tracked = validate_sft_reload_evidence(run, reload_path)
        metadata["source_kind"] = "sft_launch"
    else:
        base = Path(fixture_base_path).absolute()
        reload_identity, tracked = validate_fixture_sft_reload_evidence(
            run, base, reload_path, evidence_level="software_fixture",
        )
        trained, run_hash = _read_hashed(run)
        if trained.get("config", {}).get("model") != model_config:
            raise ValueError("fixture SFT model identity differs from the requested frozen model")
        adapter = run.parent / "model"
        metadata = {
            "sha256": trained["model_artifact_identity"], "files": copy.deepcopy(trained["model_artifact_sha256"]),
            "sft_run_sha256": run_hash, "chat_template_sha256": trained["chat_template_sha256"],
            "training_method": "sft", "source_kind": "sft_fixture_result",
            "fixture_base": copy.deepcopy(trained["fixture_base"]),
        }
        reload_tracked = {}
    if any(reload_identity["runtime"].get(key) != runtime.get(key) for key in ("device", "dtype")):
        raise ValueError("sampling/training runtime must match independently verified SFT reload runtime")
    if not _digest(metadata.get("chat_template_sha256")):
        raise ValueError("SFT source must retain the exact chat template identity")
    metadata["reload_verification"] = reload_identity
    tracked.update(reload_tracked)
    if _input_changes(tracked):
        raise ValueError("SFT source changed during validation")
    return adapter, metadata, tracked


def _token_ids(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(type(item) is int and 0 <= item <= 2**31 - 1 for item in value)


def _text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _prompt_ids(task: dict, tokenizer: Any, maximum: int) -> list[int]:
    # Public tasks were already strictly admitted by load_rl_bundle. Never pass
    # private verifier contents or SFT answers through this interface.
    if task.get("split") != "train":
        raise ValueError("preference sampling accepts frozen TRAIN tasks only")
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, truncation=False, return_dict=False,
    )
    if not _token_ids(result) or len(result) > maximum:
        raise ValueError("frozen train prompt exceeds budget or has invalid token IDs; no truncation")
    return result


def _sampling_config(model: Any, tokenizer: Any, settings: dict) -> tuple:
    from transformers import GenerationConfig
    from .generation import _eos_token_ids

    eos = _eos_token_ids(getattr(model.generation_config, "eos_token_id", None), tokenizer.eos_token_id)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("sampler requires an existing pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    requested = GenerationConfig(
        do_sample=True, temperature=1.0, top_p=1.0, top_k=0, typical_p=1.0,
        min_p=0.0, epsilon_cutoff=0.0, eta_cutoff=0.0,
        num_beams=1, num_return_sequences=1, max_new_tokens=settings["max_new_tokens"],
        min_new_tokens=0, min_length=0, repetition_penalty=1.0,
        encoder_repetition_penalty=1.0, no_repeat_ngram_size=0,
        encoder_no_repeat_ngram_size=0, renormalize_logits=False,
        remove_invalid_values=False, use_cache=True, eos_token_id=sorted(eos),
        pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=False,
        output_scores=False, output_logits=False, output_attentions=False, output_hidden_states=False,
    )
    resolved, _ = model._prepare_generation_config(requested)
    _validate_resolved_sampling(resolved.to_dict(), settings, sorted(eos), tokenizer.pad_token_id)
    return requested, resolved.to_dict(), eos


def _validate_resolved_sampling(value: dict, settings: dict, eos: list[int], pad: int) -> None:
    expected = {
        "do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
        "typical_p": 1.0, "min_p": 0.0, "epsilon_cutoff": 0.0, "eta_cutoff": 0.0,
        "num_beams": 1, "num_return_sequences": 1, "max_new_tokens": settings["max_new_tokens"],
        "min_new_tokens": 0, "min_length": 0, "repetition_penalty": 1.0,
        "encoder_repetition_penalty": 1.0, "no_repeat_ngram_size": 0,
        "encoder_no_repeat_ngram_size": 0, "renormalize_logits": False,
        "remove_invalid_values": False, "use_cache": True, "eos_token_id": eos,
        "pad_token_id": pad, "return_dict_in_generate": False, "output_scores": False,
        "output_logits": False, "output_attentions": False, "output_hidden_states": False,
    }
    if not isinstance(value, dict) or any(value.get(key) != expected_value for key, expected_value in expected.items()):
        raise ValueError("resolved decoding differs from the fixed full-vocabulary sampling profile")
    for key in ("stop_strings", "max_time", "forced_bos_token_id", "forced_eos_token_id", "force_words_ids",
                "constraints", "bad_words_ids", "sequence_bias", "watermarking_config", "suppress_tokens",
                "begin_suppress_tokens", "exponential_decay_length_penalty", "penalty_alpha",
                "guidance_scale", "dola_layers", "custom_generate"):
        if value.get(key) is not None:
            raise ValueError(f"checkpoint generation defaults add unsupported behavior: {key}")
    if value.get("token_healing") not in (None, False):
        raise ValueError("token healing would alter the frozen prompt")


def _policy(config: dict, source: dict, sft: dict, resolved: dict, eos: list[int], pad: int,
            fixture_ids: list[int] | None) -> dict:
    return {
        "kind": "fixed_verified_sft", "model": copy.deepcopy(config["model"]),
        "initial_sft_adapter": copy.deepcopy(sft), "runtime": copy.deepcopy(config["runtime"]),
        "chat_template_sha256": sft["chat_template_sha256"], "sampling": copy.deepcopy(config["sampling"]),
        "eos_token_ids": eos, "pad_token_id": pad, "resolved_generation_config_sha256": canonical_sha256(resolved),
        "source_rl_bundle_id": source["bundle_id"], "seed_search": False,
        "sampling_support": ({"kind": "full_vocabulary"} if fixture_ids is None else
                             {"kind": "fixture_code_tokens", "token_ids": list(fixture_ids)}),
    }


def _select_pairs(tasks: list[dict], candidates: list[dict], count: int) -> tuple[list[dict], list[dict], dict]:
    pairs, coverage, reasons = [], [], Counter()
    for index, task in enumerate(tasks):
        group = candidates[index * count:(index + 1) * count]
        if len(group) != count or any(item["task_id"] != task["task_id"] for item in group):
            raise ValueError("preference selection requires full ordered candidate coverage")
        passed = next((item for item in group if item["reward"] == 1.0), None)
        failed = next((item for item in group if item["reward"] == 0.0), None)
        reason = "paired" if passed is not None and failed is not None else ("all_passed" if passed is not None else "all_failed")
        row = None
        if reason == "paired":
            row = {
                "task_id": task["task_id"], "task_family": task["task_family"], "split": "train",
                "prompt": task["prompt"], "prompt_input_ids": passed["prompt_input_ids"],
                "chosen": passed["completion"], "rejected": failed["completion"],
                "chosen_input_ids": passed["completion_input_ids"], "rejected_input_ids": failed["completion_input_ids"],
                "chosen_candidate_id": passed["candidate_id"], "rejected_candidate_id": failed["candidate_id"],
                "chosen_reward": 1.0, "rejected_reward": 0.0,
            }
            row["pair_id"] = canonical_sha256(row)
            pairs.append(row)
        coverage.append({"task_id": task["task_id"], "candidate_ids": [item["candidate_id"] for item in group],
                         "passed": sum(item["reward"] == 1.0 for item in group),
                         "failed": sum(item["reward"] == 0.0 for item in group),
                         "reason": reason, "pair_id": row["pair_id"] if row is not None else None})
        reasons[reason] += 1
    return pairs, coverage, {key: reasons[key] for key in ("paired", "all_passed", "all_failed")}


def _append_json(handle, value: dict) -> None:
    handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _source_code() -> tuple[dict, dict[Path, str]]:
    from .cli import code_checkout
    revision, dirty = code_checkout()
    tracked = {}
    for filename in ("preferences.py", "generation.py", "reload.py", "rewards.py", "rl_data.py",
                     "code_eval.py", "sandbox.py", "verifier.py", "provenance.py", "training_run.py"):
        path = Path(__file__).with_name(filename).resolve()
        tracked[path] = file_sha256(path)
    worker = Path(__file__).resolve().parents[2] / "sandbox" / "python_worker.py"
    tracked[worker] = file_sha256(worker)
    return {"revision": revision, "dirty": dirty,
            "files": {path.name: digest for path, digest in tracked.items()}}, tracked


def collect_preferences(config_path: str | Path, rl_bundle: str | Path, output_dir: str | Path, *,
                        sft_run: str | Path, sft_reload: str | Path, check_only: bool = False) -> dict:
    """Collect full-vocabulary production samples from the verified fixed SFT."""
    return _collect(config_path, rl_bundle, output_dir, sft_run=sft_run, sft_reload=sft_reload,
                    check_only=check_only)


def collect_fixture_preferences(config_path: str | Path, rl_bundle: str | Path, output_dir: str | Path, *,
                                fixture_base_path: str | Path, sft_result_path: str | Path,
                                sft_reload_path: str | Path, evidence_level: str = "software_fixture",
                                fixture_code_token_ids: list[int] | None = None, fixture_sandbox=None) -> dict:
    """Explicit CPU integration: real saved SFT, optional labelled token restriction.

    The canonical smoke uses Docker. A backend injection is only a contract-test
    diagnostic, recorded in the manifest and every reward ledger event.
    """
    if evidence_level != "software_fixture":
        raise ValueError("fixture collection requires explicit software_fixture evidence")
    return _collect(config_path, rl_bundle, output_dir, sft_run=sft_result_path, sft_reload=sft_reload_path,
                    fixture_base_path=fixture_base_path, fixture_code_token_ids=fixture_code_token_ids,
                    fixture_sandbox=fixture_sandbox)


def _collect(config_path, rl_bundle, output_dir, *, sft_run, sft_reload, check_only=False,
             fixture_base_path=None, fixture_code_token_ids=None, fixture_sandbox=None) -> dict:
    from .generation import _atomic_json, _load_runtime, validate_generated_tokens
    from .rewards import VerifiedCodeReward
    from .rl_data import load_rl_bundle, rl_bundle_files

    config_path, rl_path, output = Path(config_path).absolute(), Path(rl_bundle).absolute(), Path(output_dir).absolute()
    if config_path.is_symlink() or rl_path.is_symlink() or output.is_symlink():
        raise ValueError("preference config/bundle/output symlinks are forbidden")
    if output.exists():
        raise ValueError("preference output already exists; use a new directory even for check-only")
    config, config_hash = _read_hashed(config_path)
    errors = validate_preference_config(config)
    if errors:
        raise ValueError("; ".join(errors))
    fixture = fixture_base_path is not None
    if not fixture and (fixture_code_token_ids is not None or fixture_sandbox is not None):
        raise ValueError("production preferences forbid fixture injection or restricted token support")
    if fixture and config["runtime"] != {"device": "cpu", "dtype": "float32"}:
        raise ValueError("fixture collection requires the explicit CPU float32 runtime")
    if fixture_code_token_ids is not None:
        if not _token_ids(fixture_code_token_ids) or len(set(fixture_code_token_ids)) != len(fixture_code_token_ids):
            raise ValueError("fixture_code_token_ids must be unique nonnegative integers")
        fixture_code_token_ids = sorted(fixture_code_token_ids)
    source, tasks, _ = load_rl_bundle(rl_path, allow_fixture=fixture, include_private=False)
    if source["fixture"] != fixture:
        raise ValueError("source task fixture identity must match the sampling evidence scope")
    if not fixture:
        if source["task_count"] != 119:
            raise ValueError("production preferences require the complete frozen 119-task admitted TRAIN bundle")
        if source["source"]["license"] not in config["allowed_data_licenses"]:
            raise ValueError("train source license is outside allowed_data_licenses")
    adapter, sft, sft_files = checked_sft_source(sft_run, sft_reload, config["model"], config["runtime"],
                                               fixture_base_path=fixture_base_path)
    code, code_files = _source_code()
    if not fixture and code["dirty"]:
        raise ValueError("production preferences require a clean committed source checkout")
    tracked = {config_path: config_hash, **rl_bundle_files(rl_path, source), **sft_files, **code_files}
    if _input_changes(tracked):
        raise ValueError("preference inputs changed during preflight")
    if type(check_only) is not bool:
        raise ValueError("check_only must be boolean")
    if check_only:
        return {"schema_version": 1, "kind": "preference_collection_check", "ok": True,
                "check_only": True, "collection_executed": False, "training_executed": False,
                "fixture": False, "model_quality_evaluated": False, "task_count": len(tasks),
                "candidate_count": len(tasks) * config["sampling"]["samples_per_task"],
                "initial_sft_adapter": sft, "source_rl_bundle_id": source["bundle_id"], "errors": []}
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    report = {
        "schema_version": 1, "kind": "frozen_dpo_preference_bundle", "ok": False, "status": "running",
        "fixture": fixture, "evidence_level": "software_fixture" if fixture else "model_preferences",
        "created_at": datetime.now(UTC).isoformat(), "check_only": False,
        "collection_executed": False, "training_executed": False, "model_quality_evaluated": False,
        "train_only": True, "split": "train", "dev_content_consumed": False, "test_content_consumed": False,
        "fixed_sft_policy": True, "seed_search": False, "selection_rule": _SELECTION,
        "config": config, "config_sha256": config_hash, "model": config["model"], "runtime": config["runtime"],
        "initial_sft_adapter": sft, "source_rl_bundle_id": source["bundle_id"],
        "source_rl_manifest_sha256": file_sha256(rl_path), "source_code": code,
        "task_count": len(tasks), "task_ids": [task["task_id"] for task in tasks],
        "candidate_count": 0, "pair_count": 0, "artifact_inputs_unchanged": False,
        "backend_injected": fixture_sandbox is not None,
        "environment": _environment(), "errors": [],
    }
    _atomic_json(output / "preference_manifest.json", report)
    reward, candidates, pending = None, [], []
    started = time.perf_counter()
    try:
        # Copy exact source bytes; the downstream reader only needs public tasks
        # and verifier hashes. Private verifier bodies remain in the RL bundle.
        shutil.copyfile(rl_path, output / "source_rl_manifest.json")
        shutil.copyfile(rl_path.parent / "public_tasks.jsonl", output / "public_tasks.jsonl")
        model_config = {**config, "generation": {"seed": config["sampling"]["seed"]}}
        model, tokenizer, loading_seconds = _load_runtime(
            model_config, adapter, None, None,
            fixture_base=Path(fixture_base_path).absolute() if fixture else None,
        )
        if not isinstance(tokenizer.chat_template, str) or _text_hash(tokenizer.chat_template) != sft["chat_template_sha256"]:
            raise ValueError("loaded sampling tokenizer differs from the saved SFT chat template")
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("the sampling SFT policy must have no trainable parameters")
        decode, resolved, eos = _sampling_config(model, tokenizer, config["sampling"])
        prompts = [_prompt_ids(task, tokenizer, config["sampling"]["max_prompt_tokens"]) for task in tasks]
        context = getattr(model.config, "max_position_embeddings", None)
        if type(context) is int and any(len(prompt) + config["sampling"]["max_new_tokens"] > context for prompt in prompts):
            raise ValueError("train prompt plus frozen completion budget exceeds model context capacity")
        import torch
        from transformers import LogitsProcessorList

        processors = None
        if fixture_code_token_ids is not None:
            vocabulary = model.get_output_embeddings().weight.shape[0]
            if max(fixture_code_token_ids) >= vocabulary:
                raise ValueError("fixture token restriction exceeds the loaded vocabulary")

            class FixtureProgramSupport:
                def __call__(self, input_ids, scores):
                    retained = scores[:, fixture_code_token_ids].clone()
                    scores.fill_(-float("inf"))
                    scores[:, fixture_code_token_ids] = retained
                    return scores

            processors = LogitsProcessorList([FixtureProgramSupport()])
        policy = _policy(config, source, sft, resolved, sorted(eos), tokenizer.pad_token_id, fixture_code_token_ids)
        report.update(policy=policy, policy_sha256=canonical_sha256(policy), resolved_generation_config=resolved,
                      collection_executed=True)
        _atomic_json(output / "preference_manifest.json", report)
        reward = VerifiedCodeReward(rl_path, output / "rewards.jsonl", policy_identity=policy,
                                    sandbox=fixture_sandbox, allow_fixture=fixture,
                                    evidence_level="software_fixture" if fixture else "model_training")
        tracked.update(reward.tracked_files)
        reward.preflight()
        with (output / "candidates.jsonl").open("x", encoding="utf-8") as candidate_file:
            for task_index, (task, prompt) in enumerate(zip(tasks, prompts, strict=True)):
                pending = []
                for sample_index in range(config["sampling"]["samples_per_task"]):
                    if _input_changes(tracked):
                        raise ValueError("frozen input changed during sampling")
                    if config["runtime"]["device"] == "cuda":
                        torch.cuda.synchronize()
                    sample_started = time.perf_counter()
                    inputs = torch.tensor([prompt], dtype=torch.long, device=config["runtime"]["device"])
                    extra = {"logits_processor": processors} if processors is not None else {}
                    with torch.inference_mode(), torch.autocast(
                        device_type=config["runtime"]["device"], dtype=torch.bfloat16,
                        enabled=config["runtime"] == {"device": "cuda", "dtype": "bfloat16"},
                    ):
                        emitted = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                                 generation_config=decode, **extra)
                    if config["runtime"]["device"] == "cuda":
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - sample_started
                    if emitted.ndim != 2 or emitted.shape[0] != 1:
                        raise ValueError("each frozen sampling attempt must emit exactly one candidate")
                    ids, termination = validate_generated_tokens(emitted[0].detach().cpu().tolist(), prompt,
                                                                 config["sampling"]["max_new_tokens"], eos)
                    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    if not isinstance(text, str):
                        raise ValueError("tokenizer.decode must produce UTF-8 text")
                    pending.append({
                        "schema_version": 1, "task_id": task["task_id"], "task_family": task["task_family"],
                        "split": "train", "task_sha256": task["task_sha256"], "prompt_input_ids": prompt,
                        "prompt_sha256": _text_hash(task["prompt"]), "prompt_token_ids_sha256": canonical_sha256(prompt),
                        "completion": text, "completion_sha256": _text_hash(text), "completion_input_ids": ids,
                        "completion_token_ids_sha256": canonical_sha256(ids), "prompt_tokens": len(prompt),
                        "completion_tokens": len(ids), "sample_index": sample_index,
                        "rollout_index": task_index * config["sampling"]["samples_per_task"] + sample_index,
                        "policy_sha256": report["policy_sha256"], "termination": termination,
                        "eos_emitted": ids[-1] in eos, "token_budget_reached": len(ids) == config["sampling"]["max_new_tokens"],
                        "generation_seconds": elapsed,
                    })
                values = reward(prompts=[task["prompt"]] * len(pending), completions=[row["completion"] for row in pending],
                                task_id=[task["task_id"]] * len(pending),
                                completion_ids=[row["completion_input_ids"] for row in pending])
                for row, value, event in zip(pending, values, reward.last_batch_records, strict=True):
                    candidate = {**row, "reward": value, "status": event["status"], "reward_record_sha256": event["record_sha256"]}
                    candidate["candidate_id"] = canonical_sha256(candidate)
                    _append_json(candidate_file, candidate)
                    candidates.append(candidate)
                pending = []
        summary = reward.finish()
        if summary["ok"] is not True:
            raise ValueError("reward session failed; preference collection is invalid")
        current_adapter, current_sft, current_files = checked_sft_source(
            sft_run, sft_reload, config["model"], config["runtime"], fixture_base_path=fixture_base_path,
        )
        current_code, _ = _source_code()
        if (current_adapter != adapter or current_sft != sft or current_files != sft_files
                or current_code != code or _input_changes(tracked)):
            raise ValueError("source, complete SFT inventory or frozen data changed during collection")
        pairs, coverage, counts = _select_pairs(tasks, candidates, config["sampling"]["samples_per_task"])
        _write_jsonl(output / "pairs.jsonl", pairs)
        report.update(
            ok=bool(pairs), status="completed" if pairs else "no_preference_pairs", artifact_inputs_unchanged=True,
            candidate_count=len(candidates), pair_count=len(pairs), coverage=coverage, coverage_counts=counts,
            reward_summary=summary, costs={
                "sampled_candidates": len(candidates), "model_loading_seconds": loading_seconds,
                "generation_seconds": sum(row["generation_seconds"] for row in candidates),
                "reward_execution_seconds": summary["execution_wall_seconds"],
                "collection_wall_seconds": time.perf_counter() - started,
                "prompt_tokens_processed": sum(row["prompt_tokens"] for row in candidates),
                "generated_tokens_including_eos": sum(row["completion_tokens"] for row in candidates),
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if config["runtime"]["device"] == "cuda" else None,
                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved() if config["runtime"]["device"] == "cuda" else None,
                "timing_scope": "sequential prefill/decode including tensor creation and synchronization; separate loading and sandbox timings",
                "seed_search": False, "generation_attempts_per_task": config["sampling"]["samples_per_task"],
            }, errors=[] if pairs else [_NO_SIGNAL],
        )
        records = {"source_rl_manifest.json": 1, "public_tasks.jsonl": len(tasks), "candidates.jsonl": len(candidates),
                   "pairs.jsonl": len(pairs), "rewards.jsonl": summary["ledger"]["records"]}
        report["files"] = {name: {"sha256": file_sha256(output / name), "records": records[name], "role": role}
                           for name, role in _FILE_ROLES.items()}
        report["bundle_id"] = canonical_sha256(report)
        _atomic_json(output / "preference_manifest.json", report)
        if pairs:
            load_preference_bundle(output / "preference_manifest.json", allow_fixture=fixture)
        return report
    except BaseException as exc:
        report.pop("bundle_id", None)
        report.update(ok=False, status="invalid", errors=[f"{type(exc).__name__}: {exc}"],
                      candidate_count=len(candidates), pending_candidates=pending,
                      collection_wall_seconds=time.perf_counter() - started)
        if reward is not None:
            try:
                report["reward_summary"] = reward.finish()
            except BaseException as finish_error:
                report["reward_finalization_error"] = type(finish_error).__name__
        report["bundle_id"] = canonical_sha256(report)
        _atomic_json(output / "preference_manifest.json", report)
        raise


def _validate_sft_identity(identity: Any, runtime: dict, fixture: bool) -> None:
    if not isinstance(identity, dict) or identity.get("training_method") != "sft":
        raise ValueError("preference policy must originate from a verified fixed SFT")
    expected_kind = "sft_fixture_result" if fixture else "sft_launch"
    if identity.get("source_kind") != expected_kind or not _digest(identity.get("sft_run_sha256")) or not _digest(identity.get("chat_template_sha256")):
        raise ValueError("SFT artifact evidence scope/template identity is inconsistent")
    files = identity.get("files")
    if (not isinstance(files, dict) or not {"adapter_config.json", "adapter_model.safetensors"}.issubset(files)
            or any(not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts
                   or not _digest(digest) for name, digest in files.items())
            or identity.get("sha256") != canonical_sha256(files)):
        raise ValueError("SFT complete artifact inventory identity is invalid")
    reload = identity.get("reload_verification")
    if not isinstance(reload, dict) or any(not _digest(reload.get(key)) for key in (
        "reload_report_sha256", "training_report_sha256", "model_artifact_identity", "probe_binding_sha256", "trainable_parameter_identity",
    )):
        raise ValueError("SFT independent numerical reload identity is incomplete")
    if (reload["training_report_sha256"] != identity["sft_run_sha256"] or reload["model_artifact_identity"] != identity["sha256"]
            or not isinstance(reload.get("runtime"), dict)
            or any(reload["runtime"].get(key) != runtime[key] for key in ("device", "dtype"))):
        raise ValueError("SFT reload differs from sampling model/runtime")
    if not fixture and (not isinstance(reload.get("verification_code_revision"), str)
                        or not re.fullmatch(r"[0-9a-f]{40}", reload["verification_code_revision"])):
        raise ValueError("production SFT reload must retain the verification source revision")
    if fixture:
        base = identity.get("fixture_base")
        if (not isinstance(base, dict) or not isinstance(base.get("path"), str) or not isinstance(base.get("files"), dict)
                or not base["files"] or any(not _digest(value) for value in base["files"].values())
                or base.get("sha256") != canonical_sha256(base["files"])):
            raise ValueError("fixture preferences require the complete saved base identity")
    elif "fixture_base" in identity:
        raise ValueError("production preferences cannot contain a fixture base")


def _reward_events(manifest: dict, source: dict, ledger: list[dict]) -> list[dict]:
    policy = manifest["policy"]
    common = {
        "bundle_id": source["bundle_id"], "policy_sha256": manifest["policy_sha256"],
        "protocol_sha256": source["protocol_sha256"], "public_tasks_sha256": source["files"]["public_tasks.jsonl"]["sha256"],
        "train_verifiers_sha256": source["files"]["verifiers.jsonl"]["sha256"], "source_split_sha256": source["source_split_sha256"],
        "split": "train", "train_only": True, "dev_content_consumed": False, "test_content_consumed": False,
        "fixture": manifest["fixture"], "evidence_level": "software_fixture" if manifest["fixture"] else "model_training",
        "model_quality_evaluated": False,
    }
    previous = None
    for index, record in enumerate(ledger):
        if (record.get("schema_version") != 1 or type(record.get("sequence")) is not int or record["sequence"] != index
                or record.get("previous_record_sha256") != previous
                or any(record.get(key) != value for key, value in common.items())
                or record.get("backend_injected") is not manifest["backend_injected"]):
            raise ValueError("reward ledger chain/scope/policy identity differs")
        _self_hash(record, "record_sha256")
        previous = record["record_sha256"]
    if len(ledger) < 3 or ledger[0].get("event") != "reward_session" or ledger[0].get("policy") != policy:
        raise ValueError("reward ledger lacks its frozen policy session")
    preflight = ledger[1]
    if (preflight.get("event") != "sandbox_preflight" or not isinstance(preflight.get("image_id"), str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", preflight["image_id"])
            or not _digest(preflight.get("implementation_sha256"))):
        raise ValueError("reward ledger lacks a verified isolated backend preflight")
    outcomes = ledger[2:]
    for event in outcomes:
        if (event.get("event") != "rollout_reward" or event.get("trainer_global_step") is not None
                or event.get("sandbox_image_id") != preflight["image_id"]
                or event.get("sandbox_implementation_sha256") != preflight["implementation_sha256"]
                or event.get("optimization_must_abort") is True or type(event.get("reward")) not in (int, float)
                or event["reward"] not in (0.0, 1.0) or not _digest(event.get("candidate_names_sha256"))
                or not _integer(event.get("verified_tests_total"), 1) or not _integer(event.get("verified_tests_passed"))
                or event["verified_tests_passed"] > event["verified_tests_total"] or not _number(event.get("execution_wall_seconds"))):
            raise ValueError("reward ledger contains invalid or infrastructure-failed outcomes")
        success = event["reward"] == 1.0
        if (event.get("success") is not success or (success and (event.get("status") != "passed"
                or event["verified_tests_passed"] != event["verified_tests_total"]))
                or (not success and event.get("status") not in _MODEL_FAILURES)
                or event.get("cleanup_confirmed") is not True):
            raise ValueError("reward success/status/tests/cleanup evidence is inconsistent")
        syntax = event["status"] == "syntax_error"
        if event.get("candidate_executed") is not (not syntax) or event.get("worker_ready") is not (not syntax):
            raise ValueError("reward candidate execution evidence is inconsistent")
    summary = manifest.get("reward_summary")
    if not isinstance(summary, dict) or summary.get("kind") != "rl_reward_ledger" or summary.get("ok") is not True or summary.get("errors") != []:
        raise ValueError("preference bundle lacks a successful complete reward session")
    _self_hash(summary, "manifest_id")
    counts = dict(sorted(Counter(row["status"] for row in outcomes).items()))
    expected = {
        **common, "rollouts": len(outcomes), "rewarded_rollouts": len(outcomes), "batches": manifest["task_count"],
        "status_counts": counts, "verified_tests_passed": sum(row["verified_tests_passed"] for row in outcomes),
        "verified_tests_total": sum(row["verified_tests_total"] for row in outcomes),
        "execution_wall_seconds": sum(row["execution_wall_seconds"] for row in outcomes),
        "backend_injected": manifest["backend_injected"],
    }
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError("reward summary differs from all candidate outcomes")
    summary_ledger = summary.get("ledger", {})
    if (summary_ledger.get("sha256") != manifest["files"]["rewards.jsonl"]["sha256"]
            or summary_ledger.get("records") != len(ledger) or summary_ledger.get("chain_head") != previous):
        raise ValueError("reward summary chain head/count/hash differs")
    observed = summary.get("sandbox_preflight", {})
    if observed.get("ok") is not True or any(observed.get(key) != preflight[key] for key in ("image_id", "implementation_sha256")):
        raise ValueError("reward summary backend identity differs")
    return outcomes


def load_preference_bundle(manifest_path: str | Path, allow_fixture: bool = False) -> tuple[dict, list[dict], dict[Path, str]]:
    """Strict stdlib-only consumer; reads no original train/dev/test verifiers.

    Hashes provide reproducibility and tamper evidence, not external signatures.
    The DPO launcher additionally revalidates actual SFT/reload artifacts against
    ``initial_sft_adapter`` and checks tokenizer decoding before optimization.
    """
    manifest, pairs, tracked, _ = _validated_collection(manifest_path, allow_fixture, audit_empty=False)
    return manifest, pairs, tracked


_NO_SIGNAL = "all tasks have equal-reward candidates; no DPO pairs were manufactured"


def preference_signal(manifest_path: str | Path, *, allow_fixture: bool = False) -> dict:
    """Audit fixed-policy binary rewards without permitting empty input to DPO.

    Variance describes the sampled SFT groups. It is not an on-policy estimate
    after any GRPO update. Histogram position i counts groups with i passes.
    """
    m, pairs, _, candidates = _validated_collection(manifest_path, allow_fixture, audit_empty=True)
    k = m["config"]["sampling"]["samples_per_task"]
    histogram = [0] * (k + 1)
    repeated = conflicts = same_text = 0
    for index, group in enumerate(m["coverage"]):
        histogram[group["passed"]] += 1
        seen = {}
        for c in candidates[index*k:(index+1)*k]:
            seen.setdefault(c["completion_sha256"], set()).add(c["reward"])
        repeated += k - len(seen)
        conflicts += int(any(len(values) > 1 for values in seen.values()))
    for pair in pairs:
        same_text += int(pair["chosen"] == pair["rejected"] or
                         pair["chosen_input_ids"] == pair["rejected_input_ids"])
    n = len(m["coverage"])
    return {
        "kind": "fixed_sft_reward_diagnostic", "bundle_id": m["bundle_id"],
        "fixture": m["fixture"], "evidence_level": m["evidence_level"],
        "task_count": n, "samples_per_task": k, "candidate_count": len(candidates),
        "passed_histogram": histogram, "mixed_groups": sum(histogram[1:-1]),
        "constant_groups": histogram[0] + histogram[-1], "pair_count": len(pairs),
        "mean_population_variance": sum(i*(k-i)*v for i, v in enumerate(histogram)) / (n*k*k),
        "within_task_duplicate_completions": repeated, "conflicting_text_groups": conflicts,
        "identical_text_or_token_pairs": same_text, "on_policy_grpo_evaluated": False,
        "model_quality_evaluated": False, "training_executed_by_audit": False,
    }


def _validated_collection(manifest_path, allow_fixture, *, audit_empty):
    from .rl_data import load_rl_bundle

    path = Path(manifest_path).absolute()
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("preference bundle symlinks are forbidden")
    manifest, manifest_hash = _read_hashed(path)
    empty = audit_empty and manifest.get("status") == "no_preference_pairs"
    expected_status = "no_preference_pairs" if empty else "completed"
    expected_ok = not empty
    pair_count = manifest.get("pair_count")
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("kind") != "frozen_dpo_preference_bundle" or manifest.get("ok") is not expected_ok
            or manifest.get("status") != expected_status or type(manifest.get("fixture")) is not bool
            or manifest.get("collection_executed") is not True or manifest.get("training_executed") is not False
            or manifest.get("model_quality_evaluated") is not False or manifest.get("check_only") is not False
            or manifest.get("artifact_inputs_unchanged") is not True or manifest.get("train_only") is not True
            or manifest.get("split") != "train" or manifest.get("dev_content_consumed") is not False
            or manifest.get("test_content_consumed") is not False or manifest.get("fixed_sft_policy") is not True
            or manifest.get("seed_search") is not False or manifest.get("selection_rule") != _SELECTION
            or manifest.get("errors") != ([_NO_SIGNAL] if empty else [])
            or not _integer(pair_count, 0 if empty else 1) or (empty and pair_count != 0)):
        raise ValueError("a successful complete TRAIN-only fixed-SFT preference collection is required")
    _self_hash(manifest, "bundle_id")
    fixture = manifest["fixture"]
    if fixture and not allow_fixture:
        raise ValueError("software fixture preferences require explicit allow_fixture")
    if manifest.get("evidence_level") != ("software_fixture" if fixture else "model_preferences"):
        raise ValueError("preference evidence scope differs from fixture identity")
    if type(manifest.get("backend_injected")) is not bool or (not fixture and manifest["backend_injected"]):
        raise ValueError("production preferences require real isolated backend evidence")
    config = manifest.get("config")
    errors = validate_preference_config(config)
    if errors:
        raise ValueError("; ".join(errors))
    if manifest.get("model") != config["model"] or manifest.get("runtime") != config["runtime"] or not _digest(manifest.get("config_sha256")):
        raise ValueError("preference model/runtime/config identity is inconsistent")
    if fixture and config["runtime"] != {"device": "cpu", "dtype": "float32"}:
        raise ValueError("fixture preferences must retain CPU float32 identity")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(_FILE_ROLES):
        raise ValueError("preference bundle requires exact public/source/candidates/pairs/ledger files")
    tracked = {path: manifest_hash}
    rows = {}
    for name, role in _FILE_ROLES.items():
        info, artifact = files[name], path.parent / name
        empty_file = empty and name == "pairs.jsonl"
        if (not isinstance(info, dict) or set(info) != {"sha256", "records", "role"} or info.get("role") != role
                or not _digest(info.get("sha256")) or not _integer(info.get("records"), 0 if empty_file else 1)
                or artifact.is_symlink() or not artifact.is_file()):
            raise ValueError("invalid preference bundle file inventory")
        tracked[artifact] = info["sha256"]
        if empty_file:
            if info["records"] or artifact.stat().st_size or file_sha256(artifact) != info["sha256"]:
                raise ValueError("zero-signal collection requires an empty pairs file")
            rows[name] = []
        elif name != "source_rl_manifest.json":
            rows[name], _ = _jsonl(artifact, info["sha256"])
            if len(rows[name]) != info["records"]:
                raise ValueError("preference file record count differs")
        elif file_sha256(artifact) != info["sha256"] or info["records"] != 1:
            raise ValueError("source RL manifest bytes/count differ")
    if set(entry.name for entry in path.parent.iterdir()) != set(_FILE_ROLES) | {path.name}:
        raise ValueError("preference directory differs from the complete artifact inventory")
    source, tasks, _ = load_rl_bundle(path.parent / "source_rl_manifest.json", allow_fixture=allow_fixture, include_private=False)
    if (source["fixture"] != fixture or source["bundle_id"] != manifest.get("source_rl_bundle_id")
            or manifest.get("source_rl_manifest_sha256") != files["source_rl_manifest.json"]["sha256"]
            or source["files"]["public_tasks.jsonl"]["sha256"] != files["public_tasks.jsonl"]["sha256"]
            or tasks != rows["public_tasks.jsonl"] or source["task_ids"] != manifest.get("task_ids")
            or source["task_count"] != manifest.get("task_count")
            or (not fixture and (len(tasks) != 119 or source["source"]["license"] not in config["allowed_data_licenses"]))):
        raise ValueError("preference source requires the full frozen admitted TRAIN task set")
    code = manifest.get("source_code")
    if (not isinstance(code, dict) or not isinstance(code.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", code["revision"])
            or type(code.get("dirty")) is not bool or (not fixture and code["dirty"])
            or not isinstance(code.get("files"), dict) or "preferences.py" not in code["files"]
            or any(not _digest(value) for value in code["files"].values())):
        raise ValueError("preference collector source identity is missing or dirty production source")
    sft = manifest.get("initial_sft_adapter")
    _validate_sft_identity(sft, config["runtime"], fixture)
    policy = manifest.get("policy")
    if not isinstance(policy, dict) or manifest.get("policy_sha256") != canonical_sha256(policy):
        raise ValueError("sampling policy identity is invalid")
    eos, pad, resolved = policy.get("eos_token_ids"), policy.get("pad_token_id"), manifest.get("resolved_generation_config")
    if not _token_ids(eos) or eos != sorted(set(eos)) or not _integer(pad):
        raise ValueError("sampling EOS/pad policy is not frozen")
    _validate_resolved_sampling(resolved, config["sampling"], eos, pad)
    support = policy.get("sampling_support")
    fixture_ids = None
    if support != {"kind": "full_vocabulary"}:
        if (not fixture or not isinstance(support, dict) or set(support) != {"kind", "token_ids"}
                or support.get("kind") != "fixture_code_tokens" or not _token_ids(support.get("token_ids"))
                or support["token_ids"] != sorted(set(support["token_ids"]))):
            raise ValueError("restricted token support is only allowed in explicit software fixtures")
        fixture_ids = support["token_ids"]
    if policy != _policy(config, source, sft, resolved, eos, pad, fixture_ids):
        raise ValueError("policy differs from fixed verified SFT/data/sampling identities")
    candidates = rows["candidates.jsonl"]
    samples = config["sampling"]["samples_per_task"]
    if len(candidates) != len(tasks) * samples or manifest.get("candidate_count") != len(candidates):
        raise ValueError("every frozen train task requires exactly K candidates")
    events = _reward_events(manifest, source, rows["rewards.jsonl"])
    if len(events) != len(candidates):
        raise ValueError("every sampled candidate requires exactly one reward event")
    for index, (candidate, event) in enumerate(zip(candidates, events, strict=True)):
        task = tasks[index // samples]
        if set(candidate) != _CANDIDATE_KEYS:
            raise ValueError("candidate schema has unexpected/missing fields")
        _self_hash(candidate, "candidate_id")
        prompt, ids, text = candidate["prompt_input_ids"], candidate["completion_input_ids"], candidate["completion"]
        if (candidate["schema_version"] != 1 or any(candidate[key] != task[key] for key in ("task_id", "task_family", "split", "task_sha256"))
                or type(candidate["sample_index"]) is not int or candidate["sample_index"] != index % samples
                or type(candidate["rollout_index"]) is not int or candidate["rollout_index"] != index
                or candidate["policy_sha256"] != manifest["policy_sha256"]
                or not _token_ids(prompt) or len(prompt) > config["sampling"]["max_prompt_tokens"]
                or not _token_ids(ids) or len(ids) > config["sampling"]["max_new_tokens"] or not isinstance(text, str)
                or type(candidate["prompt_tokens"]) is not int or type(candidate["completion_tokens"]) is not int
                or candidate["prompt_tokens"] != len(prompt) or candidate["completion_tokens"] != len(ids)
                or candidate["prompt_sha256"] != _text_hash(task["prompt"])
                or candidate["prompt_token_ids_sha256"] != canonical_sha256(prompt)
                or candidate["completion_sha256"] != _text_hash(text) or candidate["completion_token_ids_sha256"] != canonical_sha256(ids)
                or not _number(candidate["generation_seconds"])):
            raise ValueError("candidate task/token/text/budget identity is invalid")
        if prompt != candidates[(index // samples) * samples]["prompt_input_ids"]:
            raise ValueError("candidate prompts changed within a fixed task")
        eos_emitted, budget = ids[-1] in eos, len(ids) == config["sampling"]["max_new_tokens"]
        if (any(token in eos for token in ids[:-1]) or candidate["eos_emitted"] is not eos_emitted
                or candidate["token_budget_reached"] is not budget or candidate["termination"] != ("eos" if eos_emitted else "length")
                or (not eos_emitted and not budget) or (fixture_ids is not None and any(token not in fixture_ids for token in ids))):
            raise ValueError("candidate completion stopped outside the frozen EOS/token budget")
        expected = {
            "batch_id": index // samples, "batch_index": index % samples, "rollout_index": index,
            "task_id": task["task_id"], "task_sha256": task["task_sha256"], "prompt_sha256": candidate["prompt_sha256"],
            "completion_sha256": candidate["completion_sha256"], "completion_tokens": len(ids),
            "completion_token_ids_sha256": canonical_sha256(ids), "reward": candidate["reward"],
            "status": candidate["status"], "record_sha256": candidate["reward_record_sha256"],
            "candidate_names_sha256": canonical_sha256(_candidate_names_from_prompt(task["prompt"])),
        }
        if any(event.get(key) != value for key, value in expected.items()):
            raise ValueError("candidate differs from its actual reward ledger event")
    pairs, coverage, counts = _select_pairs(tasks, candidates, samples)
    if (rows["pairs.jsonl"] != pairs or manifest.get("coverage") != coverage or manifest.get("coverage_counts") != counts
            or manifest["pair_count"] != len(pairs)):
        raise ValueError("pairs/coverage differ from deterministic first-pass/first-fail selection")
    costs = manifest.get("costs")
    expected_cost = {
        "sampled_candidates": len(candidates), "generation_seconds": sum(row["generation_seconds"] for row in candidates),
        "reward_execution_seconds": sum(row["execution_wall_seconds"] for row in events),
        "prompt_tokens_processed": sum(row["prompt_tokens"] for row in candidates),
        "generated_tokens_including_eos": sum(row["completion_tokens"] for row in candidates),
        "seed_search": False, "generation_attempts_per_task": samples,
    }
    if (not isinstance(costs, dict) or any(costs.get(key) != value for key, value in expected_cost.items())
            or not _number(costs.get("model_loading_seconds")) or not _number(costs.get("collection_wall_seconds"))):
        raise ValueError("sampling costs differ from complete candidate coverage")
    if _input_changes(tracked):
        raise ValueError("preference bundle changed during validation")
    return manifest, pairs, tracked, candidates
