"""Generate one frozen, greedy candidate per public task with immutable provenance.

This module never opens verifier contents.  Model inference does not establish
correctness: only a subsequent independent code evaluation may do that. Optional
torch/Transformers/PEFT imports stay behind the actual inference entry point.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .provenance import canonical_sha256, file_sha256
from .training_run import _contained, _environment, _input_changes, _read_hashed


_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_GENERATION_KEYS = {
    "do_sample", "max_new_tokens", "max_prompt_tokens", "enable_thinking", "seed",
}
_TASK_KEYS = {"task_id", "task_family", "split", "prompt", "task_sha256"}
_EVIDENCE = {"model_generation", "software_fixture"}


def validate_generation_config(config: Any) -> list[str]:
    """Validate supported greedy settings without importing the model stack."""
    if not isinstance(config, dict):
        return ["config must be a JSON object"]
    errors = []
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
        if not isinstance(model.get("revision"), str) or not _REVISION.fullmatch(model["revision"]):
            errors.append("model.revision must be an immutable lowercase 40-character commit")
        if model.get("trust_remote_code") is not False:
            errors.append("model.trust_remote_code must be false")
    generation = config.get("generation")
    if not isinstance(generation, dict):
        errors.append("generation must be an object")
    else:
        if set(generation) != _GENERATION_KEYS:
            errors.append("generation must declare exactly the five supported greedy settings")
        if generation.get("do_sample") is not False:
            errors.append("generation.do_sample must be false")
        if generation.get("enable_thinking") is not False:
            errors.append("generation.enable_thinking must be false")
        for name in ("max_new_tokens", "max_prompt_tokens"):
            if type(generation.get(name)) is not int or not 1 <= generation[name] <= 131072:
                errors.append(f"generation.{name} must be an integer in [1, 131072]")
        if type(generation.get("seed")) is not int or not 0 <= generation["seed"] <= 2**32 - 1:
            errors.append("generation.seed must be an integer in [0, 2**32-1]")
    runtime = config.get("runtime")
    if not isinstance(runtime, dict):
        errors.append("runtime must be an object")
    else:
        if runtime.get("device") not in ("cpu", "cuda"):
            errors.append("runtime.device must be cpu or cuda")
        if runtime.get("dtype") not in ("float32", "bfloat16"):
            errors.append("runtime.dtype must be float32 or bfloat16")
        if runtime.get("device") == "cpu" and runtime.get("dtype") != "float32":
            errors.append("the CPU integration profile requires float32")
    for name in ("sft_run", "sft_reload", "grpo_run", "grpo_reload", "dpo_run", "dpo_reload"):
        if config.get(name) is not None and (
            not isinstance(config[name], str) or not config[name].strip()
        ):
            errors.append(f"{name} must be a nonempty path string when provided")
    if (config.get("grpo_run") is None) != (config.get("grpo_reload") is None):
        errors.append("grpo_run and grpo_reload must be provided together")
    if (config.get("dpo_run") is None) != (config.get("dpo_reload") is None):
        errors.append("dpo_run and dpo_reload must be provided together")
    if config.get("sft_reload") is not None and config.get("sft_run") is None:
        errors.append("sft_reload requires sft_run")
    if sum(any(config.get(f"{method}_{suffix}") is not None for suffix in ("run", "reload"))
           for method in ("sft", "grpo", "dpo")) > 1:
        errors.append("SFT, GRPO and DPO artifact selectors are mutually exclusive")
    try:
        canonical_sha256(config)
    except (TypeError, ValueError, OverflowError, RecursionError):
        errors.append("config must contain finite JSON values")
    return errors


def prepare_prompt_ids(task: dict, tokenizer: Any, max_prompt_tokens: int) -> list[int]:
    """Apply the pinned chat template, never truncate the frozen public prompt."""
    if not isinstance(task, dict) or set(task) != _TASK_KEYS:
        raise ValueError("public task has unexpected or missing fields")
    for name in ("task_id", "task_family", "prompt"):
        if not isinstance(task.get(name), str) or not task[name].strip():
            raise ValueError(f"public task.{name} must be a nonempty string")
    if task.get("split") not in ("dev", "test"):
        raise ValueError("generation only accepts an explicitly frozen dev or test split")
    identity = {key: value for key, value in task.items() if key != "task_sha256"}
    if task.get("task_sha256") != canonical_sha256(identity):
        raise ValueError("public task identity differs from its frozen content")
    try:
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            truncation=False, return_dict=False,
        )
    except Exception as exc:
        raise ValueError(f"chat template failed ({type(exc).__name__}); prompt text withheld") from exc
    if not isinstance(token_ids, list) or not token_ids or any(
        type(value) is not int or value < 0 for value in token_ids
    ):
        raise ValueError("chat template must return a nonempty integer token list")
    if len(token_ids) > max_prompt_tokens:
        raise ValueError("frozen public prompt exceeds max_prompt_tokens; no truncation is permitted")
    return token_ids


def validate_generated_tokens(
    full_ids: list[int], prompt_ids: list[int], maximum: int, eos_ids: set[int],
) -> tuple[list[int], str]:
    """Keep emitted EOS in cost accounting; reject hidden prefix/budget changes."""
    if not isinstance(full_ids, list) or any(type(value) is not int or value < 0 for value in full_ids):
        raise ValueError("model generation must return an integer token sequence")
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("model generation changed the frozen prompt token prefix")
    new_ids = full_ids[len(prompt_ids):]
    if not new_ids or len(new_ids) > maximum:
        raise ValueError("model generation returned zero tokens or exceeded the frozen token budget")
    if any(value in eos_ids for value in new_ids[:-1]):
        raise ValueError("model generation continued after an EOS token")
    if new_ids[-1] in eos_ids:
        return new_ids, "eos"
    if len(new_ids) == maximum:
        return new_ids, "length"
    raise ValueError("model stopped without EOS before the frozen token budget")


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _adapter_from_run(path: Path, model_config: dict) -> tuple[Path, dict, dict[Path, str]]:
    """Validate the original SFT artifact contract without requiring reload evidence."""
    return _trained_adapter_from_run(path, model_config, "sft")


def _grpo_adapter_from_run(path: Path, model_config: dict) -> tuple[Path, dict, dict[Path, str]]:
    """Validate GRPO artifacts; the caller must separately require reload evidence.

    Keeping this helper independent of reload.py lets that module use the same
    complete artifact inventory while it validates the original numerical probe.
    """
    return _trained_adapter_from_run(path, model_config, "grpo")


def _dpo_adapter_from_run(path: Path, model_config: dict) -> tuple[Path, dict, dict[Path, str]]:
    """Validate the DPO inventory; independent numerical reload remains mandatory."""
    return _trained_adapter_from_run(path, model_config, "dpo")


def _sft_variant(trained: dict, launch_identity: dict | None = None) -> str:
    """Resolve legacy single-turn SFT without allowing repair lineage to vanish.

    A missing variant is compatible only with the historical single-turn
    contract. Repair artifacts explicitly bind both their config and result;
    production launch identities additionally carry the same variant.
    """
    config = trained.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("SFT variant requires a recorded configuration object")
    variant = config.get("sft_variant", "admitted_single_turn")
    if not isinstance(variant, str) or variant not in {"admitted_single_turn", "repair_final_assistant"}:
        raise ValueError("unsupported SFT variant")
    if trained.get("sft_variant", "admitted_single_turn") != variant:
        raise ValueError("SFT result variant differs from its configuration")
    if launch_identity is not None:
        if not isinstance(launch_identity, dict) or launch_identity.get("sft_variant", "admitted_single_turn") != variant:
            raise ValueError("SFT launch identity variant differs from its training result")
    if variant == "repair_final_assistant":
        if not isinstance(trained.get("repair_sft"), dict) or not trained["repair_sft"]:
            raise ValueError("repair SFT variant requires its recorded data lineage")
        if launch_identity is not None and (
            not isinstance(launch_identity.get("repair_sft"), dict) or not launch_identity["repair_sft"]
        ):
            raise ValueError("repair SFT launch requires its recorded data lineage")
        if launch_identity is not None and launch_identity["repair_sft"] != trained["repair_sft"]:
            raise ValueError("repair SFT launch lineage differs from its training result")
    elif (any("repair_sft" in value for value in (config, trained, launch_identity or {}))
          or trained.get("train_objective") == "repair_final_assistant"):
        raise ValueError("repair SFT lineage cannot be downgraded to the single-turn variant")
    return variant


def _trained_adapter_from_run(path: Path, model_config: dict, method: str) -> tuple[Path, dict, dict[Path, str]]:
    label = method.upper()
    if path.is_symlink():
        raise ValueError("training report symlinks are forbidden")
    run, digest = _read_hashed(path)
    if (run.get("kind") != f"{method}_launch" or run.get("ok") is not True
            or run.get("status") != "completed" or run.get("training_executed") is not True
            or run.get("check_only") is not False):
        raise ValueError(f"{method}_run must be a successful actual {label} launch report")
    trained = run.get("trainer_result")
    if not isinstance(trained, dict) or (
        trained.get("status") != "completed" or trained.get("training_executed") is not True
        or trained.get("evidence_level") != f"real_data_{method}"
        or type(trained.get("global_step")) is not int or trained["global_step"] < 1
    ):
        raise ValueError(f"{label} run lacks completed real-data optimizer evidence")
    sft_variant = _sft_variant(trained, run.get("identity", {})) if method == "sft" else None
    repair_snapshot = path.parent / "repair_inputs"
    if sft_variant == "admitted_single_turn" and (repair_snapshot.exists() or repair_snapshot.is_symlink()):
        raise ValueError("repair SFT snapshot cannot be downgraded to a single-turn artifact")
    source_model = trained.get("model", {})
    if source_model.get("injected_fixture") is not False or any(
        source_model.get(name) != model_config[name] for name in ("id", "revision")
    ):
        raise ValueError("adapter must come from the same immutable non-fixture base model")
    fingerprints = trained.get("model_artifact_sha256")
    if not isinstance(fingerprints, dict) or not fingerprints:
        raise ValueError(f"{label} run must include saved model artifact SHA256 fingerprints")
    identity = canonical_sha256(fingerprints)
    if (method in {"grpo", "dpo"} or "model_artifact_identity" in trained) and trained.get("model_artifact_identity") != identity:
        raise ValueError("saved model artifact identity differs from its complete inventory")
    if not {"adapter_config.json", "adapter_model.safetensors"}.issubset(fingerprints):
        raise ValueError("an explicitly fingerprinted safetensors LoRA adapter is required")
    root = path.parent / "model"
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"{label} model/ must be a regular directory beside training_run.json")
    root = root.resolve()
    actual_paths = set()
    for entry in root.rglob("*"):
        if entry.is_symlink():
            raise ValueError("adapter artifact symlinks are forbidden")
        if entry.is_file():
            actual_paths.add(entry.relative_to(root).as_posix())
        elif not entry.is_dir():
            raise ValueError("adapter artifact non-regular files are forbidden")
    if actual_paths != set(fingerprints):
        raise ValueError("adapter directory differs from the complete saved artifact inventory")
    tracked = {path: digest}
    for relative, expected in fingerprints.items():
        artifact = _contained(root, relative)
        if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            raise ValueError("invalid adapter artifact SHA256")
        if not artifact.is_file() or file_sha256(artifact) != expected:
            raise ValueError(f"adapter artifact bytes differ from the successful {label} run")
        tracked[artifact] = expected
    adapter_config, _ = _read_hashed(root / "adapter_config.json")
    if adapter_config.get("peft_type") != "LORA":
        raise ValueError("only recorded LoRA adapters are supported")
    if adapter_config.get("base_model_name_or_path") != model_config["id"]:
        raise ValueError("adapter configuration names a different base model")
    declared_revision = adapter_config.get("revision")
    if declared_revision is not None and declared_revision != model_config["revision"]:
        raise ValueError("adapter configuration revision differs from the frozen base")
    metadata = {
        "sha256": identity, "files": fingerprints,
        f"{method}_run_sha256": digest, "chat_template_sha256": trained.get("chat_template_sha256"),
        "training_method": method,
    }
    if method == "sft":
        metadata["sft_variant"] = sft_variant
    if method in {"grpo", "dpo"}:
        metadata["initial_sft_adapter"] = copy.deepcopy(trained.get("initial_sft_adapter"))
    if method == "dpo":
        metadata["reference_identity"] = copy.deepcopy(trained.get("reference_identity"))
    return root, metadata, tracked


def _generation_adapter(config: dict, config_path: Path) -> tuple[Path | None, dict | None, dict[Path, str]]:
    """Resolve a production policy and bind any mandatory independent reload."""
    methods = [method for method in ("sft", "grpo", "dpo") if config.get(f"{method}_run") is not None]
    if len(methods) > 1:
        raise ValueError("trained artifact selectors are mutually exclusive")
    method = methods[0] if methods else "sft"
    declared = config.get(f"{method}_run")
    if declared is None:
        return None, None, {}

    def relative_path(value: str) -> Path:
        path = Path(value)
        return (path if path.is_absolute() else config_path.parent / path).absolute()

    run_path = relative_path(declared)
    resolver = {"sft": _adapter_from_run, "grpo": _grpo_adapter_from_run, "dpo": _dpo_adapter_from_run}[method]
    root, metadata, tracked = resolver(run_path, config["model"])
    reload_path = config.get(f"{method}_reload")
    if method in {"grpo", "dpo"} and reload_path is None:
        raise ValueError(f"{method.upper()} generation requires its independent reload evidence")
    if method == "sft" and metadata["sft_variant"] == "repair_final_assistant" and reload_path is None:
        raise ValueError("repair SFT generation requires its independent reload evidence")
    if reload_path is not None:
        from .reload import validate_dpo_reload_evidence, validate_grpo_reload_evidence, validate_sft_reload_evidence

        validator = {"sft": validate_sft_reload_evidence, "grpo": validate_grpo_reload_evidence,
                     "dpo": validate_dpo_reload_evidence}[method]
        reload_identity, reload_inputs = validator(run_path, relative_path(reload_path))
        verified_runtime = reload_identity.get("runtime", {})
        if any(verified_runtime.get(name) != config["runtime"][name] for name in ("device", "dtype")):
            raise ValueError("generation device/dtype differs from the independently verified reload runtime")
        if method == "sft" and reload_identity.get("sft_variant", "admitted_single_turn") != metadata["sft_variant"]:
            raise ValueError("generation SFT variant differs from the independently verified reload")
        metadata["reload_verification"] = reload_identity
        tracked.update(reload_inputs)
    return root, metadata, tracked


def _fixture_local_artifact(paths: tuple[Path, Path | None, Path | None, str], config: dict) -> tuple[Path, Path | None, dict, dict[Path, str]]:
    """Validate explicit offline artifacts without manufacturing production evidence."""
    from .reload import (artifact_inventory, validate_fixture_dpo_reload_evidence,
                         validate_fixture_grpo_reload_evidence, validate_fixture_sft_reload_evidence)

    base, trained_path, reload_path, method = paths
    if method not in {"sft", "grpo", "dpo", "base"}:
        raise ValueError("unsupported fixture artifact training method")
    if config["runtime"] != {"device": "cpu", "dtype": "float32"}:
        raise ValueError("saved offline fixture inference requires the CPU float32 profile")
    if any(config.get(f"{stage}_{suffix}") is not None
           for stage in ("sft", "grpo", "dpo") for suffix in ("run", "reload")):
        raise ValueError("local fixture artifacts cannot consume production artifact selectors")
    if (trained_path is None) != (reload_path is None):
        raise ValueError("fixture training result and independent reload report must be provided together")
    base_files = artifact_inventory(base)
    tracked = {base / name: digest for name, digest in base_files.items()}
    metadata: dict[str, Any] = {
        "training_method": "base", "fixture_base_sha256": canonical_sha256(base_files),
        "fixture_base_files": base_files,
    }
    adapter = None
    if trained_path is not None:
        validator = {"sft": validate_fixture_sft_reload_evidence, "grpo": validate_fixture_grpo_reload_evidence,
                     "dpo": validate_fixture_dpo_reload_evidence}[method]
        identity, reload_inputs = validator(
            trained_path, base, reload_path, evidence_level="software_fixture",
        )
        trained, trained_hash = _read_hashed(trained_path)
        if trained.get("config", {}).get("model") != config["model"]:
            raise ValueError("fixture generation model identity differs from its recorded training config")
        metadata.update({
            "training_method": method, "sha256": trained["model_artifact_identity"],
            "files": trained["model_artifact_sha256"], f"{method}_result_sha256": trained_hash,
            "chat_template_sha256": trained["chat_template_sha256"],
            "reload_verification": identity,
        })
        if method == "sft":
            metadata["sft_variant"] = _sft_variant(trained)
            if identity.get("sft_variant", "admitted_single_turn") != metadata["sft_variant"]:
                raise ValueError("fixture SFT variant differs from the independently verified reload")
        if method in {"grpo", "dpo"}:
            metadata["initial_sft_adapter"] = copy.deepcopy(trained.get("initial_sft_adapter"))
        if method == "dpo":
            metadata["reference_identity"] = copy.deepcopy(trained.get("reference_identity"))
        adapter = trained_path.parent / "model"
        tracked.update(reload_inputs)
    return base, adapter, metadata, tracked


def _load_runtime(config: dict, adapter: Path | None, model: Any, tokenizer: Any, *,
                  fixture_base: Path | None = None) -> tuple:
    # Transformers 5.25.1 otherwise enables mutable Hub kernels by default.
    # This process runs the recorded built-in attention implementation only.
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if importlib.metadata.version("transformers") != "5.25.1":
        raise RuntimeError("the verified inference API baseline is transformers==5.25.1")
    device, precision = config["runtime"]["device"], config["runtime"]["dtype"]
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if precision == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("the selected CUDA device does not support bfloat16")
        torch.cuda.reset_peak_memory_stats()
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise RuntimeError("this generation adapter supports one inference process")
    set_seed(config["generation"]["seed"])
    dtype = torch.float32 if precision == "float32" else torch.bfloat16
    started = time.perf_counter()
    injected = model is not None
    if model is None:
        base_arguments = ({"local_files_only": True} if fixture_base is not None
                          else {"revision": config["model"]["revision"]})
        base_source = str(fixture_base) if fixture_base is not None else config["model"]["id"]
        model = AutoModelForCausalLM.from_pretrained(
            base_source, **base_arguments,
            trust_remote_code=False, dtype=dtype, use_safetensors=True,
            use_kernels=False, attn_implementation="sdpa",
        )
        tokenizer_source = str(adapter) if fixture_base is not None and adapter is not None else base_source
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source, **base_arguments,
            trust_remote_code=False,
        )
    else:
        model.set_use_kernels(False)
        model.set_attn_implementation("sdpa")
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True,
                                          is_trainable=False, use_safetensors=True)
    if injected:
        model.to(device=device, dtype=dtype)
    else:
        # The base was loaded at the requested precision; PEFT may intentionally
        # retain FP32 LoRA parameters. Casting the whole model here would round
        # the adapter after its independent byte/numerical reload verification.
        model.to(device=device)
    model.eval()
    if model.use_kernels or model.config._attn_implementation != "sdpa":
        raise ValueError("runtime differs from the frozen built-in SDPA/no-Hub-kernels profile")
    if device == "cuda":
        torch.cuda.synchronize()
    return model, tokenizer, time.perf_counter() - started


def _fixture_fingerprint(model: Any) -> str:
    """Random fixture policies must be identified by their actual parameter bytes."""
    import torch

    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(tensor.dtype).encode() + b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode() + b"\0")
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(raw)
    return digest.hexdigest()


def _eos_token_ids(model_eos: Any, tokenizer_eos: Any) -> set[int]:
    """A chat turn terminator and the document EOS are both valid stop tokens."""
    selected = set()
    for declared in (model_eos, tokenizer_eos):
        if declared is None:
            continue
        values = declared if isinstance(declared, list) else [declared]
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("model/tokenizer EOS IDs must be nonnegative integers")
        selected.update(values)
    if not selected:
        raise ValueError("model/tokenizer must declare usable EOS token IDs")
    return selected


def _decode_configs(model: Any, tokenizer: Any, max_new_tokens: int) -> tuple:
    """Resolve the pinned API's defaults without loading weights or generating."""
    from transformers import GenerationConfig

    eos_ids = _eos_token_ids(
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        tokenizer.eos_token_id,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("tokenizer needs an existing pad token or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    decode = GenerationConfig(
        do_sample=False, num_beams=1, num_return_sequences=1,
        max_new_tokens=max_new_tokens, min_new_tokens=0,
        repetition_penalty=1.0, no_repeat_ngram_size=0, use_cache=True,
        eos_token_id=sorted(eos_ids), pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=False, output_scores=False, output_logits=False,
        output_attentions=False, output_hidden_states=False,
    )
    # Transformers 5.25.1 starts unset settings at None, then merges the
    # checkpoint and global defaults. Persist that resolved configuration,
    # rather than mislabeling the unresolved request as effective settings.
    resolved, _ = model._prepare_generation_config(decode)
    if any(getattr(resolved, field, None) is not None for field in (
        "stop_strings", "max_time", "forced_bos_token_id", "forced_eos_token_id",
        "force_words_ids", "constraints", "bad_words_ids", "sequence_bias",
        "watermarking_config",
    )):
        raise ValueError("checkpoint generation defaults add unsupported stop/forcing/filtering behavior")
    return decode, resolved, eos_ids


def _inference_rows(config: dict, tasks: list[dict], model: Any, tokenizer: Any,
                    identity: dict, output: Path) -> tuple[int, dict]:
    import torch

    setting = config["generation"]
    decode, resolved_decode, eos_ids = _decode_configs(model, tokenizer, setting["max_new_tokens"])
    maximum_context = getattr(model.config, "max_position_embeddings", None)
    prompts = [prepare_prompt_ids(task, tokenizer, setting["max_prompt_tokens"]) for task in tasks]
    if type(maximum_context) is int and any(
        len(prompt) + setting["max_new_tokens"] > maximum_context for prompt in prompts
    ):
        raise ValueError("a frozen prompt plus generation budget exceeds model context capacity")
    count, token_total, seconds_total = 0, 0, 0.0
    with output.open("x", encoding="utf-8") as handle:
        for task, prompt_ids in zip(tasks, prompts):
            if config["runtime"]["device"] == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            inputs = torch.tensor([prompt_ids], dtype=torch.long, device=config["runtime"]["device"])
            with torch.inference_mode(), torch.autocast(
                device_type=config["runtime"]["device"], dtype=torch.bfloat16,
                enabled=config["runtime"]["device"] == "cuda" and config["runtime"]["dtype"] == "bfloat16",
            ):
                emitted = model.generate(
                    input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    generation_config=decode,
                )
            if config["runtime"]["device"] == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if emitted.ndim != 2 or emitted.shape[0] != 1:
                raise ValueError("greedy generation must produce exactly one candidate per task")
            new_ids, termination = validate_generated_tokens(
                emitted[0].detach().cpu().tolist(), prompt_ids,
                setting["max_new_tokens"], eos_ids,
            )
            completion = tokenizer.decode(new_ids, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)
            if not isinstance(completion, str):
                raise ValueError("tokenizer.decode must return text")
            record = {
                **identity, "task_id": task["task_id"], "task_family": task["task_family"],
                "split": task["split"], "task_sha256": task["task_sha256"],
                "completion": completion, "completion_sha256": hashlib.sha256(completion.encode()).hexdigest(),
                "completion_tokens": len(new_ids), "completion_token_ids": new_ids,
                "prompt_tokens": len(prompt_ids), "prompt_token_sha256": canonical_sha256(prompt_ids),
                "prompt_sha256": hashlib.sha256(task["prompt"].encode()).hexdigest(),
                "attempt": 1, "tool_calls": 0, "termination": termination,
                "eos_emitted": new_ids[-1] in eos_ids,
                "token_budget_reached": len(new_ids) == setting["max_new_tokens"],
                "wall_seconds": elapsed,
            }
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            count += 1
            token_total += len(new_ids)
            seconds_total += elapsed
    costs = {
        "generated_tokens_including_eos": token_total,
        "generation_seconds": seconds_total,
        "timing_scope": "single-request prefill and decoding including tensor creation/synchronization; excludes tokenization and loading",
        "resolved_generation_config": resolved_decode.to_dict(),
        "resolved_generation_config_sha256": canonical_sha256(resolved_decode.to_dict()),
        "generation_config_resolution": "checkpoint and global defaults resolved; total sequence lengths are subsequently adjusted per prompt using the fixed new-token budget",
        "eos_policy": "union of model document-end IDs and tokenizer chat-turn-end IDs",
        "torch_deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "reproducibility_scope": "greedy decoding with a fixed seed; cross-device bitwise identity is not asserted",
        "gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None,
    }
    if config["runtime"]["device"] == "cuda":
        costs.update(gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                     gpu_memory_scope="process peak since before model loading")
    return count, costs


def generate_candidates(
    config_path: Path, bundle_manifest_path: Path, output_dir: Path, *,
    model: Any = None, tokenizer: Any = None, evidence_level: str = "model_generation",
) -> dict:
    """Produce predictions.jsonl and generation_manifest.json in a fresh directory.

    Injection is an explicit software-fixture testing hook. Real inference
    requires clean committed source, admitted public tasks and immutable model
    identity. Failed/invalidated runs never publish a complete predictions file.
    """
    return _generate_candidates(config_path, bundle_manifest_path, output_dir, model=model,
                                tokenizer=tokenizer, evidence_level=evidence_level)


def generate_fixture_artifact_candidates(
    config_path: Path, bundle_manifest_path: Path, output_dir: Path, *,
    fixture_base_path: Path, grpo_result_path: Path | None = None,
    sft_result_path: Path | None = None, dpo_result_path: Path | None = None,
    reload_report_path: Path | None = None, evidence_level: str,
) -> dict:
    """Load actual saved CPU fixture weights and an optional verified trained adapter.

    This separate integration entry point never emits production or model-quality
    evidence. Its caller supplies neither models, rollouts, nor generated text.
    Every trained branch requires its captured probe's independent reload report.
    """
    if evidence_level != "software_fixture":
        raise ValueError("local artifacts require explicit software_fixture evidence")
    declared = {method: path for method, path in (
        ("sft", sft_result_path), ("grpo", grpo_result_path), ("dpo", dpo_result_path),
    ) if path is not None}
    if len(declared) > 1:
        raise ValueError("fixture SFT, GRPO and DPO artifact selectors are mutually exclusive")
    method, trained_path = next(iter(declared.items())) if declared else ("base", None)
    paths = (Path(fixture_base_path).absolute(),
             None if trained_path is None else Path(trained_path).absolute(),
             None if reload_report_path is None else Path(reload_report_path).absolute(), method)
    return _generate_candidates(config_path, bundle_manifest_path, output_dir,
                                evidence_level=evidence_level, fixture_artifact_paths=paths)


def _generate_candidates(
    config_path: Path, bundle_manifest_path: Path, output_dir: Path, *,
    model: Any = None, tokenizer: Any = None, evidence_level: str = "model_generation",
    fixture_artifact_paths: tuple[Path, Path | None, Path | None, str] | None = None,
) -> dict:
    started = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "code_generation", "ok": False,
        "status": "validation_failed", "fixture": evidence_level == "software_fixture",
        "evidence_level": evidence_level, "model_execution_verified": False,
        "model_quality_evaluated": False, "training_executed": False,
        "private_verifiers_opened": False, "test_answers_opened": False,
        "errors": [], "created_at": datetime.now(UTC).isoformat(),
    }
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        report["errors"].append("output directory already exists; use a new directory")
        return report
    owned = False
    tracked: dict[Path, str] = {}
    head = None
    stage = "input validation"
    try:
        if not isinstance(evidence_level, str) or evidence_level not in _EVIDENCE:
            raise ValueError("unsupported generation evidence_level")
        injected = model is not None or tokenizer is not None
        local_fixture = fixture_artifact_paths is not None
        if injected and (evidence_level != "software_fixture" or model is None or tokenizer is None):
            raise ValueError("model/tokenizer injection together requires software_fixture evidence")
        if local_fixture and (injected or evidence_level != "software_fixture"):
            raise ValueError("local fixture artifacts require software_fixture evidence without model injection")
        if evidence_level == "software_fixture" and not (injected or local_fixture):
            raise ValueError("software_fixture inference requires an explicit offline model/tokenizer or saved fixture")
        config_path = Path(config_path).resolve()
        bundle_path = Path(bundle_manifest_path).resolve()
        output = output.resolve()
        config, config_hash = _read_hashed(config_path)
        errors = validate_generation_config(config)
        if errors:
            raise ValueError("invalid generation config: " + "; ".join(errors))
        from .code_eval import load_eval_bundle
        bundle, tasks, _ = load_eval_bundle(bundle_path, include_private=False)
        if bundle.get("fixture", False) and evidence_level != "software_fixture":
            raise ValueError("a fixture bundle cannot support production model generation")
        if config["generation"] != bundle["protocol"]["generation"]:
            raise ValueError("generation settings differ from the frozen evaluation protocol")
        public_entries = [(name, details) for name, details in bundle["files"].items()
                          if details.get("role") == "public_tasks"]
        if len(public_entries) != 1:
            raise ValueError("bundle must declare exactly one public tasks file")
        public_name, public_details = public_entries[0]
        public_path = _contained(bundle_path.parent, public_name)
        bundle_raw, bundle_hash = _read_hashed(bundle_path)
        if bundle_raw != bundle:
            raise ValueError("bundle changed during validation")
        tracked = {config_path: config_hash, bundle_path: bundle_hash,
                   public_path: public_details["sha256"]}
        if _input_changes(tracked):
            raise ValueError("a validated generation input changed")
        from .cli import code_checkout
        head, dirty = code_checkout()
        if not _REVISION.fullmatch(head) or (dirty and not (injected or local_fixture)):
            raise ValueError("production generation requires a clean committed PostTrainLab checkout")
        adapter_path, adapter = None, None
        fixture_base, fixture_metadata = None, None
        adapter_inputs: dict[Path, str] = {}
        if local_fixture:
            fixture_base, adapter_path, fixture_metadata, adapter_inputs = _fixture_local_artifact(fixture_artifact_paths, config)
            adapter = fixture_metadata if adapter_path is not None else None
        elif any(config.get(key) is not None for key in ("sft_run", "grpo_run", "dpo_run")):
            if injected:
                raise ValueError("an injected fixture cannot consume a production adapter")
            adapter_path, adapter, adapter_inputs = _generation_adapter(config, config_path)
        tracked.update(adapter_inputs)
        report.update({
            "code_revision": head, "code_dirty": dirty,
            "config": copy.deepcopy(config), "config_sha256": config_hash,
            "bundle_id": bundle["bundle_id"], "bundle_manifest_sha256": bundle_hash,
            "protocol_sha256": bundle["protocol_sha256"],
            "public_tasks_sha256": public_details["sha256"],
            "generation_config_sha256": bundle["generation_config_sha256"],
            "task_ids": [task["task_id"] for task in tasks], "split": bundle["split"],
            "source": bundle.get("source"), "environment": _environment(),
        })
        output.mkdir(parents=True, exist_ok=False)
        owned = True
        report["status"] = "running"
        _atomic_json(output / "generation_manifest.json", report)
        stage = "loading immutable model and tokenizer"
        loading_arguments = {"fixture_base": fixture_base} if local_fixture else {}
        model, tokenizer, loading_seconds = _load_runtime(config, adapter_path, model, tokenizer, **loading_arguments)
        template = tokenizer.get_chat_template()
        if not isinstance(template, str) or not template:
            raise ValueError("a nonempty tokenizer chat template is required")
        template_hash = hashlib.sha256(template.encode()).hexdigest()
        if adapter is not None and adapter["chat_template_sha256"] != template_hash:
            raise ValueError("the adapter was trained with a different chat template")
        policy = {
            "base_model_id": config["model"]["id"],
            "base_model_revision": config["model"]["revision"],
            "tokenizer_revision": config["model"]["revision"],
            "adapter_sha256": adapter["sha256"] if adapter else None,
            "chat_template_sha256": template_hash,
            "training_stage": adapter["training_method"] if adapter else "base",
        }
        if adapter is not None and adapter["training_method"] in {"grpo", "dpo"}:
            initial = adapter.get("initial_sft_adapter")
            policy["initial_sft_adapter_sha256"] = initial.get("sha256") if isinstance(initial, dict) else None
        if injected or local_fixture:
            policy["fixture_model_sha256"] = _fixture_fingerprint(model)
        if local_fixture:
            policy["fixture_base_artifact_sha256"] = fixture_metadata["fixture_base_sha256"]
        execution = {**config["runtime"], "backend": "transformers",
                     "hub_kernels": False, "attention_implementation": "sdpa",
                     "autocast_bfloat16": config["runtime"]["device"] == "cuda" and config["runtime"]["dtype"] == "bfloat16",
                     "parameter_dtype_policy": "explicit_fixture_precision" if injected else "preserve_loaded_parameters",
                     "transformers_version": importlib.metadata.version("transformers"),
                     "torch_version": importlib.metadata.version("torch")}
        report.update({
            "policy": policy, "policy_sha256": canonical_sha256(policy),
            "chat_template_sha256": template_hash, "adapter": adapter,
            "model_class": type(model).__name__, "tokenizer_class": type(tokenizer).__name__,
            "loading_api": "saved_offline_fixture" if local_fixture else ("injected_offline_fixture" if injected else "AutoModelForCausalLM"),
            "model_loading_seconds": loading_seconds,
            "execution_config": execution, "execution_config_sha256": canonical_sha256(execution),
        })
        record_identity = {
            key: report[key] for key in (
                "policy_sha256", "protocol_sha256", "public_tasks_sha256", "bundle_id",
                "generation_config_sha256", "execution_config_sha256", "fixture", "evidence_level",
            )
        }
        record_identity["model_revision"] = config["model"]["revision"]
        stage = "one greedy generation per frozen task"
        partial = output / "predictions.partial.jsonl"
        count, costs = _inference_rows(config, tasks, model, tokenizer, record_identity, partial)
        if count != len(tasks):
            raise ValueError("generation did not complete every frozen task")
        stage = "post-generation artifact and input verification"
        # Hashes detect modified/deleted bytes, but not a newly added file. Re-run
        # complete inventory and reload binding validation before publishing.
        try:
            if local_fixture:
                current_base, current_path, current_metadata, current_files = _fixture_local_artifact(fixture_artifact_paths, config)
                if (current_base != fixture_base or current_path != adapter_path
                        or current_metadata != fixture_metadata or current_files != adapter_inputs):
                    raise ValueError("saved fixture artifact/reload identity changed during generation")
            elif adapter is not None:
                current_path, current_adapter, current_files = _generation_adapter(config, config_path)
                if current_path != adapter_path or current_adapter != adapter or current_files != adapter_inputs:
                    raise ValueError("trained artifact/reload identity changed during generation")
        except (OSError, ValueError, TypeError, KeyError):
            report["status"] = "invalidated"
            raise
        changes = _input_changes(tracked)
        current, now_dirty = code_checkout()
        if current != head or (now_dirty and not (injected or local_fixture)):
            changes.append("source checkout changed during generation")
        if changes:
            report["status"] = "invalidated"
            raise ValueError("; ".join(changes))
        final = output / "predictions.jsonl"
        os.replace(partial, final)
        report.update({
            "ok": True, "status": "completed", "model_execution_verified": True,
            "predictions": {"path": "predictions.jsonl", "sha256": file_sha256(final), "records": count},
            "costs": costs,
        })
    except Exception as exc:
        report["errors"].append(f"{stage}: {type(exc).__name__}: {exc}")
        report["ok"] = False
        if report["status"] != "invalidated":
            report["status"] = "failed" if owned else "validation_failed"
    finally:
        report["completed_at"] = datetime.now(UTC).isoformat()
        report["total_wall_seconds"] = time.perf_counter() - started
        if owned:
            # This identity binds a report; it is not a cryptographic signature.
            report["manifest_id"] = canonical_sha256(report)
            _atomic_json(output / "generation_manifest.json", report)
    return report
