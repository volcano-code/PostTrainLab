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
    if config.get("sft_run") is not None and (
        not isinstance(config["sft_run"], str) or not config["sft_run"].strip()
    ):
        errors.append("sft_run must be a nonempty path string when provided")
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
    run, digest = _read_hashed(path)
    if (run.get("kind") != "sft_launch" or run.get("ok") is not True
            or run.get("status") != "completed" or run.get("training_executed") is not True
            or run.get("check_only") is not False):
        raise ValueError("sft_run must be a successful actual SFT launch report")
    trained = run.get("trainer_result")
    if not isinstance(trained, dict) or (
        trained.get("status") != "completed" or trained.get("training_executed") is not True
        or trained.get("evidence_level") != "real_data_sft"
        or type(trained.get("global_step")) is not int or trained["global_step"] < 1
    ):
        raise ValueError("SFT run lacks completed real-data optimizer evidence")
    source_model = trained.get("model", {})
    if source_model.get("injected_fixture") is not False or any(
        source_model.get(name) != model_config[name] for name in ("id", "revision")
    ):
        raise ValueError("adapter must come from the same immutable non-fixture base model")
    fingerprints = trained.get("model_artifact_sha256")
    if not isinstance(fingerprints, dict) or not fingerprints:
        raise ValueError("SFT run must include saved model artifact SHA256 fingerprints")
    if not {"adapter_config.json", "adapter_model.safetensors"}.issubset(fingerprints):
        raise ValueError("an explicitly fingerprinted safetensors LoRA adapter is required")
    root = path.parent / "model"
    if root.is_symlink() or not root.is_dir():
        raise ValueError("SFT model/ must be a regular directory beside training_run.json")
    root = root.resolve()
    actual_paths = set()
    for entry in root.rglob("*"):
        if entry.is_symlink():
            raise ValueError("adapter artifact symlinks are forbidden")
        if entry.is_file():
            actual_paths.add(entry.relative_to(root).as_posix())
    if actual_paths != set(fingerprints):
        raise ValueError("adapter directory differs from the complete saved artifact inventory")
    tracked = {path: digest}
    for relative, expected in fingerprints.items():
        artifact = _contained(root, relative)
        if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
            raise ValueError("invalid adapter artifact SHA256")
        if not artifact.is_file() or file_sha256(artifact) != expected:
            raise ValueError("adapter artifact bytes differ from the successful SFT run")
        tracked[artifact] = expected
    adapter_config, _ = _read_hashed(root / "adapter_config.json")
    if adapter_config.get("peft_type") != "LORA":
        raise ValueError("only recorded LoRA adapters are supported")
    if adapter_config.get("base_model_name_or_path") != model_config["id"]:
        raise ValueError("adapter configuration names a different base model")
    declared_revision = adapter_config.get("revision")
    if declared_revision is not None and declared_revision != model_config["revision"]:
        raise ValueError("adapter configuration revision differs from the frozen base")
    return root, {
        "sha256": canonical_sha256(fingerprints), "files": fingerprints,
        "sft_run_sha256": digest, "chat_template_sha256": trained.get("chat_template_sha256"),
    }, tracked


def _load_runtime(config: dict, adapter: Path | None, model: Any, tokenizer: Any) -> tuple:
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
        model = AutoModelForCausalLM.from_pretrained(
            config["model"]["id"], revision=config["model"]["revision"],
            trust_remote_code=False, dtype=dtype, use_safetensors=True,
            use_kernels=False, attn_implementation="sdpa",
        )
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["id"], revision=config["model"]["revision"],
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
        if injected and (evidence_level != "software_fixture" or model is None or tokenizer is None):
            raise ValueError("model/tokenizer injection together requires software_fixture evidence")
        if evidence_level == "software_fixture" and not injected:
            raise ValueError("software_fixture inference requires an explicit offline model/tokenizer")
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
        if not _REVISION.fullmatch(head) or (dirty and not injected):
            raise ValueError("production generation requires a clean committed PostTrainLab checkout")
        adapter_path, adapter = None, None
        if config.get("sft_run") is not None:
            if injected:
                raise ValueError("an injected fixture cannot consume a production SFT adapter")
            run_path = Path(config["sft_run"])
            if not run_path.is_absolute():
                run_path = config_path.parent / run_path
            adapter_path, adapter, adapter_inputs = _adapter_from_run(run_path.resolve(), config["model"])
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
        model, tokenizer, loading_seconds = _load_runtime(config, adapter_path, model, tokenizer)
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
        }
        if injected:
            policy["fixture_model_sha256"] = _fixture_fingerprint(model)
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
            "loading_api": "injected_offline_fixture" if injected else "AutoModelForCausalLM",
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
        changes = _input_changes(tracked)
        current, now_dirty = code_checkout()
        if current != head or (now_dirty and not injected):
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
