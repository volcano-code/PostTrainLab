"""Measured, offline DPO from a verified SFT policy on the pinned TRL 1.19 API.

The frozen reference is TRL's copy of the existing SFT adapter, named ``ref``.
Every loss forward verifies that this adapter is actually selected.  Disabling
adapters, text retokenization, implicit EOS insertion, and truncation are not
valid substitutes for the recorded initial policy or generated tokens.

API baseline: TRL 1.19.0 / 39c749ed9ce139c594b4e8540fecd0b3cbcf19c9.
https://huggingface.co/docs/trl/v1.19.0/dpo_trainer
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .provenance import canonical_sha256, file_sha256
from .training_run import _environment, _input_changes, _postflight, _read_hashed


_FIELDS = {
    "max_length", "max_steps", "batch_size", "gradient_accumulation_steps",
    "learning_rate", "beta", "loss_type", "label_smoothing", "seed", "device",
    "dtype", "activation_checkpointing", "lora",
}


def _finite(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_dpo_config(config: Any) -> list[str]:
    """Validate the supported, explicit DPO profile without importing ML code."""
    if not isinstance(config, dict):
        return ["config must be an object"]
    errors: list[str] = []
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        errors.append("schema_version must be 1")
    model = config.get("model")
    if not isinstance(model, dict):
        errors.append("model must be an object")
    else:
        if not isinstance(model.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["id"]):
            errors.append("model.id must be a Hub owner/model identifier")
        if not isinstance(model.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            errors.append("model.revision must be an immutable lowercase 40-character commit")
        if model.get("trust_remote_code") is not False:
            errors.append("model.trust_remote_code must be false")
    licenses = config.get("allowed_data_licenses")
    if not isinstance(licenses, list) or not licenses or any(not isinstance(x, str) or not x.strip() for x in licenses):
        errors.append("allowed_data_licenses must be a nonempty string list")
    profile = config.get("dpo")
    if not isinstance(profile, dict):
        errors.append("dpo must be an object")
    else:
        if set(profile) != _FIELDS:
            errors.append("dpo must declare exactly the supported explicit settings; unknown overrides are rejected")
        for key in ("max_length", "max_steps", "batch_size", "gradient_accumulation_steps"):
            if type(profile.get(key)) is not int or profile[key] < 1:
                errors.append(f"dpo.{key} must be a positive integer")
        if type(profile.get("seed")) is not int or not 0 <= profile["seed"] < 2**32:
            errors.append("dpo.seed must be an integer in [0, 2**32-1]")
        if not _finite(profile.get("learning_rate")) or profile["learning_rate"] <= 0:
            errors.append("dpo.learning_rate must be finite and positive")
        for key, expected in (("beta", 0.1), ("label_smoothing", 0.0)):
            if not _finite(profile.get(key)) or profile[key] != expected:
                errors.append(f"this standard DPO profile requires dpo.{key}={expected}")
        if profile.get("loss_type") != "sigmoid":
            errors.append("this standard DPO profile requires loss_type=sigmoid")
        if type(profile.get("activation_checkpointing")) is not bool:
            errors.append("dpo.activation_checkpointing must be boolean")
        if profile.get("device") not in ("cpu", "cuda"):
            errors.append("dpo.device must be cpu or cuda")
        if profile.get("dtype") not in ("float32", "bfloat16"):
            errors.append("dpo.dtype must be float32 or bfloat16")
        if profile.get("device") == "cpu" and profile.get("dtype") != "float32":
            errors.append("the CPU profile requires float32")
        lora = profile.get("lora")
        if not isinstance(lora, dict) or set(lora) != {"enabled", "r", "alpha", "dropout", "target_modules"}:
            errors.append("dpo.lora must declare enabled, r, alpha, dropout, target_modules")
        else:
            if lora.get("enabled") is not True:
                errors.append("this DPO profile requires the existing SFT LoRA adapter")
            for key in ("r", "alpha"):
                if type(lora.get(key)) is not int or lora[key] < 1:
                    errors.append(f"dpo.lora.{key} must be a positive integer")
            if not _finite(lora.get("dropout")) or lora["dropout"] != 0:
                errors.append("DPO requires zero LoRA dropout for exact reference parity")
            targets = lora.get("target_modules")
            if not isinstance(targets, list) or not targets or any(
                not isinstance(x, str) or not re.fullmatch(r"[A-Za-z0-9_.]+", x) for x in targets
            ):
                errors.append("dpo.lora.target_modules must be a nonempty module-name list")
            elif len(targets) != len(set(targets)):
                errors.append("dpo.lora.target_modules must be unique")
    try:
        canonical_sha256(config)
    except (TypeError, ValueError, OverflowError, RecursionError):
        errors.append("config must contain finite JSON values")
    return errors


def _ids(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(type(x) is int and x >= 0 for x in value)


def prepare_dpo_rows(rows: list[dict], tokenizer: Any, max_length: int) -> tuple[list[dict], dict]:
    """Retain every admitted pair and every actually generated completion token."""
    if type(max_length) is not int or max_length < 1 or not isinstance(rows, list) or not rows:
        raise ValueError("nonempty preference rows and positive max_length are required")
    prepared, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or row.get("split") != "train":
            raise ValueError("DPO accepts only admitted train preference pairs")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("pair_id", "task_id", "prompt")):
            raise ValueError("preference pair identifiers and public prompt must be nonempty strings")
        if row["pair_id"] in seen:
            raise ValueError("duplicate preference pair_id")
        seen.add(row["pair_id"])
        if any(not _ids(row.get(key)) for key in ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids")):
            raise ValueError("preference pairs require exact nonempty integer token sequences")
        if row.get("chosen_reward") != 1.0 or row.get("rejected_reward") != 0.0:
            raise ValueError("DPO requires verified passing-versus-failing preferences")
        if row["chosen_input_ids"] == row["rejected_input_ids"]:
            raise ValueError("chosen and rejected token sequences must differ")
        try:
            prompt_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False, truncation=False, return_dict=False,
            )
            decoded = tokenizer.batch_decode(
                [row["chosen_input_ids"], row["rejected_input_ids"]],
                skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
        except Exception as exc:
            raise ValueError(f"preference tokenizer validation failed ({type(exc).__name__}); text withheld") from exc
        if prompt_ids != row["prompt_input_ids"]:
            raise ValueError("the current SFT tokenizer does not reproduce the sampled prompt IDs")
        if decoded != [row.get("chosen"), row.get("rejected")]:
            raise ValueError("sampled completion tokens do not decode to the verified candidate texts")
        if max(len(prompt_ids) + len(row[key]) for key in ("chosen_input_ids", "rejected_input_ids")) > max_length:
            raise ValueError("an admitted pair exceeds max_length; the entire input is rejected without truncation")
        prepared.append({
            "pair_id": row["pair_id"], "task_id": row["task_id"],
            "prompt_ids": list(prompt_ids), "chosen_ids": list(row["chosen_input_ids"]),
            "rejected_ids": list(row["rejected_input_ids"]),
        })
    return prepared, {
        "input_records": len(rows), "accepted_records": len(prepared), "rejected_records": 0,
        "truncation": "reject_entire_dataset_on_any_overlength_pair", "retokenization": False,
        "eos_insertion": False, "enable_thinking": False,
        "loss_mask": "completion_only_including_actual_generated_eos_excluding_prompt_and_padding",
        "sequence_log_probability": "sum_over_actual_completion_tokens",
    }


def validate_dpo_batch(features: list[dict], input_ids: list, attention_mask: list, completion_mask: list) -> dict:
    """Check the actual collator output, including shifted completion support."""
    if not features or not isinstance(input_ids, list) or len(input_ids) != 2 * len(features):
        raise ValueError("DPO batch must concatenate chosen then rejected for every pair")
    width = max(len(row["prompt_ids"]) + len(row[key]) for key in ("chosen_ids", "rejected_ids") for row in features)
    if len(attention_mask) != len(input_ids) or len(completion_mask) != len(input_ids):
        raise ValueError("DPO batch masks have different batch sizes")
    counts = Counter(pairs=len(features), sequences=2 * len(features), input_tokens=0, completion_tokens=0,
                     prompt_tokens=0, padding_tokens=0)
    for branch, key in enumerate(("chosen_ids", "rejected_ids")):
        for index, row in enumerate(features):
            position = branch * len(features) + index
            ids = row["prompt_ids"] + row[key]
            attention = [1] * len(ids) + [0] * (width - len(ids))
            mask = [0] * len(row["prompt_ids"]) + [1] * len(row[key]) + [0] * (width - len(ids))
            if (len(input_ids[position]) != width or input_ids[position][:len(ids)] != ids
                    or attention_mask[position] != attention or completion_mask[position] != mask):
                raise ValueError("collator changed generated tokens, sequence order, or completion-only masks")
            if sum(mask[1:]) != len(row[key]):
                raise ValueError("causal label shifting lost completion tokens")
            counts.update(input_tokens=len(ids), prompt_tokens=len(row["prompt_ids"]),
                          completion_tokens=len(row[key]), padding_tokens=width - len(ids))
    return dict(counts)


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _inputs(config: dict, preference_bundle: Path, sft_run: Path, sft_reload: Path,
            fixture_base_path: Path | None = None) -> tuple:
    from .preferences import checked_sft_source, load_preference_bundle

    bundle, rows, tracked = load_preference_bundle(preference_bundle, allow_fixture=fixture_base_path is not None)
    adapter_path, adapter, adapter_files = checked_sft_source(
        sft_run, sft_reload, config["model"], config["dpo"], fixture_base_path=fixture_base_path,
    )
    if bundle.get("policy", {}).get("initial_sft_adapter") != adapter:
        raise ValueError("DPO initialization/reference must be the exact verified SFT used to sample preferences")
    if bundle.get("model") != config["model"]:
        raise ValueError("preference model identity differs from DPO initialization")
    source, source_sha = _read_hashed(preference_bundle.parent / "source_rl_manifest.json")
    if tracked.get(preference_bundle.parent / "source_rl_manifest.json") != source_sha:
        raise ValueError("preference source manifest was not admitted by the bundle reader")
    if fixture_base_path is None and source.get("source", {}).get("license") not in config["allowed_data_licenses"]:
        raise ValueError("preference source license is not allowed by the DPO configuration")
    saved, _ = _read_hashed(adapter_path / "adapter_config.json")
    lora = config["dpo"]["lora"]
    if (saved.get("r") != lora["r"] or saved.get("lora_alpha") != lora["alpha"]
            or saved.get("lora_dropout") != lora["dropout"]
            or sorted(saved.get("target_modules") or []) != sorted(lora["target_modules"])):
        raise ValueError("DPO LoRA settings differ from the verified initial SFT adapter")
    tracked.update(adapter_files)
    return bundle, rows, tracked, adapter_path, adapter


def launch_dpo(config_path: str | Path, preference_bundle: str | Path, output_dir: str | Path, *,
               sft_run: str | Path, sft_reload: str | Path, check_only: bool = False) -> dict:
    """Validate or execute production DPO; check-only imports no optional ML stack."""
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "dpo_launch", "ok": False, "status": "validation_failed",
        "check_only": check_only, "training_attempted": False, "training_executed": False,
        "model_quality_evaluated": False, "dev_contents_opened": False, "test_contents_opened": False,
        "created_at": datetime.now(timezone.utc).isoformat(), "errors": [],
    }
    try:
        config_path, bundle_path, output = Path(config_path).resolve(), Path(preference_bundle).resolve(), Path(output_dir).resolve()
        if output.exists():
            raise ValueError("output directory already exists; use a new run directory")
        config, digest = _read_hashed(config_path)
        errors = validate_dpo_config(config)
        if errors:
            raise ValueError("invalid DPO configuration: " + "; ".join(errors))
        if sft_run is None or sft_reload is None:
            raise ValueError("DPO requires its initial SFT run and independent successful reload report")
        bundle, rows, tracked, _, adapter = _inputs(config, bundle_path, Path(sft_run).resolve(), Path(sft_reload).resolve())
        tracked[config_path] = digest
        from .cli import code_checkout
        head, dirty = code_checkout()
        if dirty or not isinstance(head, str) or not re.fullmatch(r"[0-9a-f]{40}", head):
            raise ValueError("training requires a clean committed PostTrainLab checkout")
        identity = {
            "code_revision": head, "config_sha256": digest, "model": copy.deepcopy(config["model"]),
            "preference_bundle_sha256": tracked[bundle_path], "preference_bundle_id": bundle["bundle_id"],
            "train_pair_ids": [row["pair_id"] for row in rows], "initial_sft_adapter": adapter,
            "environment": _environment(),
        }
        report.update(identity=identity, run_identity=canonical_sha256(identity))
        changes = _input_changes(tracked)
        if changes:
            raise ValueError("; ".join(changes))
        if check_only:
            report.update(ok=True, status="validated")
            return report
        report.update(status="running", training_attempted=True, training_executed=None)
        result, invocation_errors = None, []
        try:
            result = run_dpo(config, bundle_path, output, sft_run=sft_run, sft_reload=sft_reload)
        except Exception as exc:
            invocation_errors.append(f"training invocation failed: {type(exc).__name__}: {exc}")
            if (output / "dpo_result.json").is_file():
                try:
                    result, _ = _read_hashed(output / "dpo_result.json")
                except (OSError, ValueError):
                    invocation_errors.append("trainer failure report is unreadable")
        changed = _postflight(tracked, head)
        if isinstance(result, dict):
            report.update(trainer_result=result, training_executed=result.get("training_executed"))
            if result.get("reference_identity") is not None:
                identity["reference_identity"] = result["reference_identity"]
                report["run_identity"] = canonical_sha256(identity)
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


def run_dpo(config: dict, preference_bundle: str | Path, output_dir: str | Path, *,
            sft_run: str | Path, sft_reload: str | Path,
            evidence_level: str = "real_data_dpo", fixture_base_path: str | Path | None = None) -> dict:
    """Execute actual DPO from disk artifacts, with no model or reward injection.

    An explicit software fixture uses an actual ``sft_result.json`` as sft_run;
    it must supply its recorded local base and independent SFT reload evidence.
    Production accepts only a successful SFT launcher report and real-data pairs.
    """
    errors = validate_dpo_config(config)
    if errors:
        raise ValueError("invalid DPO configuration: " + "; ".join(errors))
    if evidence_level not in {"real_data_dpo", "software_fixture"}:
        raise ValueError("unsupported evidence_level")
    fixture = evidence_level == "software_fixture"
    if fixture != (fixture_base_path is not None):
        raise ValueError("a local fixture base is required exclusively for explicit software_fixture evidence")
    if sft_run is None or sft_reload is None:
        raise ValueError("DPO requires its initial SFT run and independent successful reload report")
    config = copy.deepcopy(config)
    output, bundle_path = Path(output_dir).resolve(), Path(preference_bundle).resolve()
    if output.exists():
        raise FileExistsError("DPO output directory must not already exist")
    base_path = None if fixture_base_path is None else Path(fixture_base_path).resolve()
    bundle, pairs, tracked, adapter_path, adapter = _inputs(
        config, bundle_path, Path(sft_run).resolve(), Path(sft_reload).resolve(), base_path,
    )
    implementation = Path(__file__).resolve()
    tracked[implementation] = file_sha256(implementation)
    from .cli import code_checkout
    head, dirty = code_checkout()
    if not isinstance(head, str) or not re.fullmatch(r"[0-9a-f]{40}", head) or (dirty and not fixture):
        raise ValueError("production DPO requires clean committed source")
    identity = {
        "model": copy.deepcopy(config["model"]), "config_sha256": canonical_sha256(config),
        "preference_bundle_id": bundle["bundle_id"], "preference_bundle_sha256": tracked[bundle_path],
        "code_revision": head, "source_dirty": dirty, "initial_sft_adapter": adapter,
        "evidence_level": evidence_level, "dpo_implementation_sha256": tracked[implementation],
    }
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {
        "schema_version": 1, "kind": "dpo_training", "status": "running",
        "training_attempted": False, "training_executed": False, "model_quality_evaluated": False,
        "gpu_compatibility_verified": False, "pretrained_qwen35_validated": False,
        "evidence_level": evidence_level, "identity": identity, "run_identity": canonical_sha256(identity),
        "config": config, "config_sha256": canonical_sha256(config),
        "model": {**config["model"], "injected_fixture": fixture},
        "initial_sft_adapter": adapter, "admitted_pair_ids": [row["pair_id"] for row in pairs],
        "injected_fixture_sandbox": bundle.get("backend_injected", False),
        "admitted_train_task_ids": list(dict.fromkeys(row["task_id"] for row in pairs)),
        "dev_data_consumed": False, "test_data_consumed": False, "consumed_ids": {"train": []},
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    started, timings = time.perf_counter(), {}
    exposures, forward_counts = Counter(), Counter()
    gradient_steps, probe_rows = [], {}
    trainer, hook = None, None

    def capture_cost() -> None:
        result["consumed_ids"]["train"] = list(exposures)
        result["gradient_steps"] = gradient_steps
        result["cost"] = {
            "scope": "actual successful loss forwards; each pair incurs policy and frozen-reference forwards",
            "loss_forwards": dict(forward_counts), "trained_pair_exposures": dict(exposures),
            "wall_seconds": {**timings, "total": time.perf_counter() - started},
            "gpu_memory": {"measured": False, "peak_allocated_bytes": None, "peak_reserved_bytes": None},
        }
        result["evidence_sha256"] = {
            name: file_sha256(output / name) for name in ("consumed_pairs.jsonl", "loss_forwards.jsonl")
            if (output / name).is_file()
        }

    _atomic_json(output / "dpo_result.json", result)
    try:
        os.environ["USE_HUB_KERNELS"] = "NO"
        from .sft import _environment_versions
        result["environment_versions"] = _environment_versions()
        import torch
        import torch.nn.functional as functional
        from datasets import Dataset
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
        from trl import DPOConfig, DPOTrainer
        from trl.trainer.dpo_trainer import DataCollatorForPreference
        from trl.trainer.utils import use_adapter
        from .reload import (_last_logits, _tensor_sha256, artifact_inventory, bind_reload_probe,
                             capture_reload_probe, reload_probe_prefix_sha256)

        profile = config["dpo"]
        if os.environ.get("WORLD_SIZE", "1") != "1":
            raise RuntimeError("this DPO adapter requires exactly one training process")
        if profile["device"] == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            if profile["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("bfloat16 requested but unsupported by this CUDA device")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        set_seed(profile["seed"])
        loading_started = time.perf_counter()
        if fixture:
            files = artifact_inventory(base_path)
            result["fixture_base"] = {"path": str(base_path), "files": files, "sha256": canonical_sha256(files)}
        loading = ({"local_files_only": True} if fixture else {"revision": config["model"]["revision"]})
        model = AutoModelForCausalLM.from_pretrained(
            str(base_path) if fixture else config["model"]["id"], **loading, trust_remote_code=False,
            dtype=torch.float32 if profile["dtype"] == "float32" else torch.bfloat16,
            use_safetensors=True, use_kernels=False, attn_implementation="sdpa",
        )
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_path), local_files_only=True, trust_remote_code=False)
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
        model.to(device=profile["device"])
        model.config.use_cache = False
        if model.use_kernels or model.config._attn_implementation != "sdpa":
            raise RuntimeError("DPO runtime differs from the frozen SDPA/no-Hub-kernels profile")
        if set(model.peft_config) != {"default"}:
            raise RuntimeError("DPO initialization must have exactly the verified default SFT adapter")
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("tokenizer needs an existing pad token or EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        template = tokenizer.get_chat_template()
        template_sha = hashlib.sha256(template.encode("utf-8")).hexdigest()
        if template_sha != adapter["chat_template_sha256"]:
            raise RuntimeError("initial SFT chat template changed before training")
        result["chat_template_sha256"] = template_sha
        result["model"].update({
            "class": type(model).__name__, "model_type": model.config.model_type,
            "loading_api": "local_verified_sft_fixture" if fixture else "AutoModelForCausalLM+PeftModel",
            "text_only": True, "hub_kernels": False, "attention_implementation": "sdpa",
        })
        prepared, result["row_preparation"] = prepare_dpo_rows(pairs, tokenizer, profile["max_length"])
        by_id = {row["pair_id"]: row for row in prepared}
        collator = DataCollatorForPreference(pad_token_id=tokenizer.pad_token_id, max_length=None, pad_to_multiple_of=None)

        def collate(features: list[dict]) -> dict:
            batch = collator(features)
            validate_dpo_batch(features, *(batch[key].tolist() for key in ("input_ids", "attention_mask", "completion_mask")))
            batch["_posttrainlab_pair_ids"] = [row["pair_id"] for row in features]
            return batch

        class Gradients(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kwargs):
                nonlocal trainer
                if set(model.peft_config) != {"default", "ref"} or model.active_adapter != "default":
                    raise RuntimeError("DPO adapter selection changed before optimizer step")
                frozen = [p for name, p in model.named_parameters() if ".default." not in name]
                if any(p.requires_grad or p.grad is not None for p in frozen):
                    raise RuntimeError("a frozen base/reference parameter acquired a gradient")
                trainable = [p for p in model.parameters() if p.requires_grad]
                if any(p.grad is None for p in trainable) or any(not torch.isfinite(p.grad).all().item() for p in trainable):
                    raise RuntimeError("a trainable policy parameter has missing or nonfinite gradients")
                norm = torch.stack([p.grad.detach().float().norm() for p in trainable]).norm().item()
                if not math.isfinite(norm):
                    raise RuntimeError("DPO gradient norm is nonfinite")
                optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
                if optimizer_ids != {id(p) for p in trainable}:
                    raise RuntimeError("optimizer parameter inventory differs from the default policy adapter")
                gradient_steps.append({"optimizer_step": state.global_step + 1, "gradient_l2_norm": norm})
                result["training_executed"] = True

        current_forwards: list[dict] = []

        def observe_forward(module, args, kwargs, output_values):
            if not kwargs.get("fused_lm_head"):
                return
            active = module.active_adapter
            if active not in {"default", "ref"} or any(getattr(layer, "disable_adapters", False) is True for layer in module.modules()):
                raise RuntimeError("DPO loss must select the SFT policy or copied SFT reference adapter")
            labels = kwargs.get("labels")
            values = output_values.log_probs.detach().float()
            if labels is None or values.shape != labels[:, 1:].shape:
                raise RuntimeError("TRL fused LM-head log-probabilities do not align with shifted labels")
            if not torch.isfinite(values).all().item() or torch.count_nonzero(values[labels[:, 1:] == -100]).item():
                raise RuntimeError("masked prompt/padding log-probabilities are nonzero or nonfinite")
            current_forwards.append({"adapter": active, "logps": values.sum(dim=1), "labels": labels.detach().clone()})

        class MeasuredDPOTrainer(DPOTrainer):
            def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
                # 1.19's default implementation appends EOS and retokenizes.
                # The stored tokens are the actual verifier-graded generation.
                if dataset_name != "train" or list(dataset) != prepared:
                    raise RuntimeError("DPO preparation received different admitted token sequences")
                return dataset

            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                copied = dict(inputs)
                pair_ids = copied.pop("_posttrainlab_pair_ids")
                features = [by_id[pair_id] for pair_id in pair_ids]
                counts = validate_dpo_batch(features, *(copied[key].detach().cpu().tolist()
                                                       for key in ("input_ids", "attention_mask", "completion_mask")))
                if set(self.model.peft_config) != {"default", "ref"} or self.model.active_adapter != "default":
                    raise RuntimeError("the copied SFT reference adapter is missing or inactive policy is selected")
                current_forwards.clear()
                loss = super().compute_loss(model, copied, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
                if return_outputs or [item["adapter"] for item in current_forwards] != ["default", "ref"]:
                    raise RuntimeError("expected exactly one policy and one SFT-reference loss forward")
                expected_labels = copied["input_ids"].masked_fill(copied["completion_mask"] == 0, -100)
                if any(not torch.equal(item["labels"], expected_labels) for item in current_forwards):
                    raise RuntimeError("TRL changed the completion-only labels")
                policy_logps, ref_logps = [item["logps"] for item in current_forwards]
                chosen, rejected = (policy_logps - ref_logps).chunk(2)
                expected_loss = -functional.logsigmoid(0.1 * (chosen - rejected)).mean()
                if not torch.isfinite(loss).item() or not torch.allclose(loss.detach().float(), expected_loss, atol=1e-6, rtol=1e-5):
                    raise RuntimeError("actual TRL loss differs from standard summed-completion sigmoid DPO")
                forward_counts.update(batches=1, **counts, policy_input_tokens=counts["input_tokens"],
                                      reference_input_tokens=counts["input_tokens"],
                                      policy_completion_tokens=counts["completion_tokens"],
                                      reference_completion_tokens=counts["completion_tokens"])
                exposures.update(pair_ids)
                with (output / "consumed_pairs.jsonl").open("a", encoding="utf-8") as handle:
                    for row in features:
                        sequence = row["prompt_ids"] + row["chosen_ids"]
                        record = {
                            "pair_id": row["pair_id"], "task_id": row["task_id"],
                            "before_optimizer_step": self.state.global_step + 1,
                            "chosen_sequence_sha256": canonical_sha256(sequence),
                            "chosen_prefix_plus_next_token_sha256": reload_probe_prefix_sha256(sequence),
                            "chosen_sequence_length": len(sequence),
                            "rejected_sequence_sha256": canonical_sha256(row["prompt_ids"] + row["rejected_ids"]),
                            "prompt_tokens": len(row["prompt_ids"]), "chosen_tokens": len(row["chosen_ids"]),
                            "rejected_tokens": len(row["rejected_ids"]),
                        }
                        handle.write(json.dumps(record, allow_nan=False) + "\n")
                        if row["pair_id"] not in probe_rows and len(probe_rows) < 2:
                            probe_rows[row["pair_id"]] = {
                                "_posttrainlab_id": row["pair_id"], "pair_id": row["pair_id"],
                                "task_id": row["task_id"], "preference_branch": "chosen", "input_ids": sequence,
                            }
                with (output / "loss_forwards.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "before_optimizer_step": self.state.global_step + 1, "pair_ids": pair_ids,
                        "counts": counts, "loss": loss.detach().float().item(),
                        "policy_completion_logps": policy_logps.cpu().tolist(),
                        "reference_completion_logps": ref_logps.cpu().tolist(),
                        "reference_adapter": "ref", "completion_masks_verified": True,
                        "standard_sigmoid_loss_verified": True,
                    }, allow_nan=False) + "\n")
                current_forwards.clear()
                return loss

        trainer = MeasuredDPOTrainer(
            model=model, ref_model=None, processing_class=tokenizer, train_dataset=Dataset.from_list(prepared),
            data_collator=collate, callbacks=[Gradients()],
            args=DPOConfig(
                output_dir=str(output), max_steps=profile["max_steps"],
                per_device_train_batch_size=profile["batch_size"],
                gradient_accumulation_steps=profile["gradient_accumulation_steps"], learning_rate=profile["learning_rate"],
                seed=profile["seed"], data_seed=profile["seed"], max_length=None, padding_free=False,
                pad_to_multiple_of=None, beta=0.1, loss_type=["sigmoid"], loss_weights=[1.0], label_smoothing=0.0,
                f_divergence_type="reverse_kl", ld_alpha=None, use_weighting=False,
                precompute_ref_log_probs=False, sync_ref_model=False, disable_dropout=True, router_aux_loss_coef=0.0,
                use_liger_kernel=False, activation_offloading=False, remove_unused_columns=False,
                optim="adamw_torch", weight_decay=0.0, lr_scheduler_type="constant", max_grad_norm=1.0, warmup_steps=0,
                activation_checkpointing=profile["activation_checkpointing"],
                activation_checkpointing_kwargs={"use_reentrant": False},
                use_cpu=profile["device"] == "cpu", bf16=profile["dtype"] == "bfloat16", fp16=False,
                report_to="none", disable_tqdm=True, save_strategy="steps", save_steps=profile["max_steps"],
                save_total_limit=1, save_only_model=False, eval_strategy="no", logging_strategy="steps", logging_steps=1,
                dataloader_num_workers=0, dataloader_drop_last=False,
            ),
        )
        model = trainer.model
        if trainer.ref_model is not None or set(model.peft_config) != {"default", "ref"}:
            raise RuntimeError("the pinned TRL API did not clone the existing SFT adapter as ref")
        model.set_adapter("default")
        parameters = dict(model.named_parameters())
        trainable = {name: p for name, p in parameters.items() if p.requires_grad}
        reference = {name: p for name, p in parameters.items() if ".default." not in name}
        if not trainable or any(".default." not in name for name in trainable) or any(p.requires_grad for p in reference.values()):
            raise RuntimeError("DPO trainable/frozen parameter inventory is invalid")
        before = {name: _tensor_sha256(p) for name, p in trainable.items()}
        reference_hashes = {name: _tensor_sha256(p) for name, p in reference.items()}
        if any(reference_hashes.get(name.replace(".default.", ".ref.")) != digest for name, digest in before.items()):
            raise RuntimeError("the reference adapter is not an exact initial SFT copy")
        reference_identity = {
            "kind": "frozen_initial_sft", "initial_sft_adapter_sha256": adapter["sha256"],
            "parameter_sha256": reference_hashes, "parameter_identity": canonical_sha256(reference_hashes),
            "frozen": True, "reference_mode": "trl_cloned_sft_adapter",
        }
        identity["reference_identity"] = reference_identity
        result.update(reference_identity=reference_identity, run_identity=canonical_sha256(identity))
        contexts = [(row["prompt_ids"] + row["chosen_ids"])[:256] for row in prepared[:2]]
        was_training = model.training
        model.eval()
        policy_logits = [_last_logits(model, ids, profile["device"], profile["dtype"]) for ids in contexts]
        with use_adapter(model, "ref"):
            reference_logits = [_last_logits(model, ids, profile["device"], profile["dtype"]) for ids in contexts]
        model.train(was_training)
        if any(not torch.equal(a, b) for a, b in zip(policy_logits, reference_logits)):
            raise RuntimeError("initial policy/reference logits differ")
        result["reference_checks"] = {
            "before_parameter_sha256": reference_hashes, "initial_adapter_parameter_bytes_equal": True,
            "initial_policy_reference_logits_equal": True, "probe_contexts": contexts,
            "before_logits_sha256": [_tensor_sha256(x) for x in reference_logits],
            "parameter_scope": "all shared frozen base parameters and the complete ref adapter",
            "diagnostic_forwards": {
                "initial_policy": len(contexts), "initial_reference": len(contexts), "final_reference": 0,
                "initial_policy_input_tokens": sum(map(len, contexts)),
                "initial_reference_input_tokens": sum(map(len, contexts)), "final_reference_input_tokens": 0,
                "scope": "bounded reference diagnostics; excluded from optimizer loss-forward token counts",
            },
        }
        result["trainable_parameters"] = {
            "count": sum(p.numel() for p in trainable.values()), "total_parameter_count": sum(p.numel() for p in parameters.values()),
            "tensor_names": list(trainable), "before_sha256": before,
        }
        hook = model.register_forward_hook(observe_forward, with_kwargs=True)
        timings["model_tokenizer_and_reference_preflight"] = time.perf_counter() - loading_started
        changes = _input_changes(tracked)
        if changes:
            raise RuntimeError("; ".join(changes))
        result["training_attempted"] = True
        training_started = time.perf_counter()
        outcome = trainer.train()
        if profile["device"] == "cuda":
            torch.cuda.synchronize()
        timings["optimizer_training"] = time.perf_counter() - training_started
        result["global_step"] = int(trainer.state.global_step)
        if result["global_step"] != profile["max_steps"] or len(gradient_steps) != profile["max_steps"]:
            raise RuntimeError("training stopped before the requested optimizer-step budget")
        if not any(step["gradient_l2_norm"] > 0 for step in gradient_steps):
            raise RuntimeError("DPO produced no finite nonzero gradient")
        if any(not torch.isfinite(p).all().item() for p in trainable.values()):
            raise RuntimeError("DPO produced nonfinite trainable parameters")
        after = {name: _tensor_sha256(p) for name, p in trainable.items()}
        changed = [name for name in trainable if before[name] != after[name]]
        if not changed:
            raise RuntimeError("DPO changed no policy parameter")
        result["trainable_parameters"]["after_sha256"] = after
        frozen_after = {name: _tensor_sha256(p) for name, p in reference.items()}
        if frozen_after != reference_hashes:
            raise RuntimeError("DPO modified the frozen initial SFT reference")
        model.eval()
        with use_adapter(model, "ref"):
            final_reference_logits = [_last_logits(model, ids, profile["device"], profile["dtype"]) for ids in contexts]
        if any(not torch.equal(a, b) for a, b in zip(reference_logits, final_reference_logits)):
            raise RuntimeError("frozen reference logits changed during DPO")
        result["reference_checks"].update(
            after_parameter_sha256=frozen_after, after_logits_unchanged=True,
            after_logits_sha256=[_tensor_sha256(x) for x in final_reference_logits],
        )
        result["reference_checks"]["diagnostic_forwards"].update(
            final_reference=len(contexts), final_reference_input_tokens=sum(map(len, contexts)),
        )
        optimizer_states = list(trainer.optimizer.state.values())
        optimizer_steps = [int(state["step"].item()) for state in optimizer_states if "step" in state]
        if (len(optimizer_steps) != len(trainable) or min(optimizer_steps, default=0) != profile["max_steps"]
                or any(not torch.isfinite(state[key]).all().item() for state in optimizer_states for key in ("exp_avg", "exp_avg_sq"))
                or not any(torch.count_nonzero(state["exp_avg"]).item() for state in optimizer_states)):
            raise RuntimeError("actual AdamW state does not prove finite completed updates")
        capture_cost()
        probe_started = time.perf_counter()
        probe = capture_reload_probe(
            model, probe_rows.values(), output, consumed_train_ids=exposures, config=config,
            chat_template_sha256=template_sha, evidence_level=evidence_level,
            trainable_parameter_sha256=after, training_kind="dpo",
        )
        timings["reload_probe_capture"] = time.perf_counter() - probe_started
        model_output = output / "model"
        # Only the policy adapter is a deployable output; ref remains in the
        # training checkpoint and its immutable hashes in the training report.
        model.save_pretrained(str(model_output), selected_adapters=["default"], safe_serialization=True)
        tokenizer.save_pretrained(str(model_output))
        trainer.save_state()
        checkpoint = output / f"checkpoint-{result['global_step']}"
        if not all((checkpoint / name).is_file() for name in ("optimizer.pt", "scheduler.pt", "trainer_state.json")):
            raise RuntimeError("final optimizer checkpoint is incomplete")
        result["model_artifact_sha256"] = artifact_inventory(model_output)
        result["model_artifact_identity"] = canonical_sha256(result["model_artifact_sha256"])
        result["reload_probe"] = bind_reload_probe(probe, result["model_artifact_identity"])
        changes = _input_changes(tracked)
        if changes:
            raise RuntimeError("; ".join(changes))
        final_bundle, _, _, _, final_adapter = _inputs(
            config, bundle_path, Path(sft_run).resolve(), Path(sft_reload).resolve(), base_path,
        )
        if final_bundle != bundle or final_adapter != adapter:
            raise RuntimeError("preference or verified SFT inventory changed during DPO")
        if fixture and artifact_inventory(base_path) != result["fixture_base"]["files"]:
            raise RuntimeError("fixture base inventory changed during DPO")
        if any(isinstance(value, (int, float)) and not math.isfinite(value) for value in outcome.metrics.values()):
            raise RuntimeError("DPO reported nonfinite metrics")
        capture_cost()
        if profile["device"] == "cuda":
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            result["cost"]["gpu_memory"] = {
                "measured": True, "device_name": props.name, "device_total_bytes": props.total_memory,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        result.update(
            status="completed", metrics={"train": outcome.metrics},
            gpu_compatibility_verified=profile["device"] == "cuda",
            pretrained_qwen35_validated=not fixture and config["model"]["id"] == "Qwen/Qwen3.5-2B",
            validation={
                "finite_nonzero_gradient_observed": True, "trainable_parameters_finite": True,
                "changed_parameter_tensor_count": len(changed), "changed_parameter_names": changed,
                "actual_optimizer_state_steps": optimizer_steps, "optimizer_checkpoint_present": True,
                "pre_save_reload_probe_captured": True, "checkpoint_reload_verified": False,
                "completion_masks_verified": True, "standard_sigmoid_loss_verified": True,
                "frozen_reference_unchanged": True, "model_quality_evaluated": False,
            }, artifacts={"model": str(model_output), "checkpoint": str(checkpoint)},
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        _atomic_json(output / "dpo_result.json", result)
        return result
    except BaseException as exc:
        if trainer is not None:
            result["global_step"] = int(trainer.state.global_step)
        capture_cost()
        result.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)},
                      finished_at=datetime.now(timezone.utc).isoformat())
        _atomic_json(output / "dpo_result.json", result)
        raise
    finally:
        if hook is not None:
            hook.remove()
