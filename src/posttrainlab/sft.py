"""Response-only SFT on admitted instruction/answer records.

The optional training stack is imported only by :func:`run_sft`.  Preparation
uses the tokenizer's real chat template and checks the exact token prefix;
it never guesses a character/token boundary or silently truncates an answer.

API baseline: TRL 1.19.0, commit 39c749ed9ce139c594b4e8540fecd0b3cbcf19c9.
See https://huggingface.co/docs/trl/v1.19.0/sft_trainer and the pinned upstream
``tests/test_sft_trainer.py`` text-only Qwen3.5 AutoModelForCausalLM test.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .data import audit_dataset
from .provenance import canonical_sha256, file_sha256


_EVIDENCE_LEVELS = {"real_data_sft", "software_fixture"}
SFT_VARIANTS = {"admitted_single_turn", "repair_final_assistant"}
_API_VERSIONS = {"trl": "1.19.0", "transformers": "5.25.1", "peft": "0.22.0"}
_FORBIDDEN_FIELDS = {"verifier", "test_list", "test_imports", "hidden_tests", "test_code"}


def _finite_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_sft_config(config: Any) -> list[str]:
    """Return configuration errors without importing torch or contacting a Hub."""
    if not isinstance(config, dict):
        return ["config must be an object"]
    errors: list[str] = []
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        errors.append("schema_version must be 1")
    variant = config.get("sft_variant", "admitted_single_turn")
    if not isinstance(variant, str) or variant not in SFT_VARIANTS:
        errors.append("sft_variant must be admitted_single_turn or repair_final_assistant")
    model = config.get("model")
    if not isinstance(model, dict):
        errors.append("model must be an object")
    else:
        if not isinstance(model.get("id"), str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model["id"]
        ):
            errors.append("model.id must be a Hub owner/model identifier")
        if not isinstance(model.get("revision"), str) or not re.fullmatch(
            r"[0-9a-f]{40}", model["revision"]
        ):
            errors.append("model.revision must be an immutable lowercase 40-character commit")
        if model.get("trust_remote_code") is not False:
            errors.append("model.trust_remote_code must be false")
    licenses = config.get("allowed_data_licenses")
    if not isinstance(licenses, list) or not licenses or any(
        not isinstance(item, str) or not item.strip() for item in licenses
    ):
        errors.append("allowed_data_licenses must be a nonempty list of strings")
    sft = config.get("sft")
    if not isinstance(sft, dict):
        errors.append("sft must be an object")
    else:
        for field in ("max_length", "max_steps", "batch_size", "gradient_accumulation_steps"):
            minimum = 2 if field == "max_length" else 1
            if type(sft.get(field)) is not int or sft[field] < minimum:
                errors.append(f"sft.{field} must be an integer >= {minimum}")
        if type(sft.get("seed")) is not int or sft["seed"] < 0:
            errors.append("sft.seed must be a nonnegative integer")
        rate = sft.get("learning_rate")
        if not _finite_number(rate) or rate <= 0:
            errors.append("sft.learning_rate must be positive and finite")
        if sft.get("device") not in ("cpu", "cuda"):
            errors.append("sft.device must be cpu or cuda")
        if sft.get("dtype") not in ("float32", "bfloat16"):
            errors.append("sft.dtype must be float32 or bfloat16")
        if sft.get("device") == "cpu" and sft.get("dtype") != "float32":
            errors.append("the CPU integration profile requires float32")
        lora = sft.get("lora")
        if not isinstance(lora, dict) or type(lora.get("enabled")) is not bool:
            errors.append("sft.lora must contain a boolean enabled field")
        elif lora["enabled"]:
            for field in ("r", "alpha"):
                if type(lora.get(field)) is not int or lora[field] < 1:
                    errors.append(f"sft.lora.{field} must be a positive integer")
            dropout = lora.get("dropout")
            if not _finite_number(dropout) or not 0 <= dropout < 1:
                errors.append("sft.lora.dropout must be finite and in [0, 1)")
            targets = lora.get("target_modules")
            if not isinstance(targets, list) or not targets or any(
                not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_.]+", item)
                for item in targets
            ):
                errors.append("sft.lora.target_modules must be a nonempty list of module names")
            elif len(set(targets)) != len(targets):
                errors.append("sft.lora.target_modules must not contain duplicates")
    try:
        canonical_sha256(config)
    except (ValueError, TypeError, OverflowError, RecursionError):
        errors.append("config must contain finite JSON values")
    return errors


class SFTPreparationError(ValueError):
    """The entire dataset is rejected; ``report`` contains counts, never text."""

    def __init__(self, report: dict[str, Any]):
        self.report = report
        super().__init__(
            f"SFT preparation rejected {report['rejected_records']} of "
            f"{report['input_records']} records: " + "; ".join(report["errors"])
        )


def _token_ids(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(type(x) is int and x >= 0 for x in value)


def prepare_sft_rows(
    records: Iterable[dict[str, Any]], tokenizer: Any, max_length: int
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """Build exact response labels, failing the whole input on any bad row.

    ``enable_thinking=False`` is passed to both template applications.  The
    complete training sequence must begin with exactly the generation prompt's
    token IDs.  Every prompt/padding label is -100, while the template's answer
    and end-of-turn tokens remain supervised.  No max-length tokenizer option
    that could truncate is used.
    """
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length must be an integer >= 2")
    rows: list[dict[str, list[int]]] = []
    report: dict[str, Any] = {
        "input_records": 0,
        "accepted_records": 0,
        "rejected_records": 0,
        "overlength_records": 0,
        "prefix_mismatch_records": 0,
        "zero_target_records": 0,
        "total_tokens": 0,
        "supervised_tokens": 0,
        "max_observed_length": 0,
        "max_length": max_length,
        "truncation": "reject_entire_dataset_on_any_overlength_record",
        "enable_thinking": False,
        "errors": [],
    }
    for index, record in enumerate(records, 1):
        report["input_records"] += 1
        error = None
        if not isinstance(record, dict) or any(
            not isinstance(record.get(key), str) or not record[key].strip()
            for key in ("prompt", "answer")
        ):
            error = "prompt and answer must be nonempty strings"
        else:
            messages = [{"role": "user", "content": record["prompt"]}]
            try:
                prompt_ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, truncation=False, return_dict=False,
                )
                full_ids = tokenizer.apply_chat_template(
                    messages + [{"role": "assistant", "content": record["answer"]}],
                    tokenize=True, add_generation_prompt=False,
                    enable_thinking=False, truncation=False, return_dict=False,
                )
            except Exception as exc:
                # Do not copy a tokenizer's exception message: it may include data.
                error = f"chat template failed ({type(exc).__name__})"
            else:
                if not _token_ids(prompt_ids) or not _token_ids(full_ids):
                    error = "chat template must return a nonempty list of integer token IDs"
                else:
                    report["max_observed_length"] = max(report["max_observed_length"], len(full_ids))
                    if full_ids[:len(prompt_ids)] != prompt_ids:
                        report["prefix_mismatch_records"] += 1
                        error = "generation prompt is not an exact token prefix of the full conversation"
                    elif len(full_ids) > max_length:
                        report["overlength_records"] += 1
                        error = f"sequence has {len(full_ids)} tokens, exceeding max_length={max_length}"
                    elif len(full_ids) <= len(prompt_ids):
                        report["zero_target_records"] += 1
                        error = "no response token survives causal-label shifting"
                    else:
                        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
                        supervised = sum(label != -100 for label in labels[1:])
                        if supervised == 0:
                            report["zero_target_records"] += 1
                            error = "no response token survives causal-label shifting"
                        else:
                            rows.append({
                                "input_ids": full_ids,
                                "attention_mask": [1] * len(full_ids),
                                "labels": labels,
                            })
                            report["accepted_records"] += 1
                            report["total_tokens"] += len(full_ids)
                            report["supervised_tokens"] += supervised
        if error is not None:
            report["rejected_records"] += 1
            report["errors"].append(f"record {index}: {error}")
    if not report["input_records"]:
        report["errors"].append("dataset must contain at least one record")
    if report["errors"]:
        raise SFTPreparationError(report)
    return rows, report


def _admit_inputs(
    train_path: Path, dev_path: Path, allowed_licenses: set[str], evidence_level: str
) -> tuple[dict[str, list[dict]], dict]:
    if train_path.resolve() == dev_path.resolve():
        raise ValueError("train and dev must be different files")
    audit = audit_dataset([train_path, dev_path], allowed_licenses)
    if not audit["ok"]:
        raise ValueError("SFT data admission failed: " + "; ".join(audit["errors"]))
    partitions = {}
    for split, path, file_entry in zip(("train", "dev"), (train_path, dev_path), audit["files"]):
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != file_entry["sha256"]:
            raise ValueError(f"{split} input changed during admission")
        # Split only JSONL byte delimiters. str.splitlines() would incorrectly
        # split a legal U+2028 character contained in a JSON string.
        records = [json.loads(line) for line in payload.split(b"\n") if line]
        if not records:
            raise ValueError(f"{split} partition must not be empty")
        for index, record in enumerate(records, 1):
            if record["split"] != split:
                raise ValueError(f"{split} input record {index} must have split={split}; test data is forbidden")
            if evidence_level != "software_fixture" and record.get("fixture", False):
                raise ValueError(f"{split} input record {index}: fixtures require software_fixture evidence")
            if _FORBIDDEN_FIELDS.intersection(record):
                raise ValueError(f"{split} input record {index}: verifier/test fields must be stripped before SFT")
        partitions[split] = records
    return partitions, audit


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _environment_versions() -> dict[str, str]:
    versions = {}
    for package in ("torch", "transformers", "trl", "peft", "datasets", "accelerate"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"missing optional training dependency: {package}") from exc
    for package, expected in _API_VERSIONS.items():
        if versions[package] != expected:
            raise RuntimeError(f"SFT API baseline requires {package}=={expected}, got {versions[package]}")
    return versions


def run_sft(
    config: dict,
    train_path: str | Path,
    dev_path: str | Path,
    output_dir: str | Path,
    *,
    model: Any = None,
    tokenizer: Any = None,
    evidence_level: str = "real_data_sft",
    fixture_base_path: str | Path | None = None,
    repair_export_path: str | Path | None = None,
    repair_run_path: str | Path | None = None,
    repair_admission_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run real TRL SFT and save an auditable result in a new directory.

    There is intentionally no test-path argument.  Injected models/tokenizers
    are reserved for software-fixture integration tests.  A successful result
    proves the recorded gradient/checkpoint work, not model quality.  Errors
    after directory creation leave an atomic ``sft_result.json`` failed record
    and are re-raised; existing output directories are never overwritten.
    """
    errors = validate_sft_config(config)
    if errors:
        raise ValueError("invalid SFT configuration: " + "; ".join(errors))
    if not isinstance(evidence_level, str) or evidence_level not in _EVIDENCE_LEVELS:
        raise ValueError("unsupported evidence_level")
    variant = config.get("sft_variant", "admitted_single_turn")
    repair = variant == "repair_final_assistant"
    if repair and (repair_export_path is None or repair_run_path is None):
        raise ValueError("repair SFT requires both the export manifest and its source repair run")
    if not repair and any(path is not None for path in (repair_export_path, repair_run_path, repair_admission_path)):
        raise ValueError("repair inputs require the explicit repair_final_assistant SFT variant")
    injected = model is not None or tokenizer is not None
    if injected and (evidence_level != "software_fixture" or model is None or tokenizer is None):
        raise ValueError("model and tokenizer injection together requires software_fixture evidence")
    if fixture_base_path is not None and (not injected or evidence_level != "software_fixture"):
        raise ValueError("a local fixture base requires explicit injected software_fixture evidence")
    fixture_base = None
    if fixture_base_path is not None:
        from .reload import artifact_inventory
        fixture_path = Path(fixture_base_path)
        files = artifact_inventory(fixture_path)
        if not {"config.json", "model.safetensors"}.issubset(files):
            raise ValueError("the fixture base must contain saved config and safetensors weights")
        fixture_base = {"path": str(fixture_path.resolve()), "files": files,
                        "sha256": canonical_sha256(files)}
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError("SFT output directory must not already exist")
    repair_rows, repair_lineage, repair_plan = None, None, None
    if repair:
        from .repair_training import inspect_repair_training_inputs
        repair_rows, partitions, audit, repair_lineage, repair_plan = inspect_repair_training_inputs(
            Path(repair_export_path), Path(repair_run_path), Path(train_path), Path(dev_path),
            allowed_licenses=set(config["allowed_data_licenses"]), evidence_level=evidence_level,
            admission_path=Path(repair_admission_path) if repair_admission_path is not None else None,
        )
    else:
        partitions, audit = _admit_inputs(
            Path(train_path), Path(dev_path), set(config["allowed_data_licenses"]), evidence_level,
        )
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "evidence_level": evidence_level,
        "sft_variant": variant,
        "train_objective": variant,
        "dev_objective": "admitted_single_turn_teacher_forced",
        "model_quality_evaluated": False,
        "training_executed": False,
        "gpu_validated": False,
        "gpu_compatibility_verified": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "config_sha256": canonical_sha256(config),
        "data_audit": audit,
        "admitted_ids": {split: [r["id"] for r in rows] for split, rows in partitions.items()},
        "consumed_ids": {"train": [], "dev": []},
        "test_data_consumed": False,
        "model": {**config["model"], "injected_fixture": injected},
    }
    if repair:
        result["repair_sft"] = repair_lineage
        result["admitted_task_ids"] = {split: [r["id"] for r in rows] for split, rows in partitions.items()}
        result["admitted_ids"]["train"] = [row["episode_id"] for row in repair_rows]
    if fixture_base is not None:
        result["fixture_base"] = fixture_base
    run_started = time.perf_counter()
    forward_counts = {
        split: {"batches": 0, "examples": 0, "input_tokens": 0, "supervised_tokens": 0}
        for split in ("train", "dev")
    }
    exposures = {split: Counter() for split in ("train", "dev")}
    timings: dict[str, float] = {}

    def capture_cost() -> None:
        result["consumed_ids"] = {split: list(counts) for split, counts in exposures.items()}
        result["cost"] = {
            "scope": "successful loss forwards; optimizer training wall time includes trainer checkpoint/logging overhead",
            "forwards": {split: {name: int(value) for name, value in counts.items()}
                         for split, counts in forward_counts.items()},
            "example_exposures": {split: dict(counts) for split, counts in exposures.items()},
            "wall_seconds": {**timings, "total": time.perf_counter() - run_started},
            "gpu_memory": {"measured": False, "peak_allocated_bytes": None,
                           "peak_reserved_bytes": None},
        }

    _atomic_json(output / "sft_result.json", result)
    try:
        if repair:
            from .repair_training import freeze_repair_training_inputs
            freeze_repair_training_inputs(output, repair_plan)
        # Optional Hub kernels are a separate code-loading path in the pinned
        # Transformers release; trust_remote_code alone does not disable them.
        os.environ["USE_HUB_KERNELS"] = "NO"
        result["environment_versions"] = _environment_versions()
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
        from trl import SFTConfig, SFTTrainer

        sft = config["sft"]
        if os.environ.get("WORLD_SIZE", "1") != "1":
            raise RuntimeError("this SFT adapter currently supports a single training process")
        if sft["device"] == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            if sft["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("bfloat16 requested but unsupported on the selected CUDA device")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        set_seed(sft["seed"])
        dtype = torch.float32 if sft["dtype"] == "float32" else torch.bfloat16
        loading_started = time.perf_counter()
        if not injected:
            # This selects the language-only Qwen3.5 backbone. Passing a checkpoint
            # string to TRL would instead follow its conditional-generation architecture.
            model = AutoModelForCausalLM.from_pretrained(
                config["model"]["id"], revision=config["model"]["revision"],
                trust_remote_code=False, dtype=dtype, use_safetensors=True,
                use_kernels=False, attn_implementation="sdpa",
            )
            tokenizer = AutoTokenizer.from_pretrained(
                config["model"]["id"], revision=config["model"]["revision"],
                trust_remote_code=False,
            )
        # Injection may predate this process policy. Require the fixture to
        # have been loaded with kernels disabled too; never merely relabel an
        # already kernelized model as the built-in implementation.
        if model.use_kernels:
            raise RuntimeError("load the offline fixture with use_kernels=False before injection")
        model.set_attn_implementation("sdpa")
        if model.use_kernels or model.config._attn_implementation != "sdpa":
            raise RuntimeError("training runtime differs from the frozen SDPA/no-Hub-kernels profile")
        timings["model_and_tokenizer_loading"] = time.perf_counter() - loading_started
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("tokenizer needs an existing pad token or EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        template = tokenizer.get_chat_template()
        if not isinstance(template, str) or not template:
            raise ValueError("a nonempty tokenizer chat template is required")
        result["chat_template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
        result["model"].update({
            "class": type(model).__name__,
            "model_type": getattr(model.config, "model_type", None),
            "loading_api": "injected_offline_fixture" if injected else "AutoModelForCausalLM",
            "text_only": True,
            "hub_kernels": False,
            "attention_implementation": getattr(model.config, "_attn_implementation", None),
        })
        prepared = {}
        result["row_preparation"] = {}
        for split, records in partitions.items():
            if repair and split == "train":
                from .repair_sft import prepare_repair_sft_rows
                rows, report = prepare_repair_sft_rows(repair_rows, tokenizer, sft["max_length"])
                for row, record in zip(rows, repair_rows, strict=True):
                    row.update(_posttrainlab_id=record["episode_id"], episode_id=record["episode_id"],
                               task_id=record["task_id"], source_episode_sha256=record["source_episode_sha256"])
            else:
                rows, report = prepare_sft_rows(records, tokenizer, sft["max_length"])
                for row, record in zip(rows, records, strict=True):
                    row["_posttrainlab_id"] = record["id"]
            prepared[split] = Dataset.from_list(rows)
            result["row_preparation"][split] = report

        def collate(features: list[dict]) -> dict[str, Any]:
            width = max(len(row["input_ids"]) for row in features)
            # Padding is position-based: an EOS used as PAD remains supervised
            # when it belongs to the response rather than to the padded suffix.
            batch = {
                key: torch.tensor([
                    row[key] + [fill] * (width - len(row[key])) for row in features
                ], dtype=torch.long)
                for key, fill in (("input_ids", tokenizer.pad_token_id),
                                  ("attention_mask", 0), ("labels", -100))
            }
            batch["_posttrainlab_ids"] = [row["_posttrainlab_id"] for row in features]
            return batch

        peft_config = None
        matched_modules: dict[str, list[str]] = {}
        if sft["lora"]["enabled"]:
            lora = sft["lora"]
            module_names = [name for name, _ in model.named_modules()]
            matched_modules = {
                target: [name for name in module_names if name == target or name.endswith("." + target)]
                for target in lora["target_modules"]
            }
            missing = [target for target, names in matched_modules.items() if not names]
            if missing:
                raise ValueError("LoRA target modules do not exist in this model: " + ", ".join(missing))
            peft_config = LoraConfig(
                r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                target_modules=lora["target_modules"], bias="none", task_type="CAUSAL_LM",
            )
        model.config.use_cache = False

        class GradientEvidence(TrainerCallback):
            def __init__(self) -> None:
                self.steps: list[dict[str, float | int]] = []

            def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
                norms = [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
                if not norms:
                    raise RuntimeError("optimizer step has no gradients")
                norm = torch.stack(norms).norm().item()
                if not math.isfinite(norm):
                    raise RuntimeError("optimizer step has nonfinite gradients")
                self.steps.append({"optimizer_step": state.global_step + 1, "gradient_l2_norm": norm})

        gradients = GradientEvidence()

        class MeasuredSFTTrainer(SFTTrainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                batch_ids = inputs.pop("_posttrainlab_ids")
                split = "train" if model.training else "dev"
                attention = inputs["attention_mask"]
                labels = inputs["labels"]
                outcome = super().compute_loss(
                    model, inputs, return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
                counts = forward_counts[split]
                counts["batches"] += 1
                counts["examples"] += len(batch_ids)
                # Retain scalar tensors until reporting to avoid per-batch GPU
                # synchronization merely for instrumentation.
                counts["input_tokens"] += attention.detach().sum()
                counts["supervised_tokens"] += (labels[..., 1:] != -100).detach().sum()
                exposures[split].update(batch_ids)
                return outcome

        trainer = MeasuredSFTTrainer(
            model=model,
            args=SFTConfig(
                output_dir=str(output),
                max_steps=sft["max_steps"],
                per_device_train_batch_size=sft["batch_size"],
                per_device_eval_batch_size=sft["batch_size"],
                gradient_accumulation_steps=sft["gradient_accumulation_steps"],
                learning_rate=sft["learning_rate"], seed=sft["seed"], data_seed=sft["seed"],
                max_length=sft["max_length"], packing=False, padding_free=False,
                dataset_kwargs={"skip_prepare_dataset": True},
                completion_only_loss=False, assistant_only_loss=False,
                remove_unused_columns=False, label_names=["labels"],
                use_cpu=sft["device"] == "cpu", bf16=sft["dtype"] == "bfloat16", fp16=False,
                activation_checkpointing=sft["device"] == "cuda",
                activation_checkpointing_kwargs={"use_reentrant": False},
                optim="adamw_torch", report_to="none", disable_tqdm=True,
                save_strategy="steps", save_steps=sft["max_steps"], save_total_limit=1,
                save_only_model=False, eval_strategy="no", logging_strategy="steps",
                logging_steps=1, dataloader_num_workers=0,
            ),
            train_dataset=prepared["train"], eval_dataset=prepared["dev"],
            processing_class=tokenizer, data_collator=collate, peft_config=peft_config,
            callbacks=[gradients],
        )
        parameters = {name: p for name, p in trainer.model.named_parameters() if p.requires_grad}
        if not parameters:
            raise RuntimeError("model has no trainable parameters")

        def fingerprint(parameter: Any) -> str:
            raw = parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            return hashlib.sha256(raw).hexdigest()

        before = {name: fingerprint(p) for name, p in parameters.items()}
        result["trainable_parameters"] = {
            "count": sum(p.numel() for p in parameters.values()),
            "total_parameter_count": sum(p.numel() for p in trainer.model.parameters()),
            "tensor_names": list(parameters),
            "matched_lora_modules": matched_modules,
        }
        result["training_executed"] = True
        if sft["device"] == "cuda":
            torch.cuda.synchronize()
        training_started = time.perf_counter()
        outcome = trainer.train()
        if sft["device"] == "cuda":
            torch.cuda.synchronize()
        timings["optimizer_training"] = time.perf_counter() - training_started
        result["global_step"] = int(trainer.state.global_step)
        if result["global_step"] != sft["max_steps"]:
            raise RuntimeError("training stopped before the requested optimizer-step budget")
        if not gradients.steps or not any(step["gradient_l2_norm"] > 0 for step in gradients.steps):
            raise RuntimeError("training produced no nonzero gradient")
        if any(not torch.isfinite(parameter).all().item() for parameter in parameters.values()):
            raise RuntimeError("training produced nonfinite parameters")
        final_parameters = {name: fingerprint(p) for name, p in parameters.items()}
        result["trainable_parameters"]["before_sha256"] = before
        result["trainable_parameters"]["after_sha256"] = final_parameters
        changed = [name for name in parameters if before[name] != final_parameters[name]]
        if not changed:
            raise RuntimeError("training changed no trainable parameter")
        evaluation_started = time.perf_counter()
        dev_metrics = trainer.evaluate()
        if sft["device"] == "cuda":
            torch.cuda.synchronize()
        timings["dev_evaluation"] = time.perf_counter() - evaluation_started
        metrics = {"train": outcome.metrics, "dev": dev_metrics}
        for split_metrics in metrics.values():
            for value in split_metrics.values():
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    raise RuntimeError("training/evaluation produced a nonfinite metric")
        # A fresh process can now compare against the actual final training
        # model. Capture BEFORE saving; reloading twice would only prove that
        # the same persisted error can be loaded twice.
        from .reload import bind_reload_probe, capture_reload_probe
        probe_started = time.perf_counter()
        probe = capture_reload_probe(
            trainer.model, prepared["train"], output,
            consumed_train_ids=exposures["train"], config=config,
            chat_template_sha256=result["chat_template_sha256"],
            evidence_level=evidence_level, trainable_parameter_sha256=final_parameters,
        )
        if sft["device"] == "cuda":
            torch.cuda.synchronize()
        timings["reload_probe_capture"] = time.perf_counter() - probe_started
        model_output = output / "model"
        trainer.save_model(str(model_output))
        tokenizer.save_pretrained(str(model_output))
        trainer.save_state()
        checkpoint = output / f"checkpoint-{result['global_step']}"
        required_checkpoint_files = ("optimizer.pt", "scheduler.pt", "trainer_state.json")
        if not all((checkpoint / name).is_file() for name in required_checkpoint_files):
            raise RuntimeError("final optimizer checkpoint is incomplete")
        artifact_files = sorted(path for path in model_output.rglob("*") if path.is_file())
        if not artifact_files or any(path.is_symlink() for path in model_output.rglob("*")):
            raise RuntimeError("saved model artifacts must be nonempty regular files without symlinks")
        result["model_artifact_sha256"] = {
            path.relative_to(model_output).as_posix(): file_sha256(path) for path in artifact_files
        }
        result["model_artifact_identity"] = canonical_sha256(result["model_artifact_sha256"])
        result["reload_probe"] = bind_reload_probe(probe, result["model_artifact_identity"])
        if fixture_base is not None:
            from .reload import artifact_inventory
            if artifact_inventory(Path(fixture_base["path"])) != fixture_base["files"]:
                raise RuntimeError("original software fixture base changed during training")
        capture_cost()
        if repair:
            from .repair_training import validate_repair_training_lineage
            from .training_run import _input_changes
            changes = _input_changes({path: digest for path, (_, digest) in repair_plan.items()})
            if changes:
                raise RuntimeError("; ".join(changes))
            validate_repair_training_lineage(output, result)
        if sft["device"] == "cuda":
            device = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(device)
            result["cost"]["gpu_memory"] = {
                "measured": True, "device_index": device, "device_name": props.name,
                "device_total_bytes": props.total_memory,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "scope": "since CUDA preflight through training, dev evaluation, probe capture and save",
            }
        result.update({
            "status": "completed", "metrics": metrics,
            "gpu_validated": sft["device"] == "cuda",
            "gpu_compatibility_verified": sft["device"] == "cuda",
            "validation": {
                "gradient_steps": gradients.steps,
                "finite_nonzero_gradient_observed": True,
                "trainable_parameters_finite": True,
                "changed_parameter_tensor_count": len(changed),
                "changed_parameter_names": changed,
                "optimizer_checkpoint_present": True,
                "pre_save_reload_probe_captured": True,
                "checkpoint_reload_verified": False,
            },
            "artifacts": {"model": str(model_output), "checkpoint": str(checkpoint)},
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })
        _atomic_json(output / "sft_result.json", result)
        return result
    except BaseException as exc:
        try:
            capture_cost()
        except Exception:
            result["cost_capture_failed"] = True
        result.update({
            "status": "failed", "finished_at": datetime.now(timezone.utc).isoformat(),
            "error": {"type": type(exc).__name__, "message": str(exc)},
        })
        from .repair_sft import RepairSFTPreparationError
        if isinstance(exc, (SFTPreparationError, RepairSFTPreparationError)):
            result["preparation_failure"] = exc.report
        _atomic_json(output / "sft_result.json", result)
        raise
