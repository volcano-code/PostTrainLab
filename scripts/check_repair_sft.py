#!/usr/bin/env python3
"""Train, save, independently reload, and generate with a real repair-SFT adapter.

Run after ``check_code_repair.py``. The complete admitted MBPP train partition
supplies 119 reference-driven repair examples; the original 42 dev examples
provide a single-turn teacher-forced loss. The reference policy and the small
random Qwen2 are explicit software fixtures. No score in this script measures
pretrained Qwen3.5 quality, autonomous repair success, or CUDA compatibility.

Example::

    python scripts/check_repair_sft.py \
      --repair-run outputs/code-repair/train_reference_run/repair_run.json \
      --export outputs/code-repair/train_reference_export/repair_sft_manifest.json \
      --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
      --output-dir outputs/repair-sft-cpu
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
from pathlib import Path


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-run", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[variable] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["USE_HUB_KERNELS"] = "NO"
    report = {
        "schema_version": 1, "kind": "repair_sft_cpu_acceptance", "ok": False,
        "status": "running", "fixture": True, "evidence_level": "software_fixture",
        "sft_variant": "repair_final_assistant", "training_executed": False,
        "train_objective": "repair_final_assistant",
        "dev_objective": "admitted_single_turn_teacher_forced",
        "model_quality_evaluated": False, "pretrained_qwen35_validated": False,
        "gpu_compatibility_verified": False, "online_rl_training_executed": False,
        "rl_training_ready": False, "behavior_logprobs_available": False,
        "test_contents_opened": False, "checks": [], "errors": [],
        "scope": (
            "Full train-reference repair admission and final-target masks, two actual CPU LoRA "
            "optimizer steps, single-turn dev loss, saved adapter/tokenizer/optimizer state, "
            "fresh-process numerical reload, and saved-policy generation with synthetic feedback."
        ),
    }

    def verify(name: str, passed: bool, **details) -> None:
        report["checks"].append({"name": name, "passed": bool(passed), **details})
        print(f"{name}: {'PASS' if passed else 'FAIL'}", flush=True)
        if not passed:
            raise RuntimeError(f"repair SFT acceptance failed: {name}")

    policy = None
    try:
        import torch
        from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

        from posttrainlab.cli import code_checkout
        from posttrainlab.code_eval import _jsonl
        from posttrainlab.provenance import canonical_sha256, file_sha256
        from posttrainlab.reload import artifact_inventory, bind_reload_probe, verify_fixture_sft_reload
        from posttrainlab.repair import load_repair_run
        from posttrainlab.repair_policy import load_fixture_repair_policy
        from posttrainlab.repair_sft import (
            load_repair_sft, prepare_repair_sft_rows, repair_sft_input_files,
        )
        from posttrainlab.sft import prepare_sft_rows, run_sft
        from posttrainlab.training_run import _admitted_splits, _input_changes, _read_hashed
        from smoke_repair_policy import build_fixture_policy

        torch.set_num_threads(2)
        revision, dirty = code_checkout()
        report.update(code_revision=revision, code_dirty=dirty)
        admission_path = args.admission.resolve()
        export_path, run_path = args.export.resolve(), args.repair_run.resolve()
        admission, admission_hash = _read_hashed(admission_path)
        selected = _admitted_splits(admission, admission_path.parent)
        train, train_hash = _jsonl(selected["train"]["path"], selected["train"]["sha256"])
        dev, dev_hash = _jsonl(selected["dev"]["path"], selected["dev"]["sha256"])
        export, examples = load_repair_sft(export_path, run_path, allow_fixture=True)
        run, episodes = load_repair_run(run_path, allow_fixture=True)
        tracked = {
            admission_path: admission_hash,
            selected["train"]["path"]: train_hash,
            selected["dev"]["path"]: dev_hash,
            **repair_sft_input_files(export_path, run_path),
        }
        verify("complete_frozen_train_and_dev_admission", (
            len(train) == len(examples) == len(episodes) == 119 and len(dev) == 42
            and selected["test"]["records"] == 257
            and [row["task_id"] for row in examples] == [row["id"] for row in train]
            and not ({row["id"] for row in train} & {row["id"] for row in dev})
        ), train_examples=len(examples), dev_examples=len(dev), test_contents_opened=False)
        verify("reference_trajectories_remain_software_fixtures", (
            export["fixture"] is True and run["fixture"] is True
            and run["policy_identity"]["kind"] == "scripted_fixture"
            and all(row["fixture"] is True and row["episode_weight"] == 1
                    and row["target_turn"] == 1 and len(row["messages"]) == 5 for row in examples)
        ))
        report["source"] = {
            "admission_id": admission["manifest_id"], "admission_sha256": admission_hash,
            "repair_run_id": run["run_id"], "repair_run_sha256": file_sha256(run_path),
            "repair_export_id": export["export_id"], "repair_export_sha256": file_sha256(export_path),
            "source_policy_kind": run["policy_identity"]["kind"],
            "source_episode_count": len(episodes), "selected_episode_count": len(examples),
            "selected_task_count": len({row["task_id"] for row in examples}),
        }

        # A fixed generous cap still rejects every overlength row; it never
        # selects or truncates the complete 119-example training partition.
        maximum = 16384
        fixture_policy, generation_path = build_fixture_policy(
            output / "tiny_model", max_new_tokens=8, max_prompt_tokens=maximum,
        )
        fixture_policy.verify_unchanged()
        fixture_policy.close()
        fixture_base = output / "tiny_model" / "fixture_base"
        model = AutoModelForCausalLM.from_pretrained(
            str(fixture_base), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, use_kernels=False, attn_implementation="sdpa",
        )
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(fixture_base), local_files_only=True)
        prepared, preparation = prepare_repair_sft_rows(examples, tokenizer, maximum)
        dev_prepared, dev_preparation = prepare_sft_rows(dev, tokenizer, maximum)
        token_audit = []
        template_options = {
            "tokenize": True, "enable_thinking": False, "truncation": False, "return_dict": False,
        }
        for example, row in zip(examples, prepared, strict=True):
            prefix = tokenizer.apply_chat_template(
                example["messages"][:-1], add_generation_prompt=True, **template_options,
            )
            whole = tokenizer.apply_chat_template(
                example["messages"], add_generation_prompt=False, **template_options,
            )
            if (row["input_ids"] != whole or whole[:len(prefix)] != prefix
                    or row["labels"][:len(prefix)] != [-100] * len(prefix)
                    or row["labels"][len(prefix):] != whole[len(prefix):]
                    or len(whole) <= len(prefix) or row["labels"][-1] != tokenizer.eos_token_id):
                raise RuntimeError("actual chat-template labels do not isolate the final assistant target")
            token_audit.append({
                "episode_id": example["episode_id"], "task_id": example["task_id"],
                "target_turn": example["target_turn"], "episode_weight": example["episode_weight"],
                "sequence_tokens": len(whole), "masked_context_tokens": len(prefix),
                "supervised_tokens": sum(label != -100 for label in row["labels"][1:]),
                "source_sequence_sha256": canonical_sha256(whole),
                "source_labels_sha256": canonical_sha256(row["labels"]),
            })
        _write_json(output / "token_supervision_audit.json", {
            "schema_version": 1, "kind": "repair_sft_actual_token_mask_audit", "ok": True,
            "fixture": True, "evidence_level": "software_fixture", "model_quality_evaluated": False,
            "train": preparation, "dev": dev_preparation, "records": token_audit,
        })
        verify("all_119_final_targets_mask_prior_answers_and_feedback", (
            len(token_audit) == 119 and preparation["accepted_records"] == 119
            and preparation["rejected_records"] == 0
            and preparation["token_supervision_verified"] is True
        ), total_tokens=preparation["total_tokens"],
            masked_context_tokens=preparation["masked_context_tokens"],
            supervised_tokens=preparation["supervised_tokens"],
            max_observed_length=preparation["max_observed_length"])

        generation_config, _ = _read_hashed(generation_path)
        profile = {
            "schema_version": 1, "sft_variant": "repair_final_assistant",
            "model": copy.deepcopy(generation_config["model"]),
            "allowed_data_licenses": ["CC-BY-4.0"],
            "sft": {
                "max_length": maximum, "max_steps": 2, "batch_size": 1,
                "gradient_accumulation_steps": 1, "learning_rate": 0.005,
                "seed": 17, "device": "cpu", "dtype": "float32",
                "lora": {"enabled": True, "r": 4, "alpha": 8, "dropout": 0.0,
                         "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
            },
        }
        _write_json(output / "training_config.json", profile)
        trained = run_sft(
            profile, selected["train"]["path"], selected["dev"]["path"], output / "training",
            model=model, tokenizer=tokenizer, evidence_level="software_fixture",
            fixture_base_path=fixture_base, repair_export_path=export_path,
            repair_run_path=run_path, repair_admission_path=admission_path,
        )
        report["training_executed"] = trained["training_executed"]
        verify("two_actual_optimizer_steps_with_nonzero_gradients", (
            trained["status"] == "completed" and trained["global_step"] == 2
            and trained["validation"]["finite_nonzero_gradient_observed"] is True
            and trained["validation"]["trainable_parameters_finite"] is True
            and trained["validation"]["changed_parameter_tensor_count"] > 0
            and len(trained["validation"]["gradient_steps"]) == 2
            and all(math.isfinite(step["gradient_l2_norm"]) and step["gradient_l2_norm"] > 0
                    for step in trained["validation"]["gradient_steps"])
        ), changed_parameter_tensor_count=trained["validation"]["changed_parameter_tensor_count"])
        verify("training_and_dev_objectives_stay_distinct", (
            trained["sft_variant"] == "repair_final_assistant"
            and trained["train_objective"] == "repair_final_assistant"
            and trained["dev_objective"] == "admitted_single_turn_teacher_forced"
            and trained["admitted_ids"]["train"] == [row["episode_id"] for row in examples]
            and trained["admitted_ids"]["dev"] == [row["id"] for row in dev]
            and trained["admitted_task_ids"]["train"] == [row["id"] for row in train]
            and trained["test_data_consumed"] is False
            and trained["model_quality_evaluated"] is False
        ))
        prepared_by_id = {
            "train": dict(zip((row["episode_id"] for row in examples), prepared, strict=True)),
            "dev": dict(zip((row["id"] for row in dev), dev_prepared, strict=True)),
        }
        for split in ("train", "dev"):
            exposures = trained["cost"]["example_exposures"][split]
            rows_by_id = prepared_by_id[split]
            expected = {
                "examples": sum(exposures.values()),
                "input_tokens": sum(len(rows_by_id[key]["input_ids"]) * count
                                    for key, count in exposures.items()),
                "supervised_tokens": sum(sum(token != -100 for token in rows_by_id[key]["labels"][1:]) * count
                                         for key, count in exposures.items()),
            }
            verify(f"{split}_measured_exposures_match_actual_tokens", (
                set(exposures) == set(trained["consumed_ids"][split])
                and all(type(count) is int and count > 0 for count in exposures.values())
                and all(trained["cost"]["forwards"][split][field] == value for field, value in expected.items())
                and expected["examples"] == (2 if split == "train" else 42)
                and (split == "train" or set(exposures) == set(rows_by_id))
            ), **expected, unique_consumed_examples=len(exposures))
        verify("cpu_fixture_does_not_claim_cuda_validation", (
            trained["gpu_validated"] is False and trained["gpu_compatibility_verified"] is False
            and trained["cost"]["gpu_memory"]["measured"] is False
        ))
        checkpoint = Path(trained["artifacts"]["checkpoint"])
        optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
        moments = [state["exp_avg"] for state in optimizer.get("state", {}).values() if "exp_avg" in state]
        verify("saved_optimizer_contains_updated_finite_adam_moments", (
            bool(moments) and all(torch.isfinite(moment).all().item() for moment in moments)
            and any(torch.count_nonzero(moment).item() > 0 for moment in moments)
            and (checkpoint / "scheduler.pt").is_file() and (checkpoint / "trainer_state.json").is_file()
        ), moment_tensors=len(moments))
        model_root = output / "training" / "model"
        verify("saved_adapter_file_inventory_matches_training", (
            artifact_inventory(model_root) == trained["model_artifact_sha256"]
            and canonical_sha256(trained["model_artifact_sha256"]) == trained["model_artifact_identity"]
        ))
        saved_tokenizer = PreTrainedTokenizerFast.from_pretrained(str(model_root), local_files_only=True)
        saved_rows, _ = prepare_repair_sft_rows(examples, saved_tokenizer, maximum)
        verify("saved_tokenizer_reconstructs_every_repair_sequence_and_label", saved_rows == prepared)

        result_path = output / "training" / "sft_result.json"
        reload_path = output / "reload_verification.json"
        reload_report = verify_fixture_sft_reload(
            result_path, fixture_base, reload_path, evidence_level="software_fixture",
        )
        verify("fresh_process_restores_final_adapter_bytes_and_logits", (
            reload_report["ok"] is True and reload_report["numerical_match"] is True
            and reload_report["trainable_parameter_bytes_match"] is True
            and reload_report["independent_process"] is True
            and reload_report["capture_process_id"] == os.getpid()
            and reload_report["verification_process_id"] != os.getpid()
            and reload_report["sft_variant"] == "repair_final_assistant"
            and reload_report["repair_token_reconstruction_verified"] is True
        ), max_absolute_error=reload_report.get("max_absolute_error"),
            errors=reload_report.get("errors", []))

        # Rebind every ordinary variant/config/hash field in an isolated copy.
        # The retained repair lineage must still block a downgrade to single-
        # turn SFT; a mere stale-file-digest rejection would not test this risk.
        negative_root = output / "negative_variant_training"
        shutil.copytree(output / "training", negative_root)
        negative_result, _ = _read_hashed(negative_root / "sft_result.json")
        negative_metadata_path = negative_root / "reload_probe" / "inputs.json"
        negative_metadata, _ = _read_hashed(negative_metadata_path)
        negative_result["sft_variant"] = "admitted_single_turn"
        negative_result["config"]["sft_variant"] = "admitted_single_turn"
        negative_result["config_sha256"] = canonical_sha256(negative_result["config"])
        negative_metadata.update(
            sft_variant="admitted_single_turn", config_sha256=negative_result["config_sha256"],
        )
        _write_json(negative_metadata_path, negative_metadata)
        descriptor = {key: value for key, value in negative_result["reload_probe"].items()
                      if key not in {"binding_sha256", "model_artifact_identity"}}
        descriptor.update(sft_variant="admitted_single_turn", config_sha256=negative_result["config_sha256"])
        descriptor["files"] = artifact_inventory(negative_root / "reload_probe")
        descriptor["files_sha256"] = canonical_sha256(descriptor["files"])
        negative_result["reload_probe"] = bind_reload_probe(descriptor, negative_result["model_artifact_identity"])
        _write_json(negative_root / "sft_result.json", negative_result)
        negative_report = verify_fixture_sft_reload(
            negative_root / "sft_result.json", fixture_base,
            output / "negative_reload_verification.json", evidence_level="software_fixture",
        )
        verify("rehash_cannot_disguise_repair_artifact_as_single_turn", (
            negative_report["ok"] is False and negative_report["status"] == "validation_failed"
            and any("repair" in error.lower() or "variant" in error.lower() or "lineage" in error.lower()
                    for error in negative_report.get("errors", []))
        ), rejection_errors=negative_report.get("errors", []))

        policy = load_fixture_repair_policy(
            generation_path, fixture_base, trained_path=result_path, reload_path=reload_path, method="sft",
        )
        verify("repair_policy_loads_the_saved_verified_sft_adapter", (
            policy.identity["training_stage"] == "sft"
            and policy.identity["adapter"]["sha256"] == trained["model_artifact_identity"]
            and policy.identity["adapter"]["sft_variant"] == "repair_final_assistant"
            and policy.identity["fixture"] is True
        ))
        messages = copy.deepcopy(examples[0]["messages"][:2])
        first = policy.generate(messages, max_new_tokens=8, max_prompt_tokens=maximum)
        feedback = (
            "Public test feedback (synthetic integration fixture; no Docker execution): "
            '{"status":"assertion_failed","tests_passed":0,"tests_total":1}'
        )
        messages.extend([{"role": "assistant", "content": first["completion"]},
                         {"role": "user", "content": feedback}])
        second = policy.generate(messages, max_new_tokens=8, max_prompt_tokens=maximum)
        unchanged = policy.verify_unchanged()
        verify("saved_policy_generates_twice_and_consumes_expanded_history", (
            first["model_generate_calls"] == second["model_generate_calls"] == 1
            and second["prompt_tokens"] > first["prompt_tokens"]
            and all(action["prompt_tokens"] == len(action["prompt_token_ids"])
                    and action["completion_tokens"] == len(action["completion_token_ids"])
                    and 0 <= action["completion_tokens"] <= 8
                    and action["behavior_logprobs"] is None
                    and action["rl_training_ready"] is False for action in (first, second))
            and unchanged["ok"] is True
        ), prompt_tokens=[first["prompt_tokens"], second["prompt_tokens"]],
            completion_tokens=[first["completion_tokens"], second["completion_tokens"]])
        _write_json(output / "saved_policy_generation.json", {
            "schema_version": 1, "kind": "repair_sft_saved_policy_generation", "ok": True,
            "fixture": True, "evidence_level": "software_fixture",
            "model_quality_evaluated": False, "autonomous_repair_success_evaluated": False,
            "feedback_source": "explicit_synthetic_message_no_docker_in_this_stage",
            "public_docker_calls": 0, "final_grader_calls": 0, "model_generate_calls": 2,
            "policy": policy.identity, "initial_messages": examples[0]["messages"][:2],
            "synthetic_feedback": feedback, "actions": [first, second],
            "input_integrity": unchanged, "rl_training_ready": False,
        })
        policy.close()
        policy = None
        verify("all_original_training_inputs_unchanged", not _input_changes(tracked))
        report.update({
            "ok": True, "status": "passed", "training_executed": True,
            "global_step": trained["global_step"], "environment_versions": trained["environment_versions"],
            "admitted_train_examples": len(examples), "admitted_dev_examples": len(dev),
            "optimizer_exposures": trained["cost"]["example_exposures"]["train"],
            "cost": trained["cost"], "metrics": trained["metrics"],
            "dev_loss_interpretation": "Single-turn teacher-forced loss; not multi-turn repair quality.",
            "changed_parameter_tensor_count": trained["validation"]["changed_parameter_tensor_count"],
            "gradient_steps": trained["validation"]["gradient_steps"],
            "trainable_parameter_bytes_match": reload_report["trainable_parameter_bytes_match"],
            "reload_max_absolute_error": reload_report["max_absolute_error"],
            "reload_tolerances": reload_report["tolerances"],
            "independent_process_reload_verified": True,
            "saved_model_artifact_identity": trained["model_artifact_identity"],
            "rehash_variant_downgrade_rejected": True, "saved_policy_model_generate_calls": 2,
            "saved_policy_prompt_tokens": [first["prompt_tokens"], second["prompt_tokens"]],
            "saved_policy_completion_tokens": [first["completion_tokens"], second["completion_tokens"]],
            "generation_feedback_source": "synthetic_no_docker", "generation_repair_success": None,
            "artifacts": {
                "training": "training/sft_result.json", "reload": "reload_verification.json",
                "negative_reload": "negative_reload_verification.json",
                "token_masks": "token_supervision_audit.json", "generation": "saved_policy_generation.json",
            },
        })
    except Exception as exc:
        report.update(ok=False, status="failed", errors=[f"{type(exc).__name__}: {exc}"])
        failure_path = output / "training" / "sft_result.json"
        if failure_path.is_file():
            try:
                report["training_executed"] = json.loads(failure_path.read_text(encoding="utf-8")).get("training_executed")
            except (OSError, ValueError):
                report["training_executed"] = None
        raise
    finally:
        if policy is not None:
            policy.close()
        _write_json(output / "smoke_result.json", report)
    print(json.dumps({
        "ok": report["ok"], "checks": len(report["checks"]), "global_step": report["global_step"],
        "admitted_train_examples": report["admitted_train_examples"],
        "admitted_dev_examples": report["admitted_dev_examples"],
        "train_exposures": sum(report["optimizer_exposures"].values()),
        "reload_max_absolute_error": report["reload_max_absolute_error"],
        "saved_policy_model_generate_calls": report["saved_policy_model_generate_calls"],
        "model_quality_evaluated": False,
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
