#!/usr/bin/env python3
"""Actual generated-code GRPO + Docker reward + LoRA/Adam/checkpoint smoke.

This offline, CPU, software-only fixture samples ordinary vocabulary tokens
that each decode to an entire correct or incorrect Python implementation.
Transformers really generates every sample; Docker really runs the sampled
code; TRL really backpropagates its normalized group advantage. No rollout or
reward is injected. No pretrained-Qwen, CUDA, task-generalization or policy-gain
claim follows from the result.

PYTHONPATH=src .venv-train/bin/python scripts/smoke_grpo.py --output-dir runs/grpo-cpu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


SEED = 17  # Declared before running; never searched or changed after observations.
GOOD = "def add_one(x):\n    return x + 1"
BAD = "def add_one(x):\n    return x - 1"


def fixture_config() -> dict:
    return {
        "schema_version": 1,
        "model": {"id": "posttrainlab/tiny-qwen2-grpo-fixture", "revision": "0" * 40,
                  "trust_remote_code": False},
        "allowed_data_licenses": ["Apache-2.0"],
        "grpo": {
            "max_prompt_tokens": 32, "max_completion_length": 1, "max_steps": 2,
            "batch_size": 4, "gradient_accumulation_steps": 2, "num_generations": 8,
            "learning_rate": 0.005, "seed": SEED, "device": "cpu", "dtype": "float32",
            "temperature": 1.0, "top_p": 1.0, "top_k": 0, "beta": 0.0,
            "num_iterations": 1, "loss_type": "dapo", "scale_rewards": "group",
            "epsilon": 0.2, "epsilon_high": 0.2, "mask_truncated_completions": False,
            "activation_checkpointing": False,
            "lora": {"enabled": True, "r": 4, "alpha": 8, "dropout": 0.0,
                     "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        },
    }


def build_fixture(output: Path) -> tuple[object, object, list[int], Path]:
    """Build and reload a recorded random base, never download a pretrained model."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    from transformers import Qwen2Config, Qwen2ForCausalLM, set_seed
    from posttrainlab.rl_data import prepare_fixture_rl_tasks

    torch.set_num_threads(2)
    set_seed(SEED)
    vocabulary = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[ASSISTANT]", GOOD, BAD]
    # No pre-tokenizer splits the two implementation tokens into words. The
    # prompt is unknown text between explicit BOS/assistant marker tokens.
    backend = Tokenizer(WordLevel({text: i for i, text in enumerate(vocabulary)}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                       bos_token="[BOS]", eos_token="[EOS]", pad_token="[PAD]",
                                       additional_special_tokens=["[ASSISTANT]"])
    tokenizer.chat_template = (
        "{{ '[BOS]' }}{% for message in messages %}{{ message['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '[ASSISTANT]' }}{% endif %}"
    )
    code_ids = [tokenizer.convert_tokens_to_ids(GOOD), tokenizer.convert_tokens_to_ids(BAD)]
    if tokenizer.batch_decode([[code_ids[0]], [code_ids[1]]], skip_special_tokens=True) != [GOOD, BAD]:
        raise RuntimeError("fixture tokenizer does not preserve complete sampled program text")
    base = output / "fixture_base"
    tiny = Qwen2Config(vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=128, attention_dropout=0.0, use_cache=True,
                      bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                      pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False)
    Qwen2ForCausalLM(tiny).save_pretrained(str(base))
    tokenizer.save_pretrained(str(base))
    model = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, use_kernels=False, attn_implementation="sdpa")
    protocol = json.loads((Path(__file__).resolve().parents[1] / "configs" / "mbpp_code_eval_v1.json").read_text())
    manifest = prepare_fixture_rl_tasks(output / "rl_bundle", [{
        "task_id": "fixture:add-one", "description": "Write add_one(x), returning the integer x plus one.",
        "reference": GOOD, "test_list": ["assert add_one(2) == 3", "assert add_one(-1) == 0"],
        "test_imports": [],
    }], protocol=protocol)
    if manifest.get("ok") is not True:
        raise RuntimeError("could not prepare the complete fixture train bundle")
    return model, tokenizer, code_ids, output / "rl_bundle" / "rl_manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "TOKENIZERS_PARALLELISM": "false", "USE_HUB_KERNELS": "NO"}.items():
        os.environ[key] = value
    report = {
        "schema_version": 1, "kind": "grpo_cpu_docker_smoke", "status": "running", "ok": False,
        "evidence_level": "software_fixture", "model_quality_evaluated": False,
        "pretrained_qwen35_validated": False, "gpu_compatibility_verified": False,
        "predeclared_seed": SEED, "seed_search_performed": False,
        "fixture_scope": "random tiny Qwen2 with two whole-program code tokens; matched restricted sampling/logprob support",
        "real_docker_required": True, "rollout_injected": False, "reward_injected": False,
        "fresh_process_reload": False, "policy_quality_improvement_claimed": False,
    }
    try:
        from posttrainlab.grpo import run_grpo
        from posttrainlab.provenance import canonical_sha256, file_sha256
        from posttrainlab.reload import (artifact_inventory, bind_reload_probe,
                                         validate_fixture_grpo_reload_evidence, verify_fixture_grpo_reload)

        model, tokenizer, code_ids, bundle = build_fixture(output)
        profile = fixture_config()
        (output / "fixture_config.json").write_text(json.dumps(profile, indent=2) + "\n")
        result = run_grpo(profile, bundle, output / "training", model=model, tokenizer=tokenizer,
                          evidence_level="software_fixture", fixture_code_token_ids=code_ids,
                          fixture_base_path=output / "fixture_base")
        if result["injected_fixture_sandbox"] or result["reward_verification"].get("backend_injected"):
            raise RuntimeError("canonical GRPO smoke must use actual Docker execution")
        if result["group_statistics"]["nonzero_advantages"] <= 0:
            raise RuntimeError("the predeclared seed produced no informative reward group; no substitute seed is tried")
        reward_values = [value for group in result["group_statistics"]["records"] for value in group["rewards"]]
        if set(reward_values) != {0.0, 1.0}:
            raise RuntimeError("actual generated Docker outcomes did not contain both passing and failing samples")
        reload_path = output / "reload_verification.json"
        reload_report = verify_fixture_grpo_reload(
            output / "training" / "grpo_result.json", output / "fixture_base", reload_path,
            evidence_level="software_fixture",
        )
        if not reload_report["ok"]:
            raise RuntimeError("independent GRPO reload failed: " + "; ".join(reload_report["errors"]))
        if (reload_report["capture_process_id"] != os.getpid()
                or reload_report["verification_process_id"] == os.getpid()
                or reload_report["independent_process"] is not True):
            raise RuntimeError("GRPO reload comparison did not execute in an independent process")
        validate_fixture_grpo_reload_evidence(
            output / "training" / "grpo_result.json", output / "fixture_base", reload_path,
            evidence_level="software_fixture",
        )
        # Rebind a deliberately corrupted original probe in a separate copy.
        # Only an actual numerical comparison can reject this consistent hash set.
        from safetensors.torch import load_file, save_file

        negative_training = output / "negative_probe_training"
        shutil.copytree(output / "training", negative_training)
        negative_logits = negative_training / "reload_probe" / "logits.safetensors"
        tensors = load_file(str(negative_logits))
        tensors[sorted(tensors)[0]] = tensors[sorted(tensors)[0]] + 1.0
        save_file(tensors, str(negative_logits))
        negative_result = json.loads((negative_training / "grpo_result.json").read_text(encoding="utf-8"))
        descriptor = {key: value for key, value in negative_result["reload_probe"].items()
                      if key not in {"binding_sha256", "model_artifact_identity"}}
        descriptor["files"] = artifact_inventory(negative_training / "reload_probe")
        descriptor["files_sha256"] = canonical_sha256(descriptor["files"])
        negative_result["reload_probe"] = bind_reload_probe(descriptor, negative_result["model_artifact_identity"])
        (negative_training / "grpo_result.json").write_text(
            json.dumps(negative_result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        negative_path = output / "negative_reload_verification.json"
        negative_report = verify_fixture_grpo_reload(
            negative_training / "grpo_result.json", output / "fixture_base", negative_path,
            evidence_level="software_fixture",
        )
        if (negative_report["ok"] or negative_report.get("status") != "failed"
                or negative_report.get("numerical_match") is not False
                or negative_report.get("trainable_parameter_bytes_match") is not True
                or negative_report.get("max_absolute_error", 0) < 0.9):
            raise RuntimeError("independent GRPO reload failed to reject the corrupted original probe")
        base_inventory = {path.relative_to(output / "fixture_base").as_posix(): file_sha256(path)
                          for path in sorted((output / "fixture_base").rglob("*")) if path.is_file()}
        report.update(status="completed", ok=True, run_result_sha256=file_sha256(output / "training" / "grpo_result.json"),
                      fixture_base_sha256=base_inventory, fixture_base_identity=canonical_sha256(base_inventory),
                      real_docker_outcomes=True, global_step=result["global_step"], group_statistics=result["group_statistics"],
                      gradient_steps=result["gradient_steps"], validation=result["validation"],
                      fixture_logprob_comparison=result["fixture_logprob_comparison"],
                      reward_verification=result["reward_verification"], cost=result["cost"],
                      model_artifact_identity=result["model_artifact_identity"],
                      fresh_process_reload=True,
                      independent_reload_report={"path": str(reload_path), "sha256": file_sha256(reload_path)},
                      reload_negative_report={"path": str(negative_path), "sha256": file_sha256(negative_path)},
                      checkpoint_reload={"verified": True,
                                         "scope": "fresh interpreter compared final pre-save model probes and exact adapter tensor bytes",
                                         "fresh_process": True,
                                         "maximum_absolute_logit_difference": reload_report["max_absolute_error"],
                                         "trainable_parameter_tensor_count": reload_report["trainable_parameter_tensor_count"],
                                         "probe_count": result["reload_probe"]["probe_count"],
                                         "selected_logits": result["reload_probe"]["selected_logits"],
                                         "absolute_tolerance": reload_report["tolerances"]["atol"],
                                         "relative_tolerance": reload_report["tolerances"]["rtol"]},
                      negative_probe_rejected_numerically=True)
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    (output / "smoke_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
