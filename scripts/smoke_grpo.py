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
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
        from posttrainlab.grpo import run_grpo
        from posttrainlab.provenance import canonical_sha256, file_sha256
        from posttrainlab.rl_data import load_rl_bundle

        model, tokenizer, code_ids, bundle = build_fixture(output)
        profile = fixture_config()
        (output / "fixture_config.json").write_text(json.dumps(profile, indent=2) + "\n")
        result = run_grpo(profile, bundle, output / "training", model=model, tokenizer=tokenizer,
                          evidence_level="software_fixture", fixture_code_token_ids=code_ids)
        if result["injected_fixture_sandbox"] or result["reward_verification"].get("backend_injected"):
            raise RuntimeError("canonical GRPO smoke must use actual Docker execution")
        if result["group_statistics"]["nonzero_advantages"] <= 0:
            raise RuntimeError("the predeclared seed produced no informative reward group; no substitute seed is tried")
        reward_values = [value for group in result["group_statistics"]["records"] for value in group["rewards"]]
        if set(reward_values) != {0.0, 1.0}:
            raise RuntimeError("actual generated Docker outcomes did not contain both passing and failing samples")
        _, tasks, _ = load_rl_bundle(bundle, allow_fixture=True, include_private=False)
        ids = tokenizer.apply_chat_template([{"role": "user", "content": tasks[0]["prompt"]}], tokenize=True,
                                             add_generation_prompt=True, enable_thinking=False, return_dict=False)
        probe = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}
        model.eval()
        with torch.no_grad():
            original_logits = model(**probe, use_cache=False).logits.float().cpu()
        model_dir = output / "training" / "model"
        inventory = {path.relative_to(model_dir).as_posix(): file_sha256(path) for path in sorted(model_dir.rglob("*")) if path.is_file()}
        if inventory != result["model_artifact_sha256"]:
            raise RuntimeError("saved adapter inventory changed before numerical reload")
        restored_tokenizer = PreTrainedTokenizerFast.from_pretrained(str(model_dir), local_files_only=True)
        restored_ids = restored_tokenizer.apply_chat_template([{"role": "user", "content": tasks[0]["prompt"]}],
                                                               tokenize=True, add_generation_prompt=True,
                                                               enable_thinking=False, return_dict=False)
        if restored_ids != ids:
            raise RuntimeError("saved tokenizer changed the exact train prompt tokens")
        restored_base = AutoModelForCausalLM.from_pretrained(str(output / "fixture_base"), local_files_only=True,
                                                            trust_remote_code=False, use_safetensors=True,
                                                            use_kernels=False, attn_implementation="sdpa")
        restored = PeftModel.from_pretrained(restored_base, str(model_dir), local_files_only=True,
                                             use_safetensors=True, is_trainable=False)
        restored.eval()
        with torch.no_grad():
            restored_logits = restored(**probe, use_cache=False).logits.float().cpu()
        difference = float((original_logits - restored_logits).abs().max().item())
        if not torch.allclose(original_logits, restored_logits, atol=1e-6, rtol=1e-6):
            raise RuntimeError("saved GRPO adapter failed numerical reload comparison")
        base_inventory = {path.relative_to(output / "fixture_base").as_posix(): file_sha256(path)
                          for path in sorted((output / "fixture_base").rglob("*")) if path.is_file()}
        report.update(status="completed", ok=True, run_result_sha256=file_sha256(output / "training" / "grpo_result.json"),
                      fixture_base_sha256=base_inventory, fixture_base_identity=canonical_sha256(base_inventory),
                      real_docker_outcomes=True, global_step=result["global_step"], group_statistics=result["group_statistics"],
                      gradient_steps=result["gradient_steps"], validation=result["validation"],
                      fixture_logprob_comparison=result["fixture_logprob_comparison"],
                      reward_verification=result["reward_verification"], cost=result["cost"],
                      model_artifact_identity=result["model_artifact_identity"],
                      checkpoint_reload={"verified": True, "scope": "separately loaded base and adapter in this same Python process",
                                         "fresh_process": False, "maximum_absolute_logit_difference": difference,
                                         "absolute_tolerance": 1e-6, "relative_tolerance": 1e-6})
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    (output / "smoke_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
