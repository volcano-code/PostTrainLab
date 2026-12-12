#!/usr/bin/env python3
"""Actual CPU SFT -> reload -> frozen sampling/Docker -> DPO -> fresh reload.

The random tiny Qwen2 fixture has two ordinary whole-program vocabulary tokens.
Only preference sampling restricts their support. DPO always computes complete
vocabulary log probabilities using the actual TRL loss. No model-quality claim
is inferred from this deterministic software acceptance exercise.

PYTHONPATH=src .venv-train/bin/python scripts/smoke_dpo.py --output-dir runs/dpo-cpu
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from contextlib import nullcontext
from pathlib import Path


SEED = 17  # Predeclared; no alternative seed is tried if sampling is uninformative.
GOOD = "def add_one(x):\n    return x + 1"
BAD = "def add_one(x):\n    return x - 1"


def fixture_config(*, architecture: str = "qwen2") -> dict:
    if architecture not in ("qwen2", "qwen3_5"):
        raise ValueError("unsupported software-fixture architecture")
    return {
        "schema_version": 1,
        "model": {"id": f"posttrainlab/tiny-{architecture}-dpo-fixture", "revision": "0" * 40, "trust_remote_code": False},
        "allowed_data_licenses": ["Apache-2.0"],
        "dpo": {
            "max_length": 32, "max_steps": 2, "batch_size": 1, "gradient_accumulation_steps": 2,
            "learning_rate": 0.005, "seed": SEED, "device": "cpu", "dtype": "float32",
            "beta": 0.1, "loss_type": "sigmoid", "label_smoothing": 0.0,
            "activation_checkpointing": architecture == "qwen3_5",
            "lora": {"enabled": True, "r": 4, "alpha": 8, "dropout": 0.0,
                     "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        },
    }


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def build_verified_sft(output: Path, *, architecture: str = "qwen2") -> tuple[dict, list[int], Path]:
    """Train a real SFT adapter and independently compare it with the live probe."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed
    from posttrainlab.reload import validate_fixture_sft_reload_evidence, verify_fixture_sft_reload
    from posttrainlab.rl_data import prepare_fixture_rl_tasks
    from posttrainlab.sft import run_sft

    torch.set_num_threads(2)
    set_seed(SEED)
    vocabulary = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[ASSISTANT]", GOOD, BAD]
    backend = Tokenizer(WordLevel({text: index for index, text in enumerate(vocabulary)}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]",
        pad_token="[PAD]", additional_special_tokens=["[ASSISTANT]"],
    )
    tokenizer.chat_template = (
        "{{ '[BOS]' }}{% for message in messages %}"
        "{% if message['role'] == 'assistant' %}{{ '[ASSISTANT]' + message['content'] + '[EOS]' }}"
        "{% else %}{{ message['content'] }}{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}{{ '[ASSISTANT]' }}{% endif %}"
    )
    code_ids = [tokenizer.convert_tokens_to_ids(GOOD), tokenizer.convert_tokens_to_ids(BAD)]
    if tokenizer.batch_decode([[token] for token in code_ids], skip_special_tokens=True) != [GOOD, BAD]:
        raise RuntimeError("fixture code token decoding is not lossless")
    messages = [{"role": "user", "content": "Write an integer increment function."}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    complete = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": GOOD}], tokenize=True,
                                             return_dict=False)
    if complete != prefix + [code_ids[0], tokenizer.eos_token_id]:
        raise RuntimeError("fixture template must retain exact SFT prompt prefix and assistant EOS")
    base = output / "fixture_base"
    if architecture == "qwen3_5":
        from qwen35_fixture import build_model
        build_model(tokenizer).save_pretrained(str(base))
    else:
        tiny = Qwen2Config(
            vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128, attention_dropout=0.0,
            use_cache=False, bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False,
        )
        Qwen2ForCausalLM(tiny).save_pretrained(str(base))
    tokenizer.save_pretrained(str(base))
    model = AutoModelForCausalLM.from_pretrained(
        str(base), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        use_kernels=False, attn_implementation="sdpa",
    )
    inputs = output / "sft_inputs"
    inputs.mkdir()

    def item(identifier: str, split: str, prompt: str) -> dict:
        return {
            "id": identifier, "task_family": "software_fixture_code", "split": split,
            "prompt": prompt, "answer": GOOD, "synthetic": True, "fixture": True,
            "source": {"uri": "fixture://posttrainlab/dpo-sft-smoke", "revision": "v1", "license": "Apache-2.0"},
        }

    records = {
        "train": [item("fixture-sft-train-1", "train", "Write add_one(x), returning the next integer.")],
        "dev": [item("fixture-sft-dev-1", "dev", "Complete a Python function for an increment operation.")],
    }
    for split, rows in records.items():
        (inputs / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    profile = fixture_config(architecture=architecture)
    sft_profile = {key: copy.deepcopy(value) for key, value in profile.items() if key != "dpo"}
    sft_profile["sft"] = {
        "max_length": 32, "max_steps": 2, "batch_size": 1, "gradient_accumulation_steps": 1,
        "learning_rate": 0.001, "seed": SEED, "device": "cpu", "dtype": "float32",
        "lora": copy.deepcopy(profile["dpo"]["lora"]),
    }
    _write(output / "sft_config.json", sft_profile)
    probe = nullcontext()
    if architecture == "qwen3_5":
        from qwen35_fixture import HybridTrainingProbe
        # Production SFT enables checkpointing for CUDA. The injected CPU
        # architecture fixture exercises the same public Transformers path.
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        probe = HybridTrainingProbe()
    with probe:
        sft = run_sft(sft_profile, inputs / "train.jsonl", inputs / "dev.jsonl", output / "sft",
                      model=model, tokenizer=tokenizer, evidence_level="software_fixture", fixture_base_path=base)
    if architecture == "qwen3_5":
        _write(output / "sft_architecture_probe.json", probe.result())
    if sft["global_step"] != 2 or not sft["validation"]["finite_nonzero_gradient_observed"]:
        raise RuntimeError("fixture did not execute the predeclared SFT budget")
    reload_path = output / "sft" / "reload_verification.json"
    verification = verify_fixture_sft_reload(
        output / "sft" / "sft_result.json", base, reload_path, evidence_level="software_fixture",
    )
    if verification.get("ok") is not True or verification.get("independent_process") is not True:
        raise RuntimeError("independent SFT reload failed: " + "; ".join(verification.get("errors", [])))
    validate_fixture_sft_reload_evidence(output / "sft" / "sft_result.json", base, reload_path,
                                        evidence_level="software_fixture")
    protocol = json.loads((Path(__file__).resolve().parents[1] / "configs" / "mbpp_code_eval_v1.json").read_text())
    manifest = prepare_fixture_rl_tasks(output / "rl_bundle", [{
        "task_id": "fixture:add-one", "description": "Write add_one(x), returning the integer x plus one.",
        "reference": GOOD, "test_list": ["assert add_one(2) == 3", "assert add_one(-1) == 0"], "test_imports": [],
    }], protocol=protocol)
    if manifest.get("ok") is not True:
        raise RuntimeError("could not prepare the complete fixture train bundle")
    preference_profile = {
        "schema_version": 1, "model": copy.deepcopy(profile["model"]), "allowed_data_licenses": ["Apache-2.0"],
        "runtime": {"device": "cpu", "dtype": "float32"},
        "sampling": {"samples_per_task": 8, "max_prompt_tokens": 32, "max_new_tokens": 1, "seed": SEED,
                     "temperature": 1.0, "top_p": 1.0, "top_k": 0, "enable_thinking": False},
    }
    _write(output / "fixture_config.json", profile)
    _write(output / "preference_config.json", preference_profile)
    return profile, code_ids, output / "rl_bundle" / "rl_manifest.json"


def verify_final_and_corrupted_probe(output: Path) -> dict:
    """Independent positive reload and a rehashed but numerically wrong probe."""
    from safetensors.torch import load_file, save_file
    from posttrainlab.provenance import canonical_sha256
    from posttrainlab.reload import (artifact_inventory, bind_reload_probe, validate_fixture_dpo_reload_evidence,
                                     verify_fixture_dpo_reload)

    report = verify_fixture_dpo_reload(
        output / "training" / "dpo_result.json", output / "fixture_base", output / "reload_verification.json",
        evidence_level="software_fixture",
    )
    if report.get("ok") is not True or report.get("independent_process") is not True:
        raise RuntimeError("independent DPO reload failed: " + "; ".join(report.get("errors", [])))
    validate_fixture_dpo_reload_evidence(
        output / "training" / "dpo_result.json", output / "fixture_base", output / "reload_verification.json",
        evidence_level="software_fixture",
    )
    negative = output / "negative_probe_training"
    shutil.copytree(output / "training", negative)
    logits = negative / "reload_probe" / "logits.safetensors"
    values = load_file(str(logits))
    values[sorted(values)[0]] = values[sorted(values)[0]] + 1.0
    save_file(values, str(logits))
    result = json.loads((negative / "dpo_result.json").read_text())
    descriptor = {key: value for key, value in result["reload_probe"].items()
                  if key not in {"binding_sha256", "model_artifact_identity"}}
    descriptor["files"] = artifact_inventory(negative / "reload_probe")
    descriptor["files_sha256"] = canonical_sha256(descriptor["files"])
    result["reload_probe"] = bind_reload_probe(descriptor, result["model_artifact_identity"])
    _write(negative / "dpo_result.json", result)
    wrong = verify_fixture_dpo_reload(
        negative / "dpo_result.json", output / "fixture_base", output / "negative_reload_verification.json",
        evidence_level="software_fixture",
    )
    if (wrong.get("ok") is not False or wrong.get("numerical_match") is not False
            or wrong.get("trainable_parameter_bytes_match") is not True or wrong.get("max_absolute_error", 0) < .9):
        raise RuntimeError("independent DPO reload did not numerically reject the changed original probe")
    return report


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
        "schema_version": 1, "kind": "dpo_cpu_docker_smoke", "status": "running", "ok": False,
        "evidence_level": "software_fixture", "model_quality_evaluated": False,
        "pretrained_qwen35_validated": False, "gpu_compatibility_verified": False,
        "predeclared_seed": SEED, "seed_search_performed": False,
        "fixture_scope": "random tiny Qwen2; real SFT; restricted whole-program preference sampling; full-vocabulary DPO",
        "real_docker_required": True, "reward_injected": False, "real_docker_outcomes": False,
        "fresh_process_reload": False, "policy_quality_improvement_claimed": False,
    }
    try:
        from posttrainlab.dpo import run_dpo
        from posttrainlab.preferences import collect_fixture_preferences, preference_signal
        from posttrainlab.provenance import file_sha256

        profile, code_ids, bundle = build_verified_sft(output)
        preferences = collect_fixture_preferences(
            output / "preference_config.json", bundle, output / "preferences", fixture_base_path=output / "fixture_base",
            sft_result_path=output / "sft" / "sft_result.json", sft_reload_path=output / "sft" / "reload_verification.json",
            evidence_level="software_fixture", fixture_code_token_ids=code_ids,
        )
        if preferences.get("ok") is not True or preferences.get("backend_injected") is not False:
            raise RuntimeError("frozen SFT preferences did not pass actual Docker verification")
        if preferences.get("pair_count") != 1:
            raise RuntimeError("predeclared seed did not produce an informative pair; no substitute seed is tried")
        signal = preference_signal(output / "preferences" / "preference_manifest.json", allow_fixture=True)
        if signal["mixed_groups"] != 1 or not signal["fixture"] or signal["conflicting_text_groups"]:
            raise RuntimeError("inconsistent fixed SFT reward signal")
        _write(output / "reward_signal.json", signal)
        result = run_dpo(
            profile, output / "preferences" / "preference_manifest.json", output / "training",
            sft_run=output / "sft" / "sft_result.json", sft_reload=output / "sft" / "reload_verification.json",
            evidence_level="software_fixture", fixture_base_path=output / "fixture_base",
        )
        if result["injected_fixture_sandbox"] or result["global_step"] != 2:
            raise RuntimeError("canonical DPO smoke requires actual Docker preferences and exactly two optimizer updates")
        reload_report = verify_final_and_corrupted_probe(output)
        report.update(
            ok=True, status="passed", training_executed=True, sft_global_step=2, global_step=result["global_step"],
            real_docker_outcomes=True, fresh_process_reload=True, corrupted_probe_numerically_rejected=True,
            run_result_sha256=file_sha256(output / "training" / "dpo_result.json"),
            preference_bundle_id=preferences["bundle_id"], preference_candidates=preferences["candidate_count"],
            preference_pairs=preferences["pair_count"],
            environment_versions=result["environment_versions"],
            reference_mode=result["reference_identity"]["reference_mode"], frozen_reference_unchanged=True,
            initial_policy_reference_logits_equal=True,
            finite_nonzero_gradient_observed=result["validation"]["finite_nonzero_gradient_observed"],
            changed_parameter_tensor_count=result["validation"]["changed_parameter_tensor_count"],
            actual_optimizer_state_steps=result["validation"]["actual_optimizer_state_steps"],
            completion_masks_verified=True, standard_sigmoid_loss_verified=True,
            reload_max_absolute_error=reload_report["max_absolute_error"],
            trainable_parameter_bytes_match=reload_report["trainable_parameter_bytes_match"],
            training_pair_exposures=result["cost"]["trained_pair_exposures"], actual_token_cost=result["cost"]["loss_forwards"],
        )
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        _write(output / "smoke_result.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
