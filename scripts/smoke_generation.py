"""Offline real-inference integration for frozen, public-only greedy generation.

The tiny random model is a software fixture. This script checks actual emitted
token budgets and repeatability; it does not execute generated code or measure
pretrained model quality. No verifier file is created or read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def _check_adapter_parameter_precision(output, model, tokenizer, profile):
    """Exercise the real loader/move with local weights; no GPU/quality claim.

    A bf16 base can legitimately carry fp32 PEFT weights. Test with nontrivial
    saved fp32 values so both a direct cast and a bf16->fp32 roundtrip regress.
    Only Hub base/tokenizer lookup is replaced with local already-loaded values;
    PEFT's safetensors load and the production runtime's device move are real.
    """
    from unittest.mock import patch

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, set_seed
    from posttrainlab.generation import _load_runtime
    from posttrainlab.provenance import canonical_sha256

    base_dir = output / "precision_fixture_base"
    model.save_pretrained(str(base_dir))
    tokenizer.save_pretrained(str(base_dir))

    def load_local_base():
        return AutoModelForCausalLM.from_pretrained(
            str(base_dir), local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, use_safetensors=True, use_kernels=False,
            attn_implementation="sdpa",
        )

    def fingerprint(parameter):
        raw = parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    set_seed(17)
    original = get_peft_model(load_local_base(), LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM",
    ))
    parameters = {name: parameter for name, parameter in original.named_parameters() if parameter.requires_grad}
    if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters.values()):
        raise RuntimeError("precision fixture must exercise real fp32 PEFT parameters on a bf16 base")
    # This is explicit fixture initialization, not an optimizer/model-quality
    # claim. Nonzero A and B tensors prevent a vacuous all-zero persistence test.
    with torch.no_grad():
        for parameter in parameters.values():
            parameter.normal_(mean=0.0, std=0.02)
    expected = {name: fingerprint(parameter) for name, parameter in parameters.items()}
    if not any(fingerprint(parameter.to(torch.bfloat16).float()) != expected[name]
               for name, parameter in parameters.items()):
        raise RuntimeError("precision fixture failed to distinguish lossy bf16 rounding")
    adapter_dir = output / "precision_fixture_adapter"
    original.save_pretrained(str(adapter_dir), safe_serialization=True)
    local_base = load_local_base()
    local_tokenizer = PreTrainedTokenizerFast.from_pretrained(str(base_dir), local_files_only=True)
    diagnostic_profile = {**profile, "runtime": {"device": "cpu", "dtype": "bfloat16"}}
    with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=local_base), \
            patch("transformers.AutoTokenizer.from_pretrained", return_value=local_tokenizer):
        restored, _, _ = _load_runtime(diagnostic_profile, adapter_dir, None, None)
    restored_parameters = dict(restored.named_parameters())
    if any(name not in restored_parameters or restored_parameters[name].dtype != torch.float32
           or restored_parameters[name].shape != parameters[name].shape
           or fingerprint(restored_parameters[name]) != digest for name, digest in expected.items()):
        raise RuntimeError("production generation runtime rounded or changed saved fp32 LoRA parameters")
    base_dtypes = sorted({str(parameter.dtype) for name, parameter in restored_parameters.items()
                          if name not in expected})
    if base_dtypes != ["torch.bfloat16"]:
        raise RuntimeError("precision fixture unexpectedly changed the requested bf16 base precision")
    ids = torch.tensor([[tokenizer.unk_token_id, tokenizer.eos_token_id]], dtype=torch.long)
    with torch.inference_mode(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = restored(input_ids=ids, attention_mask=torch.ones_like(ids),
                          use_cache=False, logits_to_keep=1).logits
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("precision fixture produced nonfinite CPU autocast logits")
    return {
        "evidence_level": "software_fixture", "gpu_compatibility_verified": False,
        "model_quality_evaluated": False, "training_executed": False,
        "scope": "CPU-only direct production-loader diagnostic; public CPU generation still requires float32",
        "hub_lookup_replaced_with_saved_local_base": True,
        "real_peft_safetensors_load": True, "production_device_move_exercised": True,
        "base_parameter_dtypes": base_dtypes, "adapter_parameter_dtype": "torch.float32",
        "adapter_tensor_count": len(expected), "adapter_parameter_identity": canonical_sha256(expected),
        "saved_adapter_bytes_preserved": True, "lossy_bf16_cast_distinguished": True,
        "finite_cpu_bfloat16_autocast_forward": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["USE_HUB_KERNELS"] = "NO"
    report = {
        "schema_version": 1, "kind": "generation_software_smoke", "ok": False,
        "status": "running", "evidence_level": "software_fixture",
        "model_quality_evaluated": False, "pretrained_qwen35_validated": False,
        "gpu_compatibility_verified": False, "generated_code_executed": False,
    }
    try:
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed

        from posttrainlab.code_eval import _validate_generation, load_eval_bundle
        from posttrainlab.generation import generate_candidates
        from posttrainlab.provenance import canonical_sha256, file_sha256

        torch.set_num_threads(2)
        set_seed(17)
        vocabulary = ["[PAD]", "[UNK]", "[EOS]", "[USER]", "[ASSISTANT]", "Write", "Python",
                      "add", "subtract", "multiply", "two", "integers", "def", "return", "pass"]
        backend = Tokenizer(WordLevel({word: index for index, word in enumerate(vocabulary)}, unk_token="[UNK]"))
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", pad_token="[PAD]",
        )
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{ '[USER] ' if message['role'] == 'user' else '[ASSISTANT] ' }}"
            "{{ message['content'] }}{{ ' [EOS] ' }}"
            "{% endfor %}{% if add_generation_prompt %}{{ '[ASSISTANT] ' }}{% endif %}"
        )
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, attention_dropout=0.0,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            tie_word_embeddings=False,
        ))
        model.eval()
        profile = {
            "schema_version": 1,
            "model": {"id": "posttrainlab/tiny-qwen2-generation-fixture", "revision": "0" * 40,
                      "trust_remote_code": False},
            "generation": {"do_sample": False, "max_new_tokens": 8, "max_prompt_tokens": 64,
                           "enable_thinking": False, "seed": 17},
            "runtime": {"device": "cpu", "dtype": "float32"},
        }
        config_path = output / "generation_config.json"
        config_path.write_text(json.dumps(profile, indent=2) + "\n")
        inputs = output / "inputs"
        inputs.mkdir()
        tasks = []
        for operation in ("add", "subtract", "multiply"):
            task = {"task_id": "fixture-" + operation, "task_family": "fixture_python", "split": "test",
                    "prompt": "Write Python " + operation + " two integers"}
            task["task_sha256"] = canonical_sha256(task)
            tasks.append(task)
        public_path = inputs / "public_tasks.jsonl"
        public_path.write_text("".join(json.dumps(task) + "\n" for task in tasks))
        protocol = {
            "schema_version": 1, "name": "mbpp-sanitized-signatures-v1", "attempts_per_task": 1,
            "candidate_name_resolution": "frozen-public-signatures-first-v1",
            "generation": profile["generation"],
            "sandbox": {"image": "sha256:" + "0" * 64, "memory_mb": 256, "pids_limit": 32,
                        "output_bytes": 65536, "wall_time_seconds": 5, "cpus": 1},
        }
        bundle = {
            "schema_version": 1, "kind": "frozen_code_eval_bundle", "ok": True, "fixture": True,
            "split": "test", "task_count": len(tasks), "task_ids": [task["task_id"] for task in tasks],
            "protocol": protocol, "protocol_sha256": canonical_sha256(protocol),
            "generation_config_sha256": canonical_sha256(profile["generation"]),
            "source": {"sha256": canonical_sha256(tasks)}, "admission_id": "0" * 64,
            "admission_sha256": "0" * 64, "source_split_sha256": file_sha256(public_path),
            "source_verifiers_sha256": "0" * 64,
            "files": {
                "public_tasks.jsonl": {"sha256": file_sha256(public_path), "records": len(tasks), "role": "public_tasks"},
                "verifiers.jsonl": {"sha256": "0" * 64, "records": len(tasks), "role": "verifiers"},
            },
        }
        bundle["bundle_id"] = canonical_sha256(bundle)
        bundle_path = inputs / "bundle_manifest.json"
        bundle_path.write_text(json.dumps(bundle, indent=2) + "\n")
        results = []
        rows = []
        for suffix in ("first", "repeat"):
            result = generate_candidates(
                config_path, bundle_path, output / suffix,
                model=model, tokenizer=tokenizer, evidence_level="software_fixture",
            )
            if not result["ok"]:
                raise RuntimeError("generation failed: " + "; ".join(result["errors"]))
            prediction_path = output / suffix / "predictions.jsonl"
            results.append(result)
            rows.append([json.loads(line) for line in prediction_path.read_bytes().split(b"\n") if line])
            # Verify that the actual producer output satisfies the consumer contract.
            loaded_bundle, _, _ = load_eval_bundle(bundle_path, include_private=False)
            _validate_generation(result, loaded_bundle, file_sha256(prediction_path), len(tasks), allow_fixture=True)
        if [row["task_id"] for row in rows[0]] != bundle["task_ids"]:
            raise RuntimeError("generation altered frozen task membership/order")
        if [row["completion_token_ids"] for row in rows[0]] != [row["completion_token_ids"] for row in rows[1]]:
            raise RuntimeError("repeated greedy generation changed emitted token IDs")
        if results[0]["policy_sha256"] != results[1]["policy_sha256"]:
            raise RuntimeError("unchanged fixture weights received a different policy identity")
        for row in rows[0]:
            if not 0 < row["completion_tokens"] <= profile["generation"]["max_new_tokens"]:
                raise RuntimeError("generated tokens exceed the frozen per-task budget")
            if row["completion_tokens"] != len(row["completion_token_ids"]):
                raise RuntimeError("token accounting differs from the actual emitted IDs")
        if (inputs / "verifiers.jsonl").exists():
            raise RuntimeError("this public-only test must have no verifier file")
        precision = _check_adapter_parameter_precision(output, model, tokenizer, profile)
        report.update({
            "ok": True, "status": "passed", "model_execution_verified": True,
            "task_count": len(tasks), "inference_runs": len(results),
            "deterministic_token_ids_match": True, "frozen_token_budget_respected": True,
            "generation_consumer_contract_passed": True, "private_verifiers_present": False,
            "completion_tokens": [row["completion_tokens"] for row in rows[0]],
            "terminations": [row["termination"] for row in rows[0]],
            "policy_sha256": results[0]["policy_sha256"],
            "adapter_parameter_precision": precision,
            "report_paths": [str(output / suffix / "generation_manifest.json") for suffix in ("first", "repeat")],
        })
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        (output / "smoke_result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
