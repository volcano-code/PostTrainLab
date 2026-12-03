#!/usr/bin/env python3
"""Offline, real-gradient SFT/PEFT/checkpoint integration; no model-quality claim.

Example: PYTHONPATH=src .venv-train/bin/python scripts/smoke_sft.py \
    --output-dir artifacts/sft-cpu-smoke

The script creates a tiny random Qwen2 and WordLevel tokenizer locally.  It
trains through the same run_sft adapter used by the actual Qwen3.5 profile,
then reloads the saved LoRA adapter on its saved original base and compares
logits numerically.  This does not validate pretrained Qwen3.5 or CUDA kernels.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # No downloads or telemetry are needed for this fixture integration.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["USE_HUB_KERNELS"] = "NO"
    report = {
        "schema_version": 1, "status": "running", "evidence_level": "software_fixture",
        "scope": "actual CPU training, adapter persistence, optimizer state and numerical reload",
        "model_quality_evaluated": False, "gpu_compatibility_verified": False,
        "pretrained_qwen35_validated": False,
    }
    try:
        import torch
        from peft import PeftModel
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
        from transformers import Qwen2Config, Qwen2ForCausalLM, set_seed

        from posttrainlab.sft import run_sft

        torch.set_num_threads(2)
        set_seed(17)
        vocabulary = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[USER]", "[ASSISTANT]",
                      "two", "three", "plus", "equals", "four", "five", "six", "?"]
        backend = Tokenizer(WordLevel({word: i for i, word in enumerate(vocabulary)}, unk_token="[UNK]"))
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", bos_token="[BOS]",
            eos_token="[EOS]", pad_token="[PAD]",
        )
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{ '[USER] ' if message['role'] == 'user' else '[ASSISTANT] ' }}"
            "{{ message['content'] }}{{ ' [EOS] ' }}"
            "{% endfor %}{% if add_generation_prompt %}{{ '[ASSISTANT] ' }}{% endif %}"
        )
        fixture_base = output / "fixture_base"
        tiny_config = Qwen2Config(
            vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, attention_dropout=0.0, use_cache=False,
            bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False,
        )
        Qwen2ForCausalLM(tiny_config).save_pretrained(str(fixture_base))
        tokenizer.save_pretrained(str(fixture_base))
        model = AutoModelForCausalLM.from_pretrained(
            str(fixture_base), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, use_kernels=False, attn_implementation="sdpa",
        )
        inputs = output / "inputs"
        inputs.mkdir()

        def item(identifier, split, prompt, answer):
            return {
                "id": identifier, "task_family": "smoke_arithmetic", "split": split,
                "prompt": prompt, "answer": answer, "synthetic": True, "fixture": True,
                "source": {"uri": "fixture://posttrainlab/sft-smoke", "revision": "v1", "license": "Apache-2.0"},
            }

        train = [item("fixture-train-1", "train", "two plus two ?", "four"),
                 item("fixture-train-2", "train", "two plus three equals ?", "five")]
        dev = [item("fixture-dev-1", "dev", "three plus three ?", "six")]
        for split, records in (("train", train), ("dev", dev)):
            (inputs / f"{split}.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
            )
        profile = {
            "schema_version": 1,
            "model": {"id": "posttrainlab/tiny-qwen2-fixture", "revision": "0" * 40,
                      "trust_remote_code": False},
            "allowed_data_licenses": ["Apache-2.0"],
            "sft": {
                "max_length": 128, "max_steps": 2, "batch_size": 2,
                "gradient_accumulation_steps": 1, "learning_rate": 0.005,
                "seed": 17, "device": "cpu", "dtype": "float32",
                "lora": {"enabled": True, "r": 4, "alpha": 8, "dropout": 0.0,
                         "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
            },
        }
        result = run_sft(
            profile, inputs / "train.jsonl", inputs / "dev.jsonl", output / "training",
            model=model, tokenizer=tokenizer, evidence_level="software_fixture",
        )
        probe_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": dev[0]["prompt"]}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        probe = {"input_ids": torch.tensor([probe_ids]),
                 "attention_mask": torch.ones((1, len(probe_ids)), dtype=torch.long)}
        model.eval()
        with torch.no_grad():
            original_logits = model(**probe, use_cache=False).logits.float().cpu()
        model_path = Path(result["artifacts"]["model"])
        # This fixture uses WordLevel, not Qwen2's pretrained tokenizer. The
        # explicit class preserves that backend instead of inferring from model_type.
        reloaded_tokenizer = PreTrainedTokenizerFast.from_pretrained(str(model_path), local_files_only=True)
        if probe_ids != reloaded_tokenizer.apply_chat_template(
            [{"role": "user", "content": dev[0]["prompt"]}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        ):
            raise RuntimeError("saved tokenizer changed probe token IDs")
        reloaded = PeftModel.from_pretrained(
            AutoModelForCausalLM.from_pretrained(
                str(fixture_base), local_files_only=True, trust_remote_code=False,
                use_safetensors=True, use_kernels=False, attn_implementation="sdpa",
            ),
            str(model_path), local_files_only=True,
        )
        reloaded.eval()
        with torch.no_grad():
            reloaded_logits = reloaded(**probe, use_cache=False).logits.float().cpu()
        if not torch.isfinite(original_logits).all() or not torch.isfinite(reloaded_logits).all():
            raise RuntimeError("nonfinite logits in checkpoint reload test")
        torch.testing.assert_close(original_logits, reloaded_logits, rtol=1e-5, atol=1e-6)
        checkpoint = Path(result["artifacts"]["checkpoint"])
        optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
        if not optimizer.get("state") or not any("exp_avg" in state for state in optimizer["state"].values()):
            raise RuntimeError("saved checkpoint lacks updated Adam optimizer moments")
        from posttrainlab.provenance import canonical_sha256, file_sha256

        expected_counts = {"train": {"examples": 4, "input_tokens": 38, "supervised_tokens": 8},
                           "dev": {"examples": 1, "input_tokens": 9, "supervised_tokens": 2}}
        for split, counts in expected_counts.items():
            if any(result["cost"]["forwards"][split][name] != count for name, count in counts.items()):
                raise RuntimeError("measured training token/example exposure differs from the fixture")
        if result["cost"]["gpu_memory"]["measured"]:
            raise RuntimeError("CPU fixture cannot report a measured CUDA memory peak")
        artifact_hashes = result["model_artifact_sha256"]
        if any(file_sha256(model_path / name) != digest for name, digest in artifact_hashes.items()):
            raise RuntimeError("saved model artifact fingerprint mismatch")
        if canonical_sha256(artifact_hashes) != result["model_artifact_identity"]:
            raise RuntimeError("saved model artifact identity mismatch")
        if model.use_kernels or reloaded.use_kernels or result["model"]["hub_kernels"]:
            raise RuntimeError("CPU fixture unexpectedly enabled Hub kernels")
        report.update({
            "status": "passed", "training_executed": True, "global_step": result["global_step"],
            "environment_versions": result["environment_versions"],
            "finite_nonzero_gradient_observed": result["validation"]["finite_nonzero_gradient_observed"],
            "changed_parameter_tensor_count": result["validation"]["changed_parameter_tensor_count"],
            "optimizer_moments_reloaded": True, "adapter_reload_logits_match": True,
            "reload_max_absolute_logit_difference": (original_logits - reloaded_logits).abs().max().item(),
            "reload_tolerance": {"rtol": 1e-5, "atol": 1e-6},
            "training_result": str(output / "training" / "sft_result.json"),
            "fixture_base": str(fixture_base),
            "actual_exposure_counts_verified": True,
            "model_artifact_hashes_verified": True,
            "hub_kernels_disabled_verified": True,
            "training_input_tokens": result["cost"]["forwards"]["train"]["input_tokens"],
            "training_supervised_tokens": result["cost"]["forwards"]["train"]["supervised_tokens"],
        })
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        temporary = output / "smoke_result.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, output / "smoke_result.json")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
