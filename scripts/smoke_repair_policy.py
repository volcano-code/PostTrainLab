#!/usr/bin/env python3
"""Real saved tiny-model generation through two repair text-history turns.

This is an offline model/tokenizer integration fixture. The standalone script
uses a declared synthetic public feedback message, not a Docker result. The
separate environment smoke imports build_fixture_policy to obtain real
generation driven by controller feedback. Random malformed code receives static
invalid-source feedback before Docker; this fixture does not promise actual
Docker execution on every turn. Neither smoke measures model quality.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def build_fixture_policy(output: Path, *, max_new_tokens: int = 8, max_prompt_tokens: int = 4096):
    """Save, then reload a small random Qwen2 and lossless byte-level tokenizer."""
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed
    from posttrainlab.repair_policy import load_fixture_repair_policy

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    set_seed(17)
    special = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SYSTEM]", "[USER]", "[ASSISTANT]"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocabulary = {value: index for index, value in enumerate(special + alphabet)}
    backend = Tokenizer(BPE(vocab=vocabulary, merges=[], unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]",
        pad_token="[PAD]", additional_special_tokens=special[4:],
    )
    tokenizer.chat_template = (
        "{{ '[BOS]' }}{% for message in messages %}"
        "{{ '[' + message['role']|upper + ']' + message['content'] + '[EOS]' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '[ASSISTANT]' }}{% endif %}"
    )
    sample = "def add_one(x):\n    return x + 1"
    encoded = tokenizer(sample, add_special_tokens=False)["input_ids"]
    if tokenizer.decode(encoded, clean_up_tokenization_spaces=False) != sample:
        raise RuntimeError("fixture tokenizer must retain actual code whitespace")
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=max_prompt_tokens + max_new_tokens,
        attention_dropout=0.0, use_cache=True, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=False,
    ))
    base = output / "fixture_base"
    model.save_pretrained(str(base), safe_serialization=True)
    tokenizer.save_pretrained(str(base))
    profile = {
        "schema_version": 1,
        "model": {"id": "posttrainlab/tiny-qwen2-repair-fixture", "revision": "0" * 40,
                  "trust_remote_code": False},
        "generation": {"do_sample": False, "max_new_tokens": max_new_tokens,
                       "max_prompt_tokens": max_prompt_tokens, "enable_thinking": False, "seed": 17},
        "runtime": {"device": "cpu", "dtype": "float32"},
    }
    config_path = output / "generation_config.json"
    config_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return load_fixture_repair_policy(config_path, base), config_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    policy, _ = build_fixture_policy(output / "policy")
    messages = [{"role": "system", "content": "Return a complete Python implementation."},
                {"role": "user", "content": "Implement add_one(x), which returns x + 1."}]
    first = policy.generate(messages, max_new_tokens=8, max_prompt_tokens=4096)
    feedback = '{"status":"assertion_failed","tests_passed":0,"tests_total":1}'
    messages.extend([{"role": "assistant", "content": first["completion"]},
                     {"role": "user", "content": "Public test feedback (synthetic fixture): " + feedback}])
    second = policy.generate(messages, max_new_tokens=8, max_prompt_tokens=4096)
    if second["prompt_tokens"] <= first["prompt_tokens"]:
        raise RuntimeError("second model call did not consume the expanded repair history")
    unchanged = policy.verify_unchanged()
    report = {"schema_version": 1, "kind": "repair_policy_software_smoke", "ok": True,
              "fixture": True, "evidence_level": "software_fixture", "policy": policy.identity,
              "model_quality_evaluated": False, "training_executed": False,
              "feedback_source": "explicit_synthetic_message_no_docker_in_this_script",
              "model_generate_calls": 2, "actions": [first, second], "input_integrity": unchanged,
              "rl_training_ready": False}
    (output / "smoke_result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                       allow_nan=False) + "\n", encoding="utf-8")
    policy.close()
    print(json.dumps({"ok": True, "model_generate_calls": 2,
                      "prompt_tokens": [first["prompt_tokens"], second["prompt_tokens"]],
                      "completion_tokens": [first["completion_tokens"], second["completion_tokens"]]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
