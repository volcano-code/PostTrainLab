"""Check the pinned Qwen tokenizer on three repair turns, with no weights or data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from posttrainlab.code_eval import _write_json
from posttrainlab.repair_history import history_identity
from posttrainlab.repair_policy import prepare_repair_prompt


def check(tokenizer) -> dict:
    prompt = [{"role": "system", "content": "Return only Python."},
              {"role": "user", "content": "Write an identity function."}]
    before = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False, return_dict=False)
    if before != prepare_repair_prompt(prompt, tokenizer, 4096):
        raise ValueError("repair serialization changed the first prompt")
    sizes = []
    for program in ("def f(x): return 0", "", 'def f(x): return "</think>"'):
        second = prompt + [{"role": "assistant", "content": program},
                           {"role": "user", "content": "Public tests failed. Please retry."}]
        third = second + [{"role": "assistant", "content": "def f(x): return 1"},
                          {"role": "user", "content": "Public tests failed. Please retry."}]
        ids = prepare_repair_prompt(second, tokenizer, 4096)
        final = prepare_repair_prompt(third, tokenizer, 4096)
        if ids[:len(before)] != before or final[:len(ids)] != ids or program not in tokenizer.decode(final):
            raise ValueError("completed history or Python source was altered")
        sizes.append([len(before), len(ids), len(final)])
    return {**history_identity(tokenizer.get_chat_template()), "ok": True, "cases": len(sizes), "prompt_tokens": sizes, "model_weights_loaded": False,
            "chat_template_sha256": hashlib.sha256(tokenizer.get_chat_template().encode()).hexdigest(),
            "model_quality_evaluated": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    model = json.loads(Path("configs/qwen35_2b_repair_generation.json").read_text())["model"]
    tokenizer = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"], trust_remote_code=False)
    result = {**check(tokenizer), "model": model}
    _write_json(args.output, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
