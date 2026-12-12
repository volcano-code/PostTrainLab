"""A distinct Phase 3.2 DEV diagnostic. Never certifies full BF16-logit parity."""

from __future__ import annotations

import math


MAX_TV = 0.02
FP32_MAX_ABS = 1e-4


def check_greedy_probe(report: dict) -> bool:
    """Recheck all three generated decisions against both independent paths."""
    tokens = report.get("completion_input_ids")
    prompt = report.get("prompt_input_ids")
    rows = report.get("greedy_steps")
    if (report.get("kind") != "qwen35_greedy_dev_probe" or report.get("generation_use_cache") is not True
            or report.get("cache_logits_finite") is not True or type(report.get("cached_logits_match")) is not bool
            or not isinstance(prompt, list) or len(prompt) < 2 or not isinstance(tokens, list) or len(tokens) != 3
            or not isinstance(rows, list) or len(rows) != 3):
        return False
    for i, (token, row) in enumerate(zip(tokens, rows, strict=True)):
        if (type(token) is not int or token < 0 or not isinstance(row, dict) or row.get("finite") is not True
                or row.get("prefix_length") != len(prompt) + i):
            return False
        for key in ("full_bf16", "cached_bf16", "full_fp32", "cached_fp32"):
            if type(row.get(key)) is not int or row[key] != token:
                return False
        for key, limit in (("fp32_max_abs", FP32_MAX_ABS), ("bf16_tv", MAX_TV)):
            x = row.get(key)
            if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= limit:
                return False
    return True


def logits_pair(model, inputs):
    """Compare a full pass to incremental decoding from an independent prefill."""
    import torch

    full = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False,
                 logits_to_keep=1).logits[:, -1].float()
    prefill = model(input_ids=inputs[:, :-1], attention_mask=torch.ones_like(inputs[:, :-1]),
                    use_cache=True, logits_to_keep=1)
    if prefill.cache is None:
        raise ValueError("hybrid attention prefill did not return a cache")
    cached = model(input_ids=inputs[:, -1:], attention_mask=torch.ones_like(inputs),
                   cache=prefill.cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()
    return full, cached, type(prefill.cache).__name__


def measure_steps(model, prompt: list[int], completion: list[int]) -> list[dict]:
    """Consume this isolated worker's model. Promote the same saved weights on CPU."""
    import torch

    if len(completion) != 3:
        raise ValueError("the fixed DEV probe requires all three greedy decisions")
    rows = []
    with torch.inference_mode():
        for device in ("cuda", "cpu"):
            if device == "cpu":
                torch.set_num_threads(min(8, torch.get_num_threads()))
                model.cpu()
                torch.cuda.empty_cache()
                model.float()
            for i in range(3):
                ids = torch.tensor([prompt + completion[:i]], device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    a, b, _ = logits_pair(model, ids)
                a, b = a.cpu().double(), b.cpu().double()
                if not (torch.isfinite(a).all().item() and torch.isfinite(b).all().item()):
                    raise ValueError("nonfinite logits in greedy DEV diagnostic")
                error = (a - b).abs().max().item()
                if device == "cuda":
                    tv = (a.softmax(-1) - b.softmax(-1)).abs().sum().item() / 2
                    rows.append(dict(prefix_length=len(prompt) + i, full_bf16=a.argmax().item(),
                                     cached_bf16=b.argmax().item(), bf16_tv=tv, bf16_max_abs=error))
                else:
                    rows[i].update(full_fp32=a.argmax().item(), cached_fp32=b.argmax().item(),
                                   fp32_max_abs=error, finite=True)
    return rows
