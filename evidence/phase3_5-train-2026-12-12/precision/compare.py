"""CPU-only diagnostic. Every patch is temporary within this probe process."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F
import transformers
import peft
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase3_4-train-2026-12-12/precision"))
from diagnose import validate, sha, metric


def no_amp(fn):
    def call(*args, **kwargs):
        with torch.autocast("cpu", enabled=False):
            return fn(*args, **kwargs)

    return call


def fp32_attention(fn):
    def call(q, k, v, *args, **kwargs):
        with torch.autocast("cpu", enabled=False):
            return fn(q.float(), k.float(), v.float(), *args, **kwargs).to(q.dtype)

    return call


@torch.inference_mode()
def measure(model, ids, amp):
    x = torch.tensor([ids], dtype=torch.long)
    mask = torch.ones_like(x)
    start = time.perf_counter()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        full = model(input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=1).logits
        pref = model(
            input_ids=x[:, :-1], attention_mask=mask[:, :-1], use_cache=True, logits_to_keep=1
        )
        cached = model(
            input_ids=x[:, -1:],
            attention_mask=mask,
            use_cache=True,
            logits_to_keep=1,
            cache=pref.cache,
        ).logits
    if not torch.isfinite(full).all() or not torch.isfinite(cached).all():
        raise RuntimeError("non-finite logits")
    return dict(
        length=len(ids), seconds=time.perf_counter() - start, **metric(full, cached, logits=True)
    )


def weight_only(model):
    """Expand activations and small tensors, preserving large dense matrices in BF16."""
    for name, p in model.named_parameters():
        if p.dtype == torch.bfloat16 and (
            p.ndim != 2 or min(p.shape) < 128 or "embed_tokens" in name
        ):
            if "embed_tokens" not in name:
                p.data = p.data.float()
    for mod in model.modules():
        for key, buf in mod.named_buffers(recurse=False):
            if buf.dtype == torch.bfloat16:
                setattr(mod, key, buf.float())


def projection(orig_linear, dense_bf16):
    def call(x, weight, bias=None):
        if weight.dtype != torch.bfloat16:
            return orig_linear(x, weight, bias)
        if dense_bf16 and weight.shape[0] < 100000:
            return orig_linear(
                x.bfloat16(), weight, None if bias is None else bias.bfloat16()
            ).float()
        return orig_linear(x.float(), weight.float(), None if bias is None else bias.float())

    return call


def run(root):
    conf, probe = validate(root)
    spec = conf["model"]
    base = (
        Path(os.environ["HF_HOME"])
        / "hub"
        / ("models--" + spec["id"].replace("/", "--"))
        / "snapshots"
        / spec["revision"]
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(base),
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        use_safetensors=True,
        use_kernels=False,
        attn_implementation="sdpa",
    )
    model = peft.PeftModel.from_pretrained(
        model,
        str(root / "sft/model"),
        local_files_only=True,
        is_trainable=False,
        use_safetensors=True,
    ).eval()
    result = dict(
        benchmark_tasks=0,
        diagnostic_only=True,
        sampling_validated=False,
        gpu_gate_modified=False,
        model_artifact_identity=probe["model_artifact_identity"],
        script_sha256=sha(__file__),
        transformers=transformers.__version__,
        torch=torch.__version__,
        peft=peft.__version__,
        implementation=sha(qwen.__file__),
        decision_ids=probe["completion_input_ids"],
        tolerance=probe["cache_tolerances"],
        cases={},
    )
    orig = (
        qwen.torch_chunk_gated_delta_rule,
        qwen.torch_recurrent_gated_delta_rule,
        F.scaled_dot_product_attention,
    )
    original_linear = F.linear
    original_embedding = F.embedding

    def embed(*a, **kw):
        return original_embedding(*a, **kw).float()

    for name in [
        "stock",
        "delta_fp32",
        "recurrent_fp32",
        "attention_fp32",
        "both_fp32",
        "recurrent_attention_fp32",
        "mixed_dense",
        "mixed_recurrent",
        "weight_only",
        "weight_recurrent",
    ]:
        expanded = name.startswith(("mixed", "weight"))
        if name == "mixed_dense":
            weight_only(model)
            result["weight_elements"] = {
                str(t): sum(p.numel() for p in model.parameters() if p.dtype == t)
                for t in (torch.bfloat16, torch.float32)
            }

        with ExitStack() as scope:
            if expanded:
                scope.enter_context(
                    patch.object(F, "linear", projection(original_linear, name.startswith("mixed")))
                )
                scope.enter_context(patch.object(F, "embedding", embed))
                if name.endswith("recurrent"):
                    scope.enter_context(patch.object(qwen, "torch_chunk_gated_delta_rule", orig[1]))
            elif name not in ("stock", "attention_fp32"):
                scope.enter_context(
                    patch.object(
                        qwen,
                        "torch_chunk_gated_delta_rule",
                        no_amp(orig[1] if name.startswith("recurrent") else orig[0]),
                    )
                )
                scope.enter_context(
                    patch.object(qwen, "torch_recurrent_gated_delta_rule", no_amp(orig[1]))
                )
            if name in ("attention_fp32", "both_fp32", "recurrent_attention_fp32"):
                scope.enter_context(
                    patch.object(F, "scaled_dot_product_attention", fp32_attention(orig[2]))
                )
            rows = result["cases"][name] = []
            for i in range(3):
                ids = probe["prompt_input_ids"] + probe["completion_input_ids"][:i]
                rows.append(measure(model, ids, not expanded))
                print(
                    name,
                    i,
                    rows[-1]["n_errors"],
                    rows[-1]["max_abs"],
                    round(rows[-1]["tv"], 6),
                    flush=True,
                )
        if (
            (
                qwen.torch_chunk_gated_delta_rule,
                qwen.torch_recurrent_gated_delta_rule,
                F.scaled_dot_product_attention,
            )
            != orig
            or F.linear != original_linear
            or F.embedding != original_embedding
        ):
            raise RuntimeError("temporary patch not restored")
    validate(root)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = run(args.run.resolve())
    with args.output.open("x") as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)
