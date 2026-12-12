"""Unscored CPU cache stress test with fixed tokens and one cache per window."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import peft
import torch
from torch.nn import functional as F
import transformers

from compare import metric, validate, sha, weight_only


def tiled(fn, stats):
    """Stream dense weights through FP32 in row blocks. No autocast or dtype change on disk."""

    def call(x, weight, bias=None):
        if weight.dtype != torch.bfloat16:
            return fn(x, weight, bias)
        block = 4096
        rows = []
        for start in range(0, len(weight), block):
            w = weight[start : start + block].float()
            stats["peak_single_weight_block_bytes"] = max(
                stats["peak_single_weight_block_bytes"], w.numel() * w.element_size()
            )
            b = None if bias is None else bias[start : start + block].float()
            rows.append(fn(x.float(), w, b))
            del w
        return torch.cat(rows, dim=-1)

    return call


def digest(path):
    files = {f.relative_to(path).as_posix(): sha(f) for f in path.rglob("*") if f.is_file()}
    return hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@torch.inference_mode()
def window(model, ids, start, stop, amp):
    x = torch.tensor([ids], dtype=torch.long)
    mask = torch.ones_like(x)
    rows = []
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        state = model(
            input_ids=x[:, : start - 1],
            attention_mask=mask[:, : start - 1],
            use_cache=True,
            logits_to_keep=1,
        )
        for n in range(start, stop + 1):
            t = time.perf_counter()
            full = model(
                input_ids=x[:, :n], attention_mask=mask[:, :n], use_cache=False, logits_to_keep=1
            ).logits
            state = model(
                input_ids=x[:, n - 1 : n],
                attention_mask=mask[:, :n],
                use_cache=True,
                cache=state.cache,
                logits_to_keep=1,
            )
            if not torch.isfinite(full).all() or not torch.isfinite(state.logits).all():
                raise ValueError("non-finite results")
            rows.append(
                dict(
                    length=n,
                    cache_start=start - 1,
                    **metric(full, state.logits, logits=True),
                    seconds=time.perf_counter() - t,
                )
            )
    return rows


def main(root, library):
    conf, probe = validate(root)
    check = json.loads((Path(__file__).resolve().parents[1] / "input_check.json").read_bytes())
    spec = conf["model"]
    base = (
        Path(os.environ["HF_HOME"])
        / "hub"
        / ("models--" + spec["id"].replace("/", "--"))
        / "snapshots"
        / spec["revision"]
    )
    ids = (probe["prompt_input_ids"] + probe["completion_input_ids"]) * 6
    stats = dict(peak_single_weight_block_bytes=0)
    out = dict(
        diagnostic_only=True,
        sampling_executed=False,
        gpu_gate_modified=False,
        benchmark_tasks=0,
        script_sha256=sha(__file__),
        compare_sha256=sha(Path(__file__).with_name("compare.py")),
        sequence_sha256=hashlib.sha256(bytes(str(ids), encoding="utf8")).hexdigest(),
        tolerance=probe["cache_tolerances"],
        cases={},
        stats=stats,
    )
    original = F.linear, F.embedding

    def embed(*a, **kw):
        return original[1](*a, **kw).float()

    for key, path, expected in [
        ("canary", root / "sft/model", probe["model_artifact_identity"]),
        ("pilot", library, check["adapter_sha256"]),
    ]:
        if digest(path) != expected:
            raise ValueError("wrong adapter")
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
            model, str(path), local_files_only=True, is_trainable=False, use_safetensors=True
        ).eval()
        record = out["cases"][key] = dict(adapter_sha256=expected)
        for case in ("stock", "tiled"):
            rows = record[case] = []
            with ExitStack() as ctx:
                if case == "tiled":
                    weight_only(model)
                    ctx.enter_context(patch.object(F, "linear", tiled(original[0], stats)))
                    ctx.enter_context(patch.object(F, "embedding", embed))
                for start, stop in ((23, 25), (62, 66), (126, 130)):
                    rows.extend(window(model, ids, start, stop, case == "stock"))
                    print(
                        key,
                        case,
                        start,
                        sum(r["n_errors"] for r in rows),
                        max(r["max_abs"] for r in rows),
                        flush=True,
                    )
            if (F.linear, F.embedding) != original:
                raise ValueError("patch persisted")
        if digest(path) != expected:
            raise ValueError("adapter drift")
        del model
    validate(root)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "library", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    results = main(args.run, args.library)
    with args.output.open("x") as f:
        print(json.dumps(results, allow_nan=False, indent=2), file=f)
