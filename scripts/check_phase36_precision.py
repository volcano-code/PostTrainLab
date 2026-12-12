"""Independent CUDA FP32 acceptance. Never authorizes the BF16 experiment."""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo), str(repo / "src")]

from posttrainlab.cli import code_checkout
from posttrainlab.code_eval import _write_json
from posttrainlab.generation import _load_runtime, validate_generated_tokens
from posttrainlab.gpu_runtime import ROOT, gpu_doctor, probe_logprob_kernel
from posttrainlab.preferences import checked_sft_source, _sampling_config
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.training_run import _read, _input_changes

WINDOWS = ((23, 25), (62, 66), (126, 130))
PROFILES = {
    "generation": "runtime",
    "preferences": "runtime",
    "sft_pilot": "sft",
    "grpo_train": "grpo",
    "dpo_train": "dpo",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def profile(name):
    if name == "one":
        cfg = profile("sft_pilot")
        cfg["name"] = "phase36-independent-fp32-one-step"
        cfg["sft"]["max_steps"] = 1
        return cfg
    cfg = _read(ROOT / "configs" / ("qwen35_2b_" + name + ".json"))
    section = cfg[PROFILES[name]]
    require(
        section["device"] == "cuda" and section["dtype"] == "bfloat16", "source precision changed"
    )
    section["dtype"] = "float32"
    if "name" in cfg:
        cfg["name"] += "-cuda-fp32"
    return cfg


def valid_positions(rows):
    return [(r["start"], r["length"]) for r in rows] == [
        (a, i) for a, b in WINDOWS for i in range(a, b + 1)
    ] and all(
        r["finite"] is True
        and r["top1_match"] is True
        and r["violations"] == 0
        and r["vocabulary"] == 248320
        and math.isfinite(r["max_abs"])
        and 0 <= r["tv"] <= 0.02
        for r in rows
    )


def positions(model, ids):
    import torch

    x = torch.tensor([ids], device="cuda", dtype=torch.long)
    mask = torch.ones_like(x)
    rows = []
    for a, b in WINDOWS:
        state = model(
            input_ids=x[:, : a - 1],
            attention_mask=mask[:, : a - 1],
            use_cache=True,
            logits_to_keep=1,
        )
        for n in range(a, b + 1):
            full = model(
                input_ids=x[:, :n], attention_mask=mask[:, :n], use_cache=False, logits_to_keep=1
            ).logits[:, -1]
            require(state.cache is not None, "no cache")
            state = model(
                input_ids=x[:, n - 1 : n],
                attention_mask=mask[:, :n],
                cache=state.cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cached = state.logits[:, -1]
            require(
                full.dtype == cached.dtype == torch.float32 and full.shape == cached.shape,
                "wrong logit precision",
            )
            require(torch.isfinite(full).all() and torch.isfinite(cached).all(), "nonfinite logits")
            rows.append(
                dict(
                    start=a,
                    length=n,
                    finite=True,
                    vocabulary=full.numel(),
                    top1_match=bool(full.argmax() == cached.argmax()),
                    max_abs=float((full - cached).abs().max()),
                    violations=int((~torch.isclose(full, cached, atol=0.02, rtol=0.02)).sum()),
                    tv=float(
                        (full.double().softmax(-1) - cached.double().softmax(-1)).abs().sum() / 2
                    ),
                )
            )
    return rows


def check(root, stage):
    import torch

    head, dirty = code_checkout()
    require(head and not dirty, "clean commit required")
    env = gpu_doctor()
    require(env["ok"], env.get("errors"))
    kernel = probe_logprob_kernel(precision="float32")
    require(kernel["ok"] and kernel["triton_selected"], "CUDA FP32 gradient mismatch")
    training = root / ("gate/sft" if stage == "gate" else "sft")
    run = training / "training_run.json"
    reload = training / "reload_verification.json"
    cfg = profile("preferences")
    trained = _read(run)["trainer_result"]
    expected = profile("one" if stage == "gate" else "sft_pilot")
    require(
        trained["config"] == expected
        and trained["global_step"] == expected["sft"]["max_steps"]
        and trained["model"]["injected_fixture"] is False
        and trained["validation"]["finite_nonzero_gradient_observed"]
        and trained["cost"]["gpu_memory"]["measured"],
        "incomplete real FP32 training",
    )
    adapter, identity, files = checked_sft_source(run, reload, cfg["model"], cfg["runtime"])
    require(
        _read(reload)["runtime"]["float32_matmul_precision"] == "highest"
        and torch.get_float32_matmul_precision() == "highest"
        and not torch.backends.cuda.matmul.allow_tf32,
        "expected full FP32",
    )
    stock = root / "stock/generation.json"
    files[stock] = file_sha256(stock)
    reference = _read(stock)
    require(
        reference["device"] == "cuda"
        and reference["dtype"] == "bfloat16"
        and reference["cache_tolerances"] == {"atol": 0.02, "rtol": 0.02}
        and reference["cache_logits_finite"],
        "no original GPU contrast",
    )
    model, tok, seconds = _load_runtime(
        {**cfg, "generation": {"seed": cfg["sampling"]["seed"]}}, adapter, None, None
    )
    require(
        {p.dtype for p in model.parameters()} == {torch.float32}
        and not any(p.requires_grad for p in model.parameters()),
        "wrong or mutable sampling weights",
    )
    require(
        list(model.config.layer_types)
        == ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6,
        "unexpected architecture",
    )
    require(sum(hasattr(m, "lora_A") for m in model.modules()) == 24, "adapter coverage")
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Write a Python function that adds one to an integer."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    require(
        prompt == reference["prompt_input_ids"]
        and len(prompt) == 23
        and len(reference["completion_input_ids"]) == 3,
        "unscored prompt changed",
    )
    short = {**cfg["sampling"], "max_new_tokens": 3}
    decode, resolved, eos = _sampling_config(model, tok, short)
    samples = []
    with torch.inference_mode():
        rows = positions(model, (prompt + reference["completion_input_ids"]) * 6)
        x = torch.tensor([prompt], device="cuda", dtype=torch.long)
        for _ in range(2):
            torch.manual_seed(short["seed"])
            result = model.generate(
                input_ids=x, attention_mask=torch.ones_like(x), generation_config=decode
            )
            ids, _ = validate_generated_tokens(result[0].tolist(), prompt, 3, eos)
            samples.append(ids)
    require(
        not _input_changes(files)
        and checked_sft_source(run, reload, cfg["model"], cfg["runtime"])[1] == identity
        and code_checkout() == (head, False),
        "artifact drift",
    )
    report = dict(
        kind="cuda_fp32_sampling_probe",
        stage=stage,
        ok=valid_positions(rows) and samples[0] == samples[1] and len(samples[0]) == 3,
        profile=cfg["runtime"],
        cache_tolerances=reference["cache_tolerances"],
        bf16_certified=False,
        original_bf16_match=reference["cached_logits_match"],
        positions=rows,
        original_bf16_max_abs=reference["cache_max_absolute_error"],
        max_tv=0.02,
        independent_reload_sha256=file_sha256(reload),
        reloaded_max_abs=_read(reload)["max_absolute_error"],
        training_run_sha256=file_sha256(run),
        adapter_sha256=identity["sha256"],
        model=cfg["model"],
        fixed_seed_samples=samples,
        seed=short["seed"],
        resolved_short_sha256=canonical_sha256(resolved),
        sampling_profile_sha256=canonical_sha256(cfg),
        benchmark_tasks=0,
        environment_ok=env["ok"],
        kernel=kernel,
        code_revision=head,
        model_load_seconds=seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    report["probe_id"] = canonical_sha256(report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage", choices=["init", "gate", "sft"], required=True)
    args = p.parse_args()
    if args.stage == "init":
        path = args.root / "config"
        path.mkdir(parents=True, exist_ok=False)
        for key in (*PROFILES, "one"):
            _write_json(path / (key + ".json"), profile(key))
    else:
        out = check(args.root.resolve(), args.stage)
        _write_json(args.root / (args.stage + "_precision.json"), out)
        print(out["probe_id"], out["ok"], max(r["max_abs"] for r in out["positions"]))
        raise SystemExit(0 if out["ok"] else 2)
