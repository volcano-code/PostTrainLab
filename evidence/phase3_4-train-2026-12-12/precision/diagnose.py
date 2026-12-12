"""Offline CPU-only numerical diagnostic on the frozen, unscored 3-token canary.

No benchmark or training data, sampling, model changes on disk or threshold changes.
For each prefix independently compare full forward vs fresh prefill plus one decode.
A profiler observes the exact first GatedDeltaNet call inputs; replay happens after
the model calls and does not patch the model or any library function.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

if os.getenv("CUDA_VISIBLE_DEVICES") != "" or "POSTTRAINLAB_ALLOCATOR_FRACTION" in os.environ:
    raise RuntimeError("Run via run.sh with CUDA hidden and the allocator override unset")
if os.getenv("HF_HUB_OFFLINE") != "1" or os.getenv("USE_HUB_KERNELS") != "NO":
    raise RuntimeError("Offline execution without Hub kernels required")
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

import torch
import peft
import transformers
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
GENERATION = "c49c7f87b7a79d574bd613250cbea15b9218642b499a44a06406e9b10c904c03"
CONFIG = "fdfaac7d24d44db349ac3205f6c44e05ecc88606f06a7f54cd7826755b22fa47"
RELOAD = "49e2aea53a5e3b1f06e9eaf2aac420e2457697f35b94e037d2d3fd2999f44153"
KEYS = ("query", "key", "value", "g", "beta")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(root):
    def checked(name, expected):
        if sha(root / name) != expected:
            raise ValueError(f"unexpected artifact {name}")
        return json.loads((root / name).read_bytes())
    probe = checked("generation.json", GENERATION)
    conf = checked("canary_config.json", CONFIG)
    reload = checked("sft/reload_verification.json", RELOAD)
    adapter = root / "sft/model"
    files = {f.relative_to(adapter).as_posix(): sha(f) for f in adapter.rglob("*") if f.is_file()}
    aid = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if not (reload["ok"] and reload["numerical_match"] and conf["sft"]["max_steps"] == 1
            and aid == reload["model_artifact_identity"] == probe["model_artifact_identity"]
            and probe["cache_tolerances"] == {"rtol": 0.02, "atol": 0.02}):
        raise ValueError("adapter or canary mismatch")
    return conf, probe


def metric(x, y, *, logits=False):
    if x.shape != y.shape or x.device.type != "cpu" or y.device.type != "cpu":
        raise ValueError("CPU shape mismatch")
    a, b = x.flatten().double(), y.flatten().double()
    delta = a - b
    m = dict(max_abs=delta.abs().max().item(), relative_l2=(delta.norm()/a.norm().clamp_min(1e-30)).item(),
             changed=int((a != b).sum()), n_errors=int((~torch.isclose(a, b, atol=.02, rtol=.02)).sum()))
    if logits:
        m.update(top1=[int(a.argmax()), int(b.argmax())], vocab_size=a.numel(),
                 tv=((a.softmax(0) - b.softmax(0)).abs().sum()/2).item(),
                 rms=delta.square().mean().sqrt().item())
    return m


class Trace:
    """Read only the first rule input and final-position vectors at module boundaries."""
    def __init__(self, model):
        body = model.get_base_model().model
        self.hooks = []
        self.rule = None
        self.vectors = {}
        self.watch("embedding", body.embed_tokens)
        first = body.layers[0]
        self.watch("input_norm", first.input_layernorm)
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
            self.watch(name, getattr(first.linear_attn, name))
        self.hooks.append(first.linear_attn.norm.register_forward_pre_hook(self.core))
        self.watch("attention", first.linear_attn)
        self.watch("mlp", first.mlp)
        for i, layer in enumerate(body.layers):
            self.watch(f"layer_{i}", layer)
        self.watch("output_norm", body.norm)

    def watch(self, name, mod):
        def hook(module, inputs, out):
            self.vectors[name] = out[:, -1].clone()
        self.hooks.append(mod.register_forward_hook(hook))

    def core(self, mod, inputs):
        heads = self.rule["value"].shape[2]
        self.vectors["delta_output"] = inputs[0][-heads:].clone()
        self.vectors["gate"] = inputs[1][-heads:].clone()

    def profile(self, frame, event, arg):
        if event == "call" and frame.f_code.co_name in (
                "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            if frame.f_globals.get("__name__") == qwen.__name__:
                self.rule = {k: frame.f_locals[k].clone() for k in KEYS}
                self.rule["kind"] = frame.f_code.co_name
                sys.setprofile(None)

    def forward(self, model, x, length, **kwargs):
        self.rule, self.vectors = None, {}
        sys.setprofile(self.profile)
        try:
            out = model(input_ids=x, attention_mask=torch.ones(1, length, dtype=x.dtype),
                        logits_to_keep=1, **kwargs)
        finally:
            sys.setprofile(None)
        if self.rule is None:
            raise RuntimeError("expected Transformers torch fallback")
        return out, self.vectors, self.rule


def replay(rule, amp):
    """Same numerical Q/K/V, decay and beta on both paths, including the full prefill."""
    args = {k: rule[k] for k in KEYS}
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        full = qwen.torch_chunk_gated_delta_rule(**args, use_qk_l2norm_in_kernel=True)[0]
        _, state = qwen.torch_chunk_gated_delta_rule(
            **{k: v[:, :-1] for k, v in args.items()}, use_qk_l2norm_in_kernel=True, output_final_state=True)
        single, _ = qwen.torch_recurrent_gated_delta_rule(
            **{k: v[:, -1:] for k, v in args.items()}, initial_state=state, use_qk_l2norm_in_kernel=True)
    return full[0, -1], single[0, -1]


def measure(model, trace, ids, amp):
    x = torch.tensor([ids])
    n = len(ids)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
        full, fa, fr = trace.forward(model, x, n, use_cache=False)
        prefix, _, pr = trace.forward(model, x[:, :-1], n-1, use_cache=True)
        cached, ca, cr = trace.forward(model, x[:, -1:], n, use_cache=True, cache=prefix.cache)
    if not (fr["kind"] == pr["kind"] == "torch_chunk_gated_delta_rule"
            and cr["kind"] == "torch_recurrent_gated_delta_rule"):
        raise RuntimeError("unexpected DeltaNet execution paths")
    joined = {k: metric(fr[k], torch.cat([pr[k], cr[k]], dim=1)) for k in KEYS}
    a, b = replay(fr, amp)
    c, d = replay(fr, False)
    details = {"prefix_length": n, "logits": metric(full.logits, cached.logits, logits=True),
               "layer0_delta_inputs_full_vs_joined": joined,
               "layer0_same_input_rule_replay": {
                   "full_vs_cached": metric(a, b), "disable_autocast_full_vs_cached": metric(c, d),
                   "replay_vs_observed_full": metric(a, fa["delta_output"]),
                   "replay_vs_observed_cached": metric(b, ca["delta_output"])},
               "last_position": {k: metric(v, ca[k]) for k, v in fa.items()}}
    for field in ("changed", "n_errors"):
        details["first_hidden_with_" + field] = next(
            (k for k in fa if k.startswith("layer_") and details["last_position"][k][field]), None)
    return details


@torch.inference_mode()
def run(root):
    conf, probe = validate(root)
    spec = conf["model"]
    base = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + spec["id"].replace("/", "--")) / "snapshots" / spec["revision"]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(base), local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        use_safetensors=True, use_kernels=False, attn_implementation="sdpa")
    model = peft.PeftModel.from_pretrained(model, str(root / "sft/model"), local_files_only=True,
                                          is_trainable=False, use_safetensors=True).eval()
    if any(p.device.type != "cpu" for p in model.parameters()) or model.use_kernels:
        raise RuntimeError("requires CPU-only inference without kernels")
    result = dict(diagnostic_only=True, benchmark_tasks=0, sampling_validated=False,
                  gpu_gate_modified=False, model_artifact_identity=probe["model_artifact_identity"],
                  model=spec, generation_sha256=GENERATION, script_sha256=sha(__file__),
                  cache_tolerances=probe["cache_tolerances"], decisions=probe["completion_input_ids"],
                  environment=dict(torch=str(torch.__version__), transformers=transformers.__version__,
                                   peft=peft.__version__, threads=torch.get_num_threads(),
                                   transformer_source_sha256=sha(qwen.__file__)),
                  layer_types=probe["layer_types"], cases={})
    trace = Trace(model)
    for name, amp in (("bf16_autocast", True), ("bf16_no_autocast", False), ("fp32", False)):
        if name == "fp32":
            model.float()
        rows = result["cases"][name] = []
        for step in range(3):
            ids = probe["prompt_input_ids"] + probe["completion_input_ids"][:step]
            row = measure(model, trace, ids, amp)
            rows.append(row)
            print(name, step, row["logits"], row["first_hidden_with_n_errors"],
                  "RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
    for hook in trace.hooks:
        hook.remove()
    validate(root)
    result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["artifact_inputs_unchanged"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.dumps(run(args.run.resolve()), indent=2, allow_nan=False)
    with args.output.open("x") as f:
        print(data, file=f)
