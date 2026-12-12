"""A bounded real-checkpoint GPU canary before the full four-policy experiment.

The canary performs one optimizer update with the admitted SFT data and original
microbatch/accumulation settings.  Its adapter is discarded by the experiment:
every research policy still starts from the declared checkpoint.  DPO/GRPO
memory fit and quality remain unverified by this smaller prerequisite.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .greedy_dev import FP32_MAX_ABS, MAX_TV, check_greedy_probe, logits_pair, measure_steps
from .gpu_runtime import CUDA_LOCK, ROOT, gpu_doctor, probe_logprob_kernel
from .provenance import file_sha256
from .sft import validate_sft_config
from .training_run import _input_changes, _postflight, _read_hashed


_MODEL = {"id": "Qwen/Qwen3.5-2B", "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc"}


def canary_config(source: dict) -> dict:
    errors = validate_sft_config(source)
    if errors:
        raise ValueError("; ".join(errors))
    if any(source["model"].get(key) != value for key, value in _MODEL.items()):
        raise ValueError("this canary is bound to the pinned Qwen3.5-2B checkpoint")
    if source["sft"]["device"] != "cuda" or source["sft"]["dtype"] != "bfloat16":
        raise ValueError("canary requires the actual CUDA bfloat16 SFT profile")
    if (source["sft"]["lora"].get("enabled") is not True
            or source["sft"]["lora"].get("target_modules") != ["q_proj", "k_proj", "v_proj", "o_proj"]):
        raise ValueError("canary expects the declared attention-projection LoRA design")
    config = copy.deepcopy(source)
    config["name"] = "qwen35-2b-gpu-one-update-canary"
    config["sft"]["max_steps"] = 1
    return config


def _write(path: Path, report: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def validate_canary_results(environment: dict, kernel: dict, sft: dict,
                            reload: dict, generation: dict, *, greedy_dev: bool = False) -> list[str]:
    """No partial/fixture report can promote this bounded canary to success."""
    errors = []
    if environment.get("kind") != "cuda_environment_check" or environment.get("ok") is not True:
        errors.append("CUDA environment gate did not pass")
    if (kernel.get("kind") != "trl_chunked_logprob_numerical_probe" or kernel.get("ok") is not True
            or kernel.get("device") != "cuda" or kernel.get("dtype") != "bfloat16"
            or kernel.get("triton_selected") is not True):
        errors.append("actual CUDA bfloat16 Triton forward/backward probe did not pass")
    trained = sft.get("trainer_result", {})
    if (sft.get("kind") != "sft_launch" or sft.get("ok") is not True
            or sft.get("training_executed") is not True or sft.get("check_only") is not False
            or trained.get("global_step") != 1 or trained.get("evidence_level") != "real_data_sft"
            or trained.get("model", {}).get("injected_fixture") is not False
            or trained.get("validation", {}).get("finite_nonzero_gradient_observed") is not True
            or trained.get("cost", {}).get("gpu_memory", {}).get("measured") is not True):
        errors.append("real-checkpoint one-update SFT with measured CUDA memory did not pass")
    if (reload.get("ok") is not True or reload.get("independent_process") is not True
            or reload.get("numerical_match") is not True
            or reload.get("trainable_parameter_bytes_match") is not True
            or reload.get("runtime", {}).get("device") != "cuda"
            or reload.get("runtime", {}).get("dtype") != "bfloat16"):
        errors.append("independent CUDA adapter reload did not pass")
    valid_cache = (check_greedy_probe(generation) if greedy_dev else
                   generation.get("kind") == "qwen35_gpu_cache_probe" and generation.get("cached_logits_match") is True)
    if (not valid_cache or generation.get("ok") is not True
            or generation.get("device") != "cuda" or generation.get("dtype") != "bfloat16"
            or generation.get("artifact_inputs_unchanged") is not True):
        errors.append("verified saved policy cache/generation probe did not pass")
    return errors


def _saved_policy_probe(config_path: Path, training_run: Path, reload_report: Path, *,
                        greedy_dev: bool = False) -> dict:
    import torch
    from .generation import _decode_configs, _generation_adapter, _load_runtime

    config, config_hash = _read_hashed(config_path)
    inference = {"schema_version": 1, "model": config["model"],
                 "runtime": {"device": "cuda", "dtype": "bfloat16"},
                 "generation": {"do_sample": False, "max_new_tokens": 3,
                                "max_prompt_tokens": config["sft"]["max_length"],
                                "seed": config["sft"]["seed"], "enable_thinking": False},
                 "sft_run": str(training_run), "sft_reload": str(reload_report)}
    adapter, identity, tracked = _generation_adapter(inference, config_path)
    tracked[config_path] = config_hash
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer, load_seconds = _load_runtime(inference, adapter, None, None)
    expected_layers = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6
    if type(model.get_base_model()).__name__ != "Qwen3_5ForCausalLM" or model.config.layer_types != expected_layers:
        raise ValueError("actual checkpoint did not load the expected 24-layer Qwen3.5 language backbone")
    lora_modules = [name for name, module in model.named_modules() if hasattr(module, "lora_A")]
    targets = config["sft"]["lora"]["target_modules"]
    coverage = {target: [name for name in lora_modules if name.rsplit(".", 1)[-1] == target] for target in targets}
    if any(len(names) != 6 for names in coverage.values()) or len(lora_modules) != 24:
        raise ValueError("actual LoRA coverage differs from six full-attention layers and 24 projection modules")
    # A fixed diagnostic prompt, never a scored test task. No generated code is executed.
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a Python function that adds one to an integer."}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    if not isinstance(prompt, list) or not 2 <= len(prompt) <= config["sft"]["max_length"]:
        raise ValueError("diagnostic chat template produced an invalid prompt length")
    inputs = torch.tensor([prompt], device="cuda", dtype=torch.long)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        full, cached, cache_class = logits_pair(model, inputs)
        decode, resolved_decode, _ = _decode_configs(model, tokenizer, 3)
        emitted = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=decode)
    torch.cuda.synchronize()
    if emitted.shape[0] != 1 or not torch.equal(emitted[:, :inputs.shape[1]], inputs):
        raise ValueError("generation changed the original diagnostic prompt")
    completion = emitted[0, inputs.shape[1]:].tolist()
    finite = bool(torch.isfinite(full).all().item() and torch.isfinite(cached).all().item())
    cache_match = finite and bool(torch.allclose(full, cached, atol=.02, rtol=.02))
    steps = measure_steps(model, prompt, completion) if greedy_dev else None
    changes = _input_changes(tracked)
    _generation_adapter(inference, config_path)  # Also catch files added to complete inventories.
    result = {
        "schema_version": 1, "kind": "qwen35_gpu_cache_probe",
        "ok": cache_match and 1 <= len(completion) <= 3 and not changes,
        "device": "cuda", "dtype": "bfloat16", "model_class": type(model.get_base_model()).__name__,
        "layer_types": list(model.config.layer_types), "lora_coverage": coverage,
        "linear_attention_lora_modules": 0,
        "delta_backend_policy": "Torch fallback; native fla/causal_conv1d forbidden by the environment gate",
        "attention_implementation": model.config._attn_implementation, "hub_kernels": model.use_kernels,
        "prompt_input_ids": prompt, "completion_input_ids": completion,
        "cache_class": cache_class, "cached_logits_match": cache_match,
        "cache_max_absolute_error": float((full - cached).abs().max().item()),
        "cache_tolerances": {"atol": .02, "rtol": .02}, "cache_logits_finite": finite,
        "generation_use_cache": resolved_decode.use_cache,
        "model_artifact_identity": identity["sha256"],
        "artifact_inputs_unchanged": not changes, "errors": changes,
        "model_load_seconds": load_seconds, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "model_quality_evaluated": False, "candidate_code_executed": False,
        "scope": "one fixed unscored prompt, full versus cached last-token logits and at most three generated tokens",
    }
    if greedy_dev:
        result.update(kind="qwen35_greedy_dev_probe", greedy_steps=steps, bf16_tv_limit=MAX_TV,
                      fp32_abs_limit=FP32_MAX_ABS,
                      scope="Three fixed greedy decisions. CPU FP32 uses the same promoted weights. DEV only.")
        result["ok"] = check_greedy_probe(result) and not changes
    return result


def run_gpu_canary(config_path: Path, admission: Path, output: Path, *, greedy_dev: bool = False) -> dict:
    report = {
        "schema_version": 1, "kind": "qwen35_gpu_canary", "ok": False, "status": "failed",
        "created_at": datetime.now(timezone.utc).isoformat(), "errors": [], "stages": [],
        "model_quality_evaluated": False, "four_policy_experiment_executed": False,
        "full_experiment_memory_fit_verified": False, "dpo_grpo_gpu_training_verified": False,
        "gpu_canary_verified": False, "training_attempted": False,
        "adapter_reused_by_research_experiment": False,
    }
    if greedy_dev:
        report.update(kind="qwen35_greedy_dev_canary", greedy_dev_verified=False)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        source, source_hash = _read_hashed(config_path.resolve())
        config = canary_config(source)
        from .cli import code_checkout
        head, dirty = code_checkout()
        if dirty:
            raise ValueError("GPU canary requires a clean committed source checkout")
        report["code_revision"] = head
        tracked = {config_path.resolve(): source_hash, CUDA_LOCK: file_sha256(CUDA_LOCK),
                   admission.resolve(): file_sha256(admission)}
        _write(output / "canary_config.json", config)
        tracked[output / "canary_config.json"] = file_sha256(output / "canary_config.json")
        report["budget_override"] = {"sft.max_steps": {"from": source["sft"]["max_steps"], "to": 1}}
        report["unchanged_budget"] = {key: config["sft"][key]
                                      for key in ("max_length", "batch_size", "gradient_accumulation_steps")}
        os.environ["USE_HUB_KERNELS"] = "NO"
        environment = gpu_doctor()
        _write(output / "environment.json", environment)
        if not environment["ok"]:
            raise RuntimeError("CUDA environment gate failed; see environment.json")

        def stage(name: str, arguments: list[str], timeout: int = 3600) -> dict:
            if _postflight(tracked, head):
                raise RuntimeError("canary inputs or source changed between stages")
            destination = output / f"{name}.json"
            entry = {"name": name, "report": destination.name, "completed": False}
            report["stages"].append(entry)
            with (output / f"{name}.log").open("x", encoding="utf-8") as log:
                from .experiment import _stop_process
                process = subprocess.Popen([sys.executable, *arguments, "--output", str(destination)],
                                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                entry["process_id"] = process.pid
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    entry["timed_out"] = True
                    entry["forced_kill"] = _stop_process(process)
                    raise RuntimeError(f"canary stage {name} exceeded its timeout; process group stopped")
                except BaseException:
                    _stop_process(process)
                    raise
            entry["returncode"] = process.returncode
            if process.returncode or not destination.is_file():
                raise RuntimeError(f"canary stage {name} failed; see its log and report")
            value, digest = _read_hashed(destination)
            entry.update(completed=True, sha256=digest)
            tracked[destination] = digest
            if value.get("ok") is not True:
                raise RuntimeError(f"canary stage {name} did not report success")
            return value

        # The kernel and model stages run in fresh interpreters. Their allocated
        # tensors are gone before the next process loads the full checkpoint.
        kernel = stage("kernel", ["-m", "posttrainlab.gpu_canary", "--kernel-only"], timeout=300)
        if kernel.get("triton_selected") is not True:
            raise RuntimeError("CUDA probe did not select the actual Triton kernel")
        sft_dir = output / "sft"
        # The ordinary CLI requires --output before its subcommand; use the
        # dedicated stage worker below to preserve that contract.
        report["training_attempted"] = True
        sft = stage("sft_launch", ["-m", "posttrainlab.gpu_canary", "--sft-stage",
                                  "--config", str(output / "canary_config.json"),
                                  "--admission", str(admission.resolve()), "--run-dir", str(sft_dir)])
        reload = stage("reload", ["-m", "posttrainlab.gpu_canary", "--reload-stage",
                                  "--run-dir", str(sft_dir)])
        generation = stage("generation", ["-m", "posttrainlab.gpu_canary", "--generation-stage",
                                           "--config", str(output / "canary_config.json"),
                                           "--run-dir", str(sft_dir), *(["--greedy-dev"] if greedy_dev else [])])
        report["errors"] = validate_canary_results(environment, kernel, sft, reload, generation, greedy_dev=greedy_dev)
        report["bf16_cached_logits_match"] = generation["cached_logits_match"]
        report["errors"].extend(_postflight(tracked, head))
        report["ok"] = not report["errors"]
        report["status"] = "passed" if report["ok"] else "failed"
        report["greedy_dev_verified" if greedy_dev else "gpu_canary_verified"] = report["ok"]
        report["measured_sft_cost"] = sft["trainer_result"]["cost"]
        report["model_artifact_identity"] = sft["trainer_result"]["model_artifact_identity"]
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    except KeyboardInterrupt:
        report["status"] = "cancelled"
        report["errors"].append("GPU canary interrupted; active stage process group stopped")
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    _write(output / "canary_result.json", report)
    return report


def _worker_main() -> int:
    parser = argparse.ArgumentParser(description="Internal bounded GPU canary workers")
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("kernel-only", "sft-stage", "reload-stage", "generation-stage"):
        group.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--greedy-dev", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    def terminate(signum, frame):
        raise KeyboardInterrupt("GPU canary worker received SIGTERM")
    signal.signal(signal.SIGTERM, terminate)
    os.environ["USE_HUB_KERNELS"] = "NO"
    try:
        if args.kernel_only:
            result = probe_logprob_kernel()
        elif args.sft_stage:
            from .training_run import launch_sft
            result = launch_sft(args.config, args.admission, args.run_dir)
        elif args.reload_stage:
            from .reload import verify_sft_reload
            result = verify_sft_reload(args.run_dir / "training_run.json", args.run_dir / "reload_verification.json",
                                       device="cuda", dtype="bfloat16")
        else:
            result = _saved_policy_probe(args.config, args.run_dir / "training_run.json",
                                          args.run_dir / "reload_verification.json", greedy_dev=args.greedy_dev)
    except Exception as exc:
        result = {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
    _write(args.output, result)
    return 0 if result.get("ok") is True else 2


if __name__ == "__main__":
    raise SystemExit(_worker_main())
