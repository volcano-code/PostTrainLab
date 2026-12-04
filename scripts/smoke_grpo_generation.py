#!/usr/bin/env python3
"""Consume real CPU GRPO artifacts through generation, Docker evaluation and pairing.

The upstream smoke trained a tiny random Qwen2 with two whole-program tokens.
Here both saved base and saved GRPO policies use the same unrestricted greedy
generation budget. No answer, emitted token, reward or sandbox backend is
injected. These three synthetic dev tasks test software contracts only, and do
not establish pretrained-model quality, generalization or policy improvement.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def _fixture_bundle(output: Path, generation: dict) -> Path:
    from posttrainlab.code_eval import _PROMPT, _write_jsonl, load_eval_bundle
    from posttrainlab.provenance import canonical_sha256, file_sha256

    output.mkdir()
    # Fixed before any inference; never selected or repaired after observing a
    # prediction. These are synthetic software cases, not an admitted corpus.
    specifications = [
        ("add_one", "Return the integer x plus one.", ["assert add_one(5) == 6", "assert add_one(-3) == -2"]),
        ("add_two", "Return the integer x plus two.", ["assert add_two(0) == 2", "assert add_two(4) == 6"]),
        ("double", "Return twice the integer x.", ["assert double(3) == 6", "assert double(-2) == -4"]),
    ]
    public, private = [], []
    for name, description, assertions in specifications:
        item = {
            "task_id": "fixture:dev-" + name, "task_family": "fixture_python", "split": "dev",
            "prompt": _PROMPT.format(description=description, signatures=f"def {name}(x):\n    ..."),
        }
        item["task_sha256"] = canonical_sha256(item)
        public.append(item)
        private.append({"task_id": item["task_id"], "split": "dev", "candidate_names": [name],
                        "test_list": assertions, "test_imports": []})
    public_hash = _write_jsonl(output / "public_tasks.jsonl", public)
    private_hash = _write_jsonl(output / "verifiers.jsonl", private)
    protocol = json.loads((Path(__file__).resolve().parents[1] / "configs" / "mbpp_code_eval_v1.json").read_text())
    protocol["generation"] = copy.deepcopy(generation)
    protocol["scope"] = "Three predeclared synthetic software fixture dev tasks; no model-quality or MBPP score claim."
    source = {"sha256": canonical_sha256({"public": public, "private": private}),
              "kind": "predeclared_software_fixture"}
    manifest = {
        "schema_version": 1, "kind": "frozen_code_eval_bundle", "ok": True, "fixture": True,
        "split": "dev", "task_count": len(public), "task_ids": [item["task_id"] for item in public],
        "protocol": protocol, "protocol_sha256": canonical_sha256(protocol),
        "generation_config_sha256": canonical_sha256(generation), "source": source,
        "admission_id": source["sha256"], "admission_sha256": source["sha256"],
        "source_split_sha256": public_hash, "source_verifiers_sha256": private_hash,
        "files": {
            "public_tasks.jsonl": {"sha256": public_hash, "records": len(public), "role": "public_tasks"},
            "verifiers.jsonl": {"sha256": private_hash, "records": len(public), "role": "verifiers"},
        },
        "warnings": ["Random tiny model and synthetic tasks: software acceptance only; no quality improvement claim."],
    }
    manifest["bundle_id"] = canonical_sha256(manifest)
    path = output / "bundle_manifest.json"
    _write(path, manifest)
    load_eval_bundle(path, include_private=True)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grpo-smoke-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.grpo_smoke_dir.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                        "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
                        "USE_HUB_KERNELS": "NO"}.items():
        os.environ[name] = value
    report = {
        "schema_version": 1, "kind": "grpo_generation_cpu_docker_smoke", "ok": False, "status": "running",
        "evidence_level": "software_fixture", "model_quality_evaluated": False,
        "pretrained_qwen35_validated": False, "gpu_compatibility_verified": False,
        "policy_quality_improvement_claimed": False, "real_docker_required": True,
        "predictions_injected": False, "sandbox_injected": False, "training_executed": False,
        "fixture_scope": "saved random tiny Qwen2 base versus independently verified GRPO adapter; three synthetic dev tasks",
    }
    try:
        import torch
        from posttrainlab.code_eval import evaluate_candidates
        from posttrainlab.comparison import compare_evaluations
        from posttrainlab.generation import generate_fixture_artifact_candidates
        from posttrainlab.provenance import file_sha256
        from posttrainlab.training_run import _read_hashed

        torch.set_num_threads(2)
        upstream, upstream_hash = _read_hashed(source / "smoke_result.json")
        if (upstream.get("ok") is not True or upstream.get("fresh_process_reload") is not True
                or upstream.get("real_docker_outcomes") is not True
                or upstream.get("evidence_level") != "software_fixture"):
            raise ValueError("upstream must be the successful actual-Docker GRPO smoke with independent reload")
        trained_path = source / "training" / "grpo_result.json"
        trained, trained_hash = _read_hashed(trained_path)
        if (upstream.get("run_result_sha256") != trained_hash
                or trained.get("injected_fixture_sandbox") is not False
                or trained.get("reward_verification", {}).get("backend_injected") is not False):
            raise ValueError("upstream GRPO artifact/reward identity changed or used an injected backend")
        profile = {
            "schema_version": 1, "model": copy.deepcopy(trained["config"]["model"]),
            "generation": {"do_sample": False, "max_new_tokens": 1, "max_prompt_tokens": 32,
                           "enable_thinking": False, "seed": 17},
            "runtime": {"device": "cpu", "dtype": "float32"},
        }
        config_path = output / "generation_config.json"
        _write(config_path, profile)
        bundle = _fixture_bundle(output / "eval_bundle", profile["generation"])
        base_path = source / "fixture_base"
        # A numerical failure must be rejected before creating an inference run.
        rejected = generate_fixture_artifact_candidates(
            config_path, bundle, output / "rejected_reload", fixture_base_path=base_path,
            grpo_result_path=trained_path, reload_report_path=source / "negative_reload_verification.json",
            evidence_level="software_fixture",
        )
        if rejected.get("ok") is not False or (output / "rejected_reload").exists():
            raise RuntimeError("failed independent reload evidence reached model inference")
        _write(output / "rejected_reload_report.json", rejected)
        generations, evaluations = {}, {}
        for name in ("base", "grpo"):
            arguments = {} if name == "base" else {
                "grpo_result_path": trained_path, "reload_report_path": source / "reload_verification.json",
            }
            generated = generate_fixture_artifact_candidates(
                config_path, bundle, output / f"{name}_generation", fixture_base_path=base_path,
                evidence_level="software_fixture", **arguments,
            )
            if generated.get("ok") is not True:
                raise RuntimeError(f"{name} generation failed: " + "; ".join(generated.get("errors", [])))
            evaluated = evaluate_candidates(
                bundle, output / f"{name}_generation" / "predictions.jsonl",
                output / f"{name}_generation" / "generation_manifest.json",
                output / f"{name}_evaluation", allow_fixture=True,
            )
            if evaluated.get("ok") is not True:
                raise RuntimeError(f"{name} actual-Docker evaluation failed: " + "; ".join(evaluated.get("errors", [])))
            generations[name], evaluations[name] = generated, evaluated
        comparison = compare_evaluations(output / "base_evaluation" / "evaluation_manifest.json",
                                         output / "grpo_evaluation" / "evaluation_manifest.json")
        if (comparison.get("ok") is not True or comparison.get("fixture") is not True
                or comparison.get("model_quality_comparison") is not False):
            raise RuntimeError("same-protocol fixture comparison failed: " + "; ".join(comparison.get("errors", [])))
        _write(output / "comparison.json", comparison)
        report.update({
            "ok": True, "status": "completed", "source_smoke_sha256": upstream_hash,
            "source_grpo_result_sha256": trained_hash, "negative_reload_rejected_before_inference": True,
            "independent_reload_report_sha256": file_sha256(source / "reload_verification.json"),
            "task_count": comparison["task_count"], "policy_count": 2,
            "actual_model_generation_calls": 2 * comparison["task_count"],
            "same_protocol_pairing_verified": True, "actual_docker_backend_preflight_verified": True,
            "execution_config_sha256": comparison["execution_config_sha256"],
            "resolved_generation_config_sha256": comparison["resolved_generation_config_sha256"],
            "sandbox_image_id": comparison["sandbox_image_id"],
            "base_generated_tokens": generations["base"]["costs"]["generated_tokens_including_eos"],
            "grpo_generated_tokens": generations["grpo"]["costs"]["generated_tokens_including_eos"],
            "base_fixture_metrics": evaluations["base"]["metrics"],
            "grpo_fixture_metrics": evaluations["grpo"]["metrics"],
            "comparison_sha256": file_sha256(output / "comparison.json"),
        })
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    _write(output / "smoke_result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
