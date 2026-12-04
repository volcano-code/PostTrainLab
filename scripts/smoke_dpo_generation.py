#!/usr/bin/env python3
"""Consume actual saved CPU SFT/DPO artifacts, evaluate in Docker and pair fairly.

The tiny random model and synthetic tasks establish software evidence only.
Every candidate comes from unrestricted model.generate and every code execution
uses the real Docker backend. Scores are not a success criterion for this smoke.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from smoke_grpo_generation import _fixture_bundle, _write


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dpo-smoke-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.dpo_smoke_dir.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                        "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
                        "USE_HUB_KERNELS": "NO"}.items():
        os.environ[name] = value
    report = {
        "schema_version": 1, "kind": "dpo_generation_cpu_docker_smoke", "ok": False, "status": "running",
        "evidence_level": "software_fixture", "model_quality_evaluated": False,
        "pretrained_qwen35_validated": False, "gpu_compatibility_verified": False,
        "policy_quality_improvement_claimed": False, "real_docker_required": True,
        "predictions_injected": False, "sandbox_injected": False, "training_executed": False,
        "fixture_scope": "saved tiny random base, actual SFT and actual DPO; three predeclared synthetic dev tasks",
    }
    try:
        import torch
        from posttrainlab.code_eval import evaluate_candidates
        from posttrainlab.comparison import compare_evaluations
        from posttrainlab.generation import generate_fixture_artifact_candidates
        from posttrainlab.provenance import file_sha256
        from posttrainlab.training_run import _input_changes, _read_hashed

        torch.set_num_threads(2)
        upstream_path = source / "smoke_result.json"
        upstream, upstream_hash = _read_hashed(upstream_path)
        if (upstream.get("ok") is not True or upstream.get("fresh_process_reload") is not True
                or upstream.get("real_docker_outcomes") is not True
                or upstream.get("evidence_level") != "software_fixture"):
            raise ValueError("upstream must complete actual CPU SFT/DPO, Docker preferences and independent reload")
        dpo_path, sft_path = source / "training" / "dpo_result.json", source / "sft" / "sft_result.json"
        trained, trained_hash = _read_hashed(dpo_path)
        sft, sft_hash = _read_hashed(sft_path)
        if (upstream.get("run_result_sha256") != trained_hash
                or trained.get("initial_sft_adapter", {}).get("sha256") != sft.get("model_artifact_identity")
                or trained.get("initial_sft_adapter", {}).get("sft_run_sha256") != sft_hash):
            raise ValueError("DPO artifact differs from the smoke or from its original SFT policy")
        tracked = {upstream_path: upstream_hash, dpo_path: trained_hash, sft_path: sft_hash}
        profile = {
            "schema_version": 1, "model": copy.deepcopy(trained["config"]["model"]),
            "generation": {"do_sample": False, "max_new_tokens": 1, "max_prompt_tokens": 32,
                           "enable_thinking": False, "seed": 17},
            "runtime": {"device": "cpu", "dtype": "float32"},
        }
        config_path = output / "generation_config.json"
        _write(config_path, profile)
        # Reuse the same predeclared synthetic cases as the GRPO consumer. The
        # manifest is frozen before any policy is loaded or any output observed.
        bundle = _fixture_bundle(output / "eval_bundle", profile["generation"])
        base_path = source / "fixture_base"
        rejected = generate_fixture_artifact_candidates(
            config_path, bundle, output / "rejected_reload", fixture_base_path=base_path,
            dpo_result_path=dpo_path, reload_report_path=source / "negative_reload_verification.json",
            evidence_level="software_fixture",
        )
        negative, negative_hash = _read_hashed(source / "negative_reload_verification.json")
        if (negative.get("ok") is not False or negative.get("kind") != "dpo_reload_verification"
                or negative.get("numerical_match") is not False
                or negative.get("trainable_parameter_bytes_match") is not True):
            raise ValueError("negative reload must be an actual failed numerical comparison with intact parameters")
        tracked[source / "negative_reload_verification.json"] = negative_hash
        if rejected.get("ok") is not False or (output / "rejected_reload").exists():
            raise RuntimeError("failed independent DPO reload reached model inference")
        _write(output / "rejected_reload_report.json", rejected)
        generations, evaluations = {}, {}
        selectors = {
            "base": {},
            "sft": {"sft_result_path": sft_path, "reload_report_path": source / "sft" / "reload_verification.json"},
            "dpo": {"dpo_result_path": dpo_path, "reload_report_path": source / "reload_verification.json"},
        }
        for name, arguments in selectors.items():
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
        comparisons = {}
        for left, right in (("base", "sft"), ("sft", "dpo")):
            comparison = compare_evaluations(output / f"{left}_evaluation" / "evaluation_manifest.json",
                                             output / f"{right}_evaluation" / "evaluation_manifest.json")
            if (comparison.get("ok") is not True or comparison.get("fixture") is not True
                    or comparison.get("model_quality_comparison") is not False):
                raise RuntimeError("same-protocol fixture comparison failed: " + "; ".join(comparison.get("errors", [])))
            label = f"{left}_vs_{right}"
            path = output / f"{label}.json"
            _write(path, comparison)
            comparisons[label] = {"path": path.name, "sha256": file_sha256(path), "task_count": comparison["task_count"]}
        if _input_changes(tracked):
            raise RuntimeError("upstream SFT/DPO evidence changed during the generation consumer")
        report.update({
            "ok": True, "status": "completed", "source_smoke_sha256": upstream_hash,
            "source_sft_result_sha256": sft_hash, "source_dpo_result_sha256": trained_hash,
            "negative_reload_rejected_before_inference": True,
            "independent_sft_reload_report_sha256": file_sha256(source / "sft" / "reload_verification.json"),
            "independent_dpo_reload_report_sha256": file_sha256(source / "reload_verification.json"),
            "task_count": comparison["task_count"], "policy_count": len(selectors),
            "actual_model_generation_calls": len(selectors) * comparison["task_count"],
            "same_protocol_pairing_verified": True, "actual_docker_backend_preflight_verified": True,
            "execution_config_sha256": comparison["execution_config_sha256"],
            "resolved_generation_config_sha256": comparison["resolved_generation_config_sha256"],
            "sandbox_image_id": comparison["sandbox_image_id"],
            "generated_tokens": {name: item["costs"]["generated_tokens_including_eos"] for name, item in generations.items()},
            "fixture_metrics": {name: item["metrics"] for name, item in evaluations.items()},
            "comparisons": comparisons,
        })
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    _write(output / "smoke_result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
