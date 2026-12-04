#!/usr/bin/env python3
"""Real small Qwen3.5 SFT -> fresh reload -> Docker preferences -> DPO -> reload.

The randomly initialized eight-layer text backbone preserves the 3:1 hybrid
attention pattern, tied embeddings and full-attention-only LoRA. Actual tensor
hooks require nonzero backward through intervening DeltaNet outputs while
activation checkpointing is enabled. A fresh adapter load also checks hybrid
prefill/decode and three-token cached generation across a 64-token boundary.

This is CPU software acceptance, not pretrained Qwen3.5-2B, CUDA, BF16,
Triton/FLA, memory-fit or model-quality evidence. Preference sampling alone
restricts ordinary whole-program tokens; DPO uses full-vocabulary TRL loss.
The fixed seed is never searched or replaced. Docker is required by default.

PYTHONPATH=src .venv-train/bin/python scripts/smoke_qwen35.py --output-dir runs/qwen35-cpu
Add --sft-only for the explicitly scoped SFT/backward/reload/cache check without Docker.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from smoke_dpo import SEED, _write, build_verified_sft, verify_final_and_corrupted_probe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=Path, required=True)
    parser.add_argument("--sft-only", action="store_true", help="Run only SFT, hybrid backward, fresh reload and cache checks")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "TOKENIZERS_PARALLELISM": "false", "USE_HUB_KERNELS": "NO"}.items():
        os.environ[key] = value
    report = {
        "schema_version": 1, "kind": "qwen35_hybrid_cpu_smoke", "ok": False, "status": "running",
        "evidence_level": "software_fixture", "scope": "sft_only" if args.sft_only else "sft_dpo_docker",
        "fixture_scope": "random eight-layer Qwen3.5 text model; real TRL/PEFT training; synthetic code vocabulary",
        "predeclared_seed": SEED, "seed_search_performed": False,
        "pretrained_weights_loaded": False, "pretrained_qwen35_validated": False,
        "gpu_compatibility_verified": False, "bf16_validated": False,
        "triton_or_fla_validated": False, "model_quality_evaluated": False,
        "policy_quality_improvement_claimed": False,
        "sft_executed": False, "dpo_executed": False, "grpo_executed": False,
        "real_docker_required": not args.sft_only, "real_docker_outcomes": False,
        "reward_injected": False, "fresh_process_sft_reload": False, "fresh_process_dpo_reload": False,
    }
    try:
        from posttrainlab.provenance import file_sha256
        from qwen35_fixture import HybridTrainingProbe, cached_generation_probe

        profile, code_ids, bundle = build_verified_sft(output, architecture="qwen3_5")
        sft_probe = json.loads((output / "sft_architecture_probe.json").read_text())
        cache_probe = cached_generation_probe(output / "fixture_base", output / "sft" / "model")
        _write(output / "cached_generation_probe.json", cache_probe)
        report.update(
            sft_executed=True, sft_global_step=2, fresh_process_sft_reload=True,
            sft_hybrid_backward_verified=sft_probe["intervening_delta_backward_verified"],
            lora_module_count=sft_probe["lora_module_count"],
            sft_activation_checkpointing=True, cached_generation_verified=True,
            cache_logit_max_absolute_error=cache_probe["maximum_absolute_logit_difference"],
            sft_result_sha256=file_sha256(output / "sft" / "sft_result.json"),
        )
        if not args.sft_only:
            from posttrainlab.dpo import run_dpo
            from posttrainlab.preferences import collect_fixture_preferences

            preferences = collect_fixture_preferences(
                output / "preference_config.json", bundle, output / "preferences",
                fixture_base_path=output / "fixture_base", sft_result_path=output / "sft" / "sft_result.json",
                sft_reload_path=output / "sft" / "reload_verification.json",
                evidence_level="software_fixture", fixture_code_token_ids=code_ids,
            )
            if preferences.get("ok") is not True or preferences.get("backend_injected") is not False:
                raise RuntimeError("Qwen3.5 preferences did not pass actual Docker verification")
            if preferences.get("pair_count") != 1:
                raise RuntimeError("predeclared seed did not produce an informative pair; no substitute seed is tried")
            with HybridTrainingProbe() as dpo_probe:
                result = run_dpo(
                    profile, output / "preferences" / "preference_manifest.json", output / "training",
                    sft_run=output / "sft" / "sft_result.json", sft_reload=output / "sft" / "reload_verification.json",
                    evidence_level="software_fixture", fixture_base_path=output / "fixture_base",
                )
            _write(output / "dpo_architecture_probe.json", dpo_probe.result())
            if result["injected_fixture_sandbox"] or result["global_step"] != 2:
                raise RuntimeError("Qwen3.5 smoke requires real Docker preferences and exactly two DPO updates")
            reload_report = verify_final_and_corrupted_probe(output)
            report.update(
                dpo_executed=True, dpo_global_step=result["global_step"],
                dpo_activation_checkpointing=True, dpo_hybrid_backward_verified=True,
                real_docker_outcomes=True, fresh_process_dpo_reload=True,
                corrupted_probe_numerically_rejected=True,
                preference_candidates=preferences["candidate_count"], preference_pairs=preferences["pair_count"],
                frozen_reference_unchanged=True, initial_policy_reference_logits_equal=True,
                completion_masks_verified=True, standard_sigmoid_loss_verified=True,
                dpo_result_sha256=file_sha256(output / "training" / "dpo_result.json"),
                environment_versions=result["environment_versions"],
                finite_nonzero_gradient_observed=result["validation"]["finite_nonzero_gradient_observed"],
                changed_parameter_tensor_count=result["validation"]["changed_parameter_tensor_count"],
                dpo_reload_max_absolute_error=reload_report["max_absolute_error"],
                trainable_parameter_bytes_match=reload_report["trainable_parameter_bytes_match"],
            )
        report.update(ok=True, status="passed")
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    finally:
        _write(output / "smoke_result.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
