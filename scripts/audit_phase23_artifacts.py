#!/usr/bin/env python3
"""Independently audit Phase 2.3 ZIP bytes and recorded CPU numerical evidence.

Reads the original GitHub metadata, JSON/JSONL extraction index and artifacts.
It does not train or reload a model, execute candidates, start Docker, import
torch, or infer CUDA/pretrained-model quality from the recorded CPU results.
The existing Phase 2.2 arithmetic checker is reused for shared DPO contracts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import stat
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_phase22_artifacts import Audit as SharedDPOAudit, load, probe_report, require
from posttrainlab.preferences import load_preference_bundle
from posttrainlab.provenance import canonical_sha256, file_sha256


COMMIT = "1c84d040e06003a903e8a6244b59d6ee06420b64"
RUN = 47329201335
ARTIFACT = "phase23-qwen35-cpu-evidence"
LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def finite_nonnegative(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class Audit23(SharedDPOAudit):
    def __init__(self, evidence: Path, archives: Path):
        self.evidence, self.archives = evidence.resolve(), archives.resolve()
        artifact_root = self.evidence / "raw" / ARTIFACT
        self.gate = artifact_root / "gpu-gate-cpu"
        super().__init__(artifact_root / "qwen35-cpu", artifact_root / "unused-generation", COMMIT, RUN)
        self.report = {
            "schema_version": 1, "kind": "independent_phase23_artifact_and_arithmetic_audit",
            "expected_source_commit": COMMIT, "github_run_id": RUN, "ok": False, "checks": [],
            "audit_executes_models_or_candidates": False, "gpu_executed_by_audit": False,
            "numerical_workers_reexecuted": False, "model_quality_evaluated": False,
            "scope": "GitHub ZIP identity, every archived JSON/JSONL byte, recorded architecture/gradient/cache evidence, and recomputed DPO arithmetic",
            "limitations": [
                "Random eight-layer CPU Qwen3.5 fixture, not pretrained Qwen3.5-2B or a language-quality result.",
                "Gradient and cache numerical values are checked as recorded evidence; this audit does not rerun their tensor computations.",
                "Original ZIP digests cover all ZIP bytes; only JSON/JSONL members are retained in the raw evidence directory.",
                "Weights, optimizer states and other non-JSON members remain excluded; their absence prevents numerical worker replay from raw alone.",
                "CUDA dependency resolution and deliberate CPU rejection do not establish GPU/Triton/BF16 execution or memory fit.",
                "GitHub metadata was retrieved by the parent; this audit checks the preserved snapshot and is not a signature verifier.",
            ],
        }
        self.inputs = {str(path): file_sha256(path) for path in self.evidence.rglob("*")
                       if path.is_file() and not path.is_symlink()}

    def archive_bytes(self):
        metadata_path = self.evidence / "github_metadata.json"
        index_path = self.evidence / "zip_member_index.json"
        metadata, index = load(metadata_path), load(index_path)
        require(metadata["repository"] == "volcano-code/PostTrainLab"
                and metadata["source_commit"] == COMMIT, "GitHub metadata source differs")
        run = metadata["workflow_run"]
        require(run["id"] == RUN and run["head_sha"] == COMMIT and run["event"] == "push"
                and run["status"] == "completed" and run["conclusion"] == "success", "source workflow did not succeed")
        jobs = metadata["jobs"]
        require(len(jobs) == 7 and all(job["status"] == "completed" and job["conclusion"] == "success"
                                     and job["run_id"] == RUN for job in jobs), "not all seven source jobs succeeded")
        artifacts = {artifact["name"]: artifact for artifact in metadata["artifacts"]}
        require(len(artifacts) == len(metadata["artifacts"]) == 7 and set(artifacts) == set(index)
                and ARTIFACT in artifacts, "GitHub artifact inventory differs")
        files, outputs = {}, []
        for name, artifact in artifacts.items():
            original = index[name]
            archive_path = self.archives / f"{name}.zip"
            payload = archive_path.read_bytes()
            require(artifact["id"] == original["id"] and artifact["expired"] is False, "artifact id/expiry differs")
            require(artifact["workflow_run"]["id"] == RUN and artifact["workflow_run"]["head_sha"] == COMMIT,
                    "artifact belongs to a different run/commit")
            require(artifact["digest"] == "sha256:" + digest(payload)
                    and original["zip_sha256"] == digest(payload) and original["zip_bytes"] == len(payload),
                    "ZIP digest or length differs from GitHub/extraction index")
            self.inputs[str(archive_path)] = digest(payload)
            raw_bytes = 0
            with zipfile.ZipFile(archive_path) as archive:
                members = [info for info in archive.infolist() if not info.is_dir()]
                names = [info.filename for info in members]
                require(len(names) == len(set(names)), "duplicate ZIP member names")
                for info in members:
                    member_path = PurePosixPath(info.filename)
                    require(not member_path.is_absolute() and ".." not in member_path.parts
                            and "\\" not in info.filename, "ZIP member path escapes the artifact")
                    require(not stat.S_ISLNK(info.external_attr >> 16), "ZIP member is a symbolic link")
                json_members = {info.filename for info in members
                                if PurePosixPath(info.filename).suffix in {".json", ".jsonl"}}
                indexed = [entry["artifact_member"] for entry in original["files"]]
                require(len(indexed) == len(set(indexed)) and set(indexed) == json_members,
                        "not every JSON/JSONL member was archived exactly once")
                for item in original["files"]:
                    relative = PurePosixPath(item["path"])
                    expected = PurePosixPath("raw") / name / item["artifact_member"]
                    require(relative == expected and not relative.is_absolute() and ".." not in relative.parts,
                            "raw extraction path differs from original artifact member")
                    path = self.evidence / Path(relative)
                    require(path.resolve().is_relative_to(self.evidence) and not path.is_symlink(), "unsafe raw member path")
                    member = archive.read(item["artifact_member"])
                    require(path.read_bytes() == member, "raw JSON/JSONL bytes differ from original ZIP")
                    require(item["sha256"] == digest(member) and item["bytes"] == len(member), "indexed member digest/size differs")
                    require(str(relative) not in files, "duplicate raw file path")
                    files[str(relative)] = item["sha256"]
                    raw_bytes += len(member)
                omitted = [info for info in members if info.filename not in json_members]
                omitted_extensions = Counter(PurePosixPath(info.filename).suffix or "<no extension>" for info in omitted)
                outputs.append({
                    "name": name, "artifact_id": artifact["id"], "zip_sha256": digest(payload),
                    "zip_bytes": len(payload), "archived_json_members": len(json_members), "raw_bytes": raw_bytes,
                    "omitted_non_json_members": len(omitted), "omitted_uncompressed_bytes": sum(info.file_size for info in omitted),
                    "omitted_extensions": dict(sorted(omitted_extensions.items())),
                    "omitted_members": [{"name": info.filename, "bytes": info.file_size} for info in omitted],
                })
        actual = {path.relative_to(self.evidence).as_posix() for path in (self.evidence / "raw").rglob("*") if path.is_file()}
        require(actual == set(files), "raw directory has missing or extra members")
        require(all(Path(name).suffix in {".json", ".jsonl"} for name in actual), "non-JSON file entered raw evidence")
        return {
            "successful_jobs": len(jobs), "zip_digests_verified_against_github": len(outputs),
            "raw_member_byte_comparisons": len(files), "total_raw_bytes": sum(item["raw_bytes"] for item in outputs),
            "github_metadata_sha256": file_sha256(metadata_path), "extraction_index_sha256": file_sha256(index_path),
            "artifacts": outputs, "raw_inventory_sha256": canonical_sha256(files),
            "all_json_members_archived": True, "binary_members_archived": False,
        }

    def cloud_scope(self):
        smoke = load(self.training / "smoke_result.json")
        require(smoke["kind"] == "qwen35_hybrid_cpu_smoke" and smoke["ok"] is True and smoke["status"] == "passed"
                and smoke["scope"] == "sft_dpo_docker" and smoke["evidence_level"] == "software_fixture",
                "canonical complete architecture smoke did not succeed")
        false_flags = ("pretrained_weights_loaded", "pretrained_qwen35_validated", "gpu_compatibility_verified",
                       "bf16_validated", "triton_or_fla_validated", "model_quality_evaluated",
                       "policy_quality_improvement_claimed", "grpo_executed", "reward_injected", "seed_search_performed")
        require(all(smoke.get(key) is False for key in false_flags), "fixture promoted an unverified capability or injected reward")
        true_flags = ("sft_executed", "dpo_executed", "real_docker_required", "real_docker_outcomes",
                      "fresh_process_sft_reload", "fresh_process_dpo_reload", "sft_hybrid_backward_verified",
                      "dpo_hybrid_backward_verified", "sft_activation_checkpointing", "dpo_activation_checkpointing",
                      "cached_generation_verified", "corrupted_probe_numerically_rejected")
        require(all(smoke.get(key) is True for key in true_flags), "complete fixture omits a mandatory stage")
        require(smoke["predeclared_seed"] == 17 and smoke["sft_global_step"] == smoke["dpo_global_step"] == 2,
                "seed or predeclared optimizer budget differs")
        require(smoke["sft_result_sha256"] == file_sha256(self.training / "sft/sft_result.json")
                and smoke["dpo_result_sha256"] == file_sha256(self.training / "training/dpo_result.json"),
                "smoke does not bind actual SFT/DPO result bytes")
        return {"scope": smoke["scope"], "seed": 17, "sft_updates": 2, "dpo_updates": 2,
                "pretrained_or_cuda_quality_claim": False}

    def architecture(self):
        expected = {f"model.layers.{layer}.self_attn.{target}" for layer in (3, 7)
                    for target in ("q_proj", "k_proj", "v_proj", "o_proj")}
        evidence = {}
        for method, location in (("sft", "sft"), ("dpo", "training")):
            probe = load(self.training / f"{method}_architecture_probe.json")
            trained, _, _ = probe_report(self.training / location, method)
            require(probe["ok"] is True and probe["model_class"] == "Qwen3_5ForCausalLM"
                    and probe["model_type"] == "qwen3_5_text" and probe["layer_types"] == LAYER_TYPES,
                    "unexpected architecture in training hooks")
            require(probe["linear_attention_layers"] == 6 and probe["full_attention_layers"] == 2
                    and set(probe["lora_modules"]) == expected and probe["lora_module_count"] == 8,
                    "hybrid layer/LoRA projection coverage differs")
            require(probe["activation_checkpointing"] is True and probe["use_reentrant"] is False
                    and probe["intervening_delta_backward_verified"] is True, "checkpointed hybrid backward not established")
            require(probe["evidence_level"] == "software_fixture" and probe["pretrained_weights_loaded"] is False
                    and probe["gpu_compatibility_verified"] is False, "architecture probe claims pretrained/CUDA evidence")
            require(type(probe["frozen_delta_parameter_tensor_count"]) is int and probe["frozen_delta_parameter_tensor_count"] > 0,
                    "frozen DeltaNet parameter inventory missing")
            require(set(probe["layers"]) == {str(i) for i in range(8)}, "training layer hook coverage differs")
            for index, layer_type in enumerate(LAYER_TYPES):
                row = probe["layers"][str(index)]
                require(row["layer_type"] == layer_type and type(row["training_forwards"]) is int
                        and row["training_forwards"] > 0
                        and row["checkpoint_enabled_forwards"] == row["training_forwards"], "layer forward/checkpoint counts differ")
                require(0 <= row["nonzero_backward_calls"] <= row["backward_calls"]
                        and finite_nonnegative(row["maximum_gradient_norm"]), "layer backward evidence malformed")
                if index >= 3:
                    require(row["nonzero_backward_calls"] > 0 and row["maximum_gradient_norm"] > 0,
                            "later hybrid layer has no nonzero recorded backward")
            require(all(probe["delta_nonzero_backward_calls"][str(i)] > 0 for i in (4, 5, 6)),
                    "adapter gradient did not traverse each intervening DeltaNet output")
            model = trained["model"]
            expected_report_class = "Qwen3_5ForCausalLM" if method == "sft" else "PeftModelForCausalLM"
            require(model["class"] == expected_report_class and model["model_type"] == "qwen3_5_text"
                    and model["hub_kernels"] is False and model["attention_implementation"] == "sdpa",
                    "training result differs from observed model class/runtime")
            require(trained["cost"]["gpu_memory"]["measured"] is False, "CPU architecture reports measured GPU memory")
            require(all(finite_nonnegative(v) for v in trained["cost"]["wall_seconds"].values()), "invalid stage wall time")
            if method == "sft":
                matched = {name for names in trained["trainable_parameters"]["matched_lora_modules"].values() for name in names}
                require(matched == expected, "SFT trainable modules differ from architecture hooks")
                require(trained["global_step"] == 2 and trained["status"] == "completed", "SFT budget did not complete")
                gradients = trained["validation"]["gradient_steps"]
                require(len(gradients) == 2 and all(finite_nonnegative(row["gradient_l2_norm"])
                        and row["gradient_l2_norm"] > 0 for row in gradients), "SFT nonzero gradients missing")
                expected_counts = {"train": {"batches": 2, "examples": 2, "input_tokens": 10, "supervised_tokens": 4},
                                   "dev": {"batches": 1, "examples": 1, "input_tokens": 5, "supervised_tokens": 2}}
                require(trained["cost"]["forwards"] == expected_counts, "SFT recorded token/exposure budget differs")
            evidence[method] = {
                "lora_modules": len(expected), "frozen_delta_parameter_tensors": probe["frozen_delta_parameter_tensor_count"],
                "delta_nonzero_backward_calls": probe["delta_nonzero_backward_calls"],
                "layer_nonzero_backward_calls": {key: row["nonzero_backward_calls"] for key, row in probe["layers"].items()},
                "checkpointed_forwards": {key: row["checkpoint_enabled_forwards"] for key, row in probe["layers"].items()},
                "trainable_parameters": trained["trainable_parameters"]["count"],
                "recorded_values_not_tensor_reexecution": True,
            }
        return evidence

    def cached_generation(self):
        probe = load(self.training / "cached_generation_probe.json")
        smoke = load(self.training / "smoke_result.json")
        require(probe["ok"] is True and probe["evidence_level"] == "software_fixture"
                and probe["pretrained_weights_loaded"] is False and probe["model_quality_evaluated"] is False,
                "cache probe scope differs")
        require(probe["synthetic_prompt_tokens"] == 67 and probe["generated_tokens"] == 3
                and len(probe["generated_token_ids"]) == 3 and all(type(token) is int and token >= 0 for token in probe["generated_token_ids"]),
                "cache probe prompt/generation budget differs")
        expected_classes = ["LinearAttentionLayer", "LinearAttentionLayer", "LinearAttentionLayer", "DynamicLayer"] * 2
        require(probe["use_cache"] is True and probe["cache_class"] == "DynamicCache"
                and probe["cache_layer_classes"] == expected_classes and probe["delta_chunk_boundary_crossed"] is True,
                "prefill/decode cache did not cover both hybrid layer types")
        error = probe["maximum_absolute_logit_difference"]
        require(probe["tolerances"] == {"atol": 1e-5, "rtol": 1e-4} and finite_nonnegative(error)
                and error <= probe["tolerances"]["atol"] and smoke["cache_logit_max_absolute_error"] == error,
                "recorded cache numerical error exceeds the declared absolute tolerance")
        return {"synthetic_prompt_tokens": 67, "generated_tokens": 3, "cache_layer_classes": expected_classes,
                "recorded_max_absolute_logit_difference": error, "recorded_values_not_tensor_reexecution": True}

    def reloads(self):
        evidence = {}
        _, pairs, _ = load_preference_bundle(self.training / "preferences/preference_manifest.json", allow_fixture=True)
        by_id = {row["pair_id"]: row for row in pairs}
        for method, location, relative_report in (("sft", "sft", "sft/reload_verification.json"),
                                                   ("dpo", "training", "reload_verification.json")):
            directory = self.training / location
            trained, descriptor, metadata = probe_report(directory, method)
            report = load(self.training / relative_report)
            require(report["kind"] == f"{method}_reload_verification" and report["ok"] is True
                    and report["status"] == "passed" and report["evidence_level"] == "software_fixture", "reload did not pass")
            for field in ("numerical_match", "trainable_parameter_bytes_match", "artifact_inputs_unchanged", "independent_process"):
                require(report[field] is True, f"reload lacks {field}")
            require(report["training_report_sha256"] == file_sha256(directory / f"{method}_result.json")
                    and report["model_artifact_identity"] == trained["model_artifact_identity"]
                    and report["model_artifact_identity"] == canonical_sha256(trained["model_artifact_sha256"])
                    and report["probe_binding_sha256"] == descriptor["binding_sha256"], "reload artifact/probe identity differs")
            require(report["capture_process_instance"] == metadata["capture_process_instance"]
                    and report["verification_process_instance"] != report["capture_process_instance"]
                    and report["verification_process_id"] != report["capture_process_id"], "reload process was not independent")
            require(report["runtime"] == metadata["runtime"] and report["runtime"]["device"] == "cpu"
                    and report["runtime"]["dtype"] == "float32"
                    and report["environment_versions"] == trained["environment_versions"], "reload runtime differs")
            require(report["trainable_parameter_identity"] == metadata["trainable_parameter_identity"], "reload trainable identity differs")
            require(len(report["comparison"]) == len(metadata["probes"]), "reload probe coverage differs")
            for original, measured in zip(metadata["probes"], report["comparison"], strict=True):
                require(measured["sample_id"] == original["sample_id"] and measured["tolerance_violations"] == 0
                        and measured["input_tokens"] == len(original["input_ids"])
                        and finite_nonnegative(measured["max_absolute_error"]), "reload numerical probe coverage differs")
                if method == "dpo":
                    pair = by_id[original["pair_id"]]
                    sequence = pair["prompt_input_ids"] + pair["chosen_input_ids"]
                    length = min(len(sequence) - 1, 256)
                    require(original["source_sequence_sha256"] == canonical_sha256(sequence)
                            and original["input_ids"] == sequence[:length] and original["target_token_id"] == sequence[length],
                            "DPO probe is not bound to the consumed chosen sequence")
            require(report["max_absolute_error"] == max(row["max_absolute_error"] for row in report["comparison"]),
                    "reload maximum error aggregate differs")
            available = 0
            for relative, expected in trained["model_artifact_sha256"].items():
                if Path(relative).suffix in {".json", ".jsonl"}:
                    require(file_sha256(directory / "model" / relative) == expected, "archived model metadata differs")
                    available += 1
            evidence[method] = {"recorded_max_absolute_error": report["max_absolute_error"],
                                "probe_count": len(metadata["probes"]), "verified_parameter_tensors": report["trainable_parameter_tensor_count"],
                                "available_model_metadata_files_hashed": available,
                                "numerical_worker_reexecuted": False}
        negative = load(self.training / "negative_reload_verification.json")
        bad = load(self.training / "negative_probe_training/dpo_result.json")
        require(negative["ok"] is False and negative["numerical_match"] is False
                and negative["trainable_parameter_bytes_match"] is True
                and finite_nonnegative(negative["max_absolute_error"]) and negative["max_absolute_error"] >= .9,
                "corrupted/rehashed pre-save probe was not numerically rejected")
        require(negative["training_report_sha256"] == file_sha256(self.training / "negative_probe_training/dpo_result.json")
                and negative["model_artifact_identity"] == bad["model_artifact_identity"], "negative source identity differs")
        require(negative["independent_process"] is True
                and negative["verification_process_instance"] != negative["capture_process_instance"], "negative probe reused capture process")
        evidence["corrupted_probe_recorded_max_absolute_error"] = negative["max_absolute_error"]
        return evidence

    def cpu_gate(self):
        acceptance = load(self.gate / "acceptance.json")
        environment = load(self.gate / "environment_refusal.json")
        kernel = load(self.gate / "cpu_kernel.json")
        require(acceptance["kind"] == "gpu_gate_cpu_acceptance" and acceptance["ok"] is True
                and acceptance["cpu_environment_refused_as_expected"] is True
                and acceptance["locked_package_count"] == 69
                and all(value is True for value in acceptance["lock_metadata_hashes_match"].values()), "CPU gate acceptance differs")
        require(all(acceptance[key] is False for key in ("cuda_executed", "gpu_compatibility_verified",
                                                       "pretrained_qwen35_validated", "model_quality_evaluated")), "CPU gate claims GPU/model success")
        require(environment["kind"] == "cuda_environment_check" and environment["ok"] is False
                and environment["environment"]["cuda_available"] is False
                and any("torch expected 2.9.1+cu128" in error for error in environment["errors"]), "CUDA gate did not reject the CPU environment")
        require(environment["lock"]["sha256"] == file_sha256(ROOT / "requirements/train-cu128.lock"), "CPU gate used a different CUDA lock")
        require(kernel["kind"] == "trl_chunked_logprob_numerical_probe" and kernel["ok"] is True
                and kernel["device"] == "cpu" and kernel["dtype"] == "float32" and kernel["triton_selected"] is False,
                "kernel diagnostic scope differs from CPU fallback")
        require(kernel["vocabulary"] == 2051 and kernel["chunk_size"] == 1024 and kernel["tokens"] == 6
                and kernel["seed"] == 20261204 and kernel["seed_search_performed"] is False, "kernel diagnostic budget differs")
        require(set(kernel["comparisons"]) == {"log_probs", "hidden_grad", "weight_grad"}
                and kernel["tolerances"] == {"atol": 2e-6, "rtol": 2e-5}, "kernel diagnostic coverage/tolerance differs")
        for row in kernel["comparisons"].values():
            require(row["finite"] is True and row["matches"] is True and finite_nonnegative(row["max_absolute_error"])
                    and row["max_absolute_error"] <= kernel["tolerances"]["atol"], "recorded CPU kernel error exceeds absolute tolerance")
        return {"locked_packages": 69, "CPU_environment_rejected": True, "CUDA_execution_established": False,
                "recorded_cpu_kernel_errors": {name: row["max_absolute_error"] for name, row in kernel["comparisons"].items()},
                "numerical_kernel_reexecuted": False}

    def run(self):
        for label, action in (
            ("github_zip_digests_complete_json_coverage_and_raw_byte_identity", self.archive_bytes),
            ("canonical_complete_Qwen35_Docker_software_scope", self.cloud_scope),
            ("eight_layer_checkpointed_hybrid_backward_and_LoRA_coverage", self.architecture),
            ("cross_chunk_hybrid_cache_and_generation_report", self.cached_generation),
            ("actual_Docker_reward_ledger_and_first_informative_pair", self.preferences),
            ("same_SFT_sampling_policy_DPO_initialization_and_frozen_reference", self.sft_reference_lineage),
            ("independently_recomputed_DPO_loss_exposures_masks_costs_and_updates", self.dpo_actual_loss_and_exposures),
            ("independent_reload_reports_and_rehashed_negative_probe", self.reloads),
            ("CPU_environment_rejection_and_recorded_kernel_diagnostic", self.cpu_gate),
            ("original_input_bytes_unchanged", self.unchanged),
        ):
            self.check(label, action)
        self.report["ok"] = all(row["ok"] for row in self.report["checks"])
        self.report["audit_script_sha256"] = file_sha256(Path(__file__))
        self.report["shared_arithmetic_audit_script_sha256"] = file_sha256(ROOT / "scripts/audit_phase22_artifacts.py")
        self.report["artifact_input_count"] = len(self.inputs)
        self.report["audit_id"] = canonical_sha256(self.report)
        return self.report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "evidence/phase2_3-2026-12-04")
    parser.add_argument("--archives-dir", type=Path, default=ROOT / "outputs/phase23-artifact-zips")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/phase23-independent-audit.json")
    args = parser.parse_args()
    require(not args.output.exists(), "audit output already exists")
    require(not args.output.resolve().is_relative_to((args.evidence_dir / "raw").resolve()), "audit output must not enter raw artifacts")
    report = Audit23(args.evidence_dir, args.archives_dir).run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"ok": report["ok"], "checks": [{key: row[key] for key in ("name", "ok", "error") if key in row}
                                                     for row in report["checks"]], "report": str(args.output)}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
