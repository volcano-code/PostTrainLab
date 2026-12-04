#!/usr/bin/env python3
"""Read-only independent audit of downloaded Phase 2.2 GitHub JSON artifacts.

This checks real-Docker evidence, lineage and recorded arithmetic. It does not
execute candidate code, start Docker, train/reload models, mutate artifacts, or
promote the tiny software fixture to pretrained/GPU quality evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrainlab.code_eval import _jsonl, _self_hash, _validate_generation, load_eval_bundle
from posttrainlab.comparison import _load_run, compare_evaluations
from posttrainlab.preferences import load_preference_bundle
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.reload import _validate_probe, reload_probe_prefix_sha256
from posttrainlab.training_run import _read_hashed


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return _read_hashed(Path(path))[0]


def probe_report(training_dir, name):
    trained = load(training_dir / f"{name}_result.json")
    descriptor = trained["reload_probe"]
    _self_hash(descriptor, "binding_sha256")
    require(descriptor["files_sha256"] == canonical_sha256(descriptor["files"]), "probe file inventory self hash differs")
    metadata_path = training_dir / "reload_probe/inputs.json"
    require(file_sha256(metadata_path) == descriptor["files"]["inputs.json"], "probe inputs bytes differ")
    metadata = load(metadata_path)
    _validate_probe(metadata, trained, descriptor, name)
    return trained, descriptor, metadata


class Audit:
    def __init__(self, training, generation, commit, run_id):
        self.training, self.generation, self.commit = training, generation, commit
        self.report = {
            "schema_version": 1, "kind": "independent_phase22_downloaded_artifact_audit",
            "expected_source_commit": commit, "github_run_id": run_id, "ok": False,
            "training_artifact_root": str(training), "generation_artifact_root": str(generation),
            "audit_executes_models_or_candidates": False, "checks": [],
            "scope": "raw downloaded JSON/JSONL evidence and arithmetic; real GitHub Docker software fixture only",
            "limitations": [
                "Tiny random model, one synthetic train task, restricted whole-program sampling: no model-quality claim.",
                "No GPU/pretrained Qwen3.5 execution is established by these CPU artifacts.",
                "The CI JSON artifact excludes safetensors and optimizer binaries; audit revalidates reports and available bytes, not fresh numerical execution.",
                "Local hashes are reproducibility bindings rather than signatures; GitHub run/source provenance is checked separately by the parent.",
            ],
        }
        self.inputs = {}
        for root in (training, generation):
            if root.is_dir():
                self.inputs.update({str(p): file_sha256(p) for p in root.rglob("*") if p.is_file()})

    def check(self, label, action):
        try:
            evidence = action()
            self.report["checks"].append({"name": label, "ok": True, "evidence": evidence})
        except Exception as exc:
            self.report["checks"].append({"name": label, "ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def cloud_scope(self):
        training, generation = load(self.training / "smoke_result.json"), load(self.generation / "smoke_result.json")
        for report in (training, generation):
            require(report.get("ok") is True, "a canonical GitHub smoke did not succeed")
            require(report.get("evidence_level") == "software_fixture", "tiny evidence was promoted to real model evidence")
            require(report.get("model_quality_evaluated") is False and report.get("policy_quality_improvement_claimed") is False,
                    "fixture report claims quality")
            require(report.get("gpu_compatibility_verified") is False and report.get("pretrained_qwen35_validated") is False,
                    "CPU fixture claims GPU/pretrained validation")
            require(report.get("real_docker_required") is True, "canonical smoke must require Docker")
        require(training.get("kind") == "dpo_cpu_docker_smoke" and training.get("reward_injected") is False
                and training.get("real_docker_outcomes") is True, "local backend-injected diagnostic is not GitHub Docker evidence")
        require(training.get("predeclared_seed") == 17 and training.get("seed_search_performed") is False,
                "smoke did not retain the predeclared seed/no-search contract")
        require(generation.get("kind") == "dpo_generation_cpu_docker_smoke"
                and generation.get("predictions_injected") is False and generation.get("sandbox_injected") is False,
                "downstream generation/evaluation injection is forbidden")
        require(generation["source_smoke_sha256"] == file_sha256(self.training / "smoke_result.json"), "downstream upstream smoke hash differs")
        require(training["run_result_sha256"] == generation["source_dpo_result_sha256"] == file_sha256(self.training / "training/dpo_result.json"),
                "DPO result hash differs across smoke stages")
        return {"canonical_docker_smokes": 2, "scope": "software_fixture", "seed": 17,
                "downstream_policy_count": generation["policy_count"], "actual_generation_calls": generation["actual_model_generation_calls"]}

    def preferences(self):
        path = self.training / "preferences/preference_manifest.json"
        manifest, pairs, tracked = load_preference_bundle(path, allow_fixture=True)
        require(manifest["backend_injected"] is False, "backend-injected local preferences are not Docker execution evidence")
        require(manifest["source_code"]["revision"] == self.commit and manifest["source_code"]["dirty"] is False,
                "preference source is not the published clean GitHub commit")
        for name, digest in manifest["source_code"]["files"].items():
            local = ROOT / ("sandbox/python_worker.py" if name == "python_worker.py" else "src/posttrainlab/" + name)
            require(file_sha256(local) == digest, f"published collector dependency differs: {name}")
        ledger, _ = _jsonl(path.parent / "rewards.jsonl")
        candidates, _ = _jsonl(path.parent / "candidates.jsonl")
        require(all(event["backend_injected"] is False for event in ledger), "a reward event was backend injected")
        sandbox = manifest["reward_summary"]["sandbox_preflight"]
        source = load(path.parent / "source_rl_manifest.json")
        require(sandbox["image"] == source["protocol"]["sandbox"]["image"], "sandbox did not use frozen image reference")
        require(sandbox["limits"] == source["protocol"]["sandbox"], "sandbox execution limits differ")
        require(isinstance(sandbox.get("docker_version"), str) and bool(sandbox["docker_version"]), "Docker daemon version missing")
        require(sandbox["implementation_sha256"] == canonical_sha256(sandbox["implementation_files"]), "sandbox implementation inventory hash differs")
        for name, digest in sandbox["implementation_files"].items():
            require(manifest["source_code"]["files"][name] == digest, "sandbox implementation differs from collector source")
        outcomes = ledger[2:]
        require(all(row.get("cleanup_confirmed") is True and row.get("candidate_executed") is True and row.get("worker_ready") is True for row in outcomes),
                "whole-program preference samples lack successful isolated execution/cleanup")
        require(manifest["candidate_count"] == 8 and manifest["pair_count"] == 1 and manifest["task_count"] == 1,
                "canonical fixed fixture K/task/pair counts differ")
        require(manifest["policy"]["sampling_support"] == {"kind": "fixture_code_tokens", "token_ids": [5, 6]}, "sampling support is not the explicitly labelled fixture support")
        require({row["reward"] for row in candidates} == {0.0, 1.0}, "fixed samples were not informative")
        selected = pairs[0]
        require(selected["chosen_candidate_id"] == next(row["candidate_id"] for row in candidates if row["reward"] == 1.0), "not the first passing sample")
        require(selected["rejected_candidate_id"] == next(row["candidate_id"] for row in candidates if row["reward"] == 0.0), "not the first failing sample")
        return {"bundle_id": manifest["bundle_id"], "candidate_count": len(candidates), "pair_count": len(pairs),
                "reward_counts": dict(Counter(str(row["reward"]) for row in candidates)), "coverage": manifest["coverage_counts"],
                "docker_version": sandbox["docker_version"], "image_id": sandbox["image_id"], "tracked_bundle_files": len(tracked),
                "generated_tokens": manifest["costs"]["generated_tokens_including_eos"], "generation_seconds": manifest["costs"]["generation_seconds"]}

    def sft_reference_lineage(self):
        preferences = load(self.training / "preferences/preference_manifest.json")
        sft, _, sft_probe = probe_report(self.training / "sft", "sft")
        dpo, _, _ = probe_report(self.training / "training", "dpo")
        source = preferences["initial_sft_adapter"]
        require(source == preferences["policy"]["initial_sft_adapter"] == dpo["initial_sft_adapter"] == dpo["identity"]["initial_sft_adapter"],
                "sampling/init/reference SFT source metadata differ")
        require(source["sft_run_sha256"] == file_sha256(self.training / "sft/sft_result.json")
                and source["files"] == sft["model_artifact_sha256"] and source["sha256"] == sft["model_artifact_identity"],
                "sampling source differs from saved actual SFT")
        require(source["reload_verification"]["reload_report_sha256"] == file_sha256(self.training / "sft/reload_verification.json"),
                "SFT source references different independent reload evidence")
        require(dpo["identity"]["code_revision"] == self.commit and dpo["identity"]["source_dirty"] is False,
                "DPO is not bound to the clean published source commit")
        require(dpo["identity"]["dpo_implementation_sha256"] == file_sha256(ROOT / "src/posttrainlab/dpo.py"), "DPO implementation hash differs")
        require(dpo["run_identity"] == canonical_sha256(dpo["identity"]), "DPO run identity hash differs")
        require(dpo["identity"]["preference_bundle_id"] == preferences["bundle_id"]
                and dpo["identity"]["preference_bundle_sha256"] == file_sha256(self.training / "preferences/preference_manifest.json"),
                "DPO consumed a different preference bundle")
        require(dpo["injected_fixture_sandbox"] is False, "DPO source preferences used an injected backend")
        before = dpo["trainable_parameters"]["before_sha256"]
        require(before == sft_probe["trainable_parameter_sha256"], "DPO policy did not start from actual saved SFT parameter bytes")
        reference, checks = dpo["reference_identity"], dpo["reference_checks"]
        require(reference == dpo["identity"]["reference_identity"] and reference["kind"] == "frozen_initial_sft"
                and reference["initial_sft_adapter_sha256"] == source["sha256"] and reference["frozen"] is True
                and reference["reference_mode"] == "trl_cloned_sft_adapter", "reference is not cloned initial SFT")
        hashes = reference["parameter_sha256"]
        require(reference["parameter_identity"] == canonical_sha256(hashes), "reference inventory hash differs")
        require(hashes == checks["before_parameter_sha256"] == checks["after_parameter_sha256"], "frozen base/reference parameter bytes changed")
        require(all(hashes.get(name.replace(".default.", ".ref.")) == digest for name, digest in before.items()), "reference adapter differs from original SFT bytes")
        require(checks["initial_policy_reference_logits_equal"] is True
                and checks["before_logits_sha256"] == checks["after_logits_sha256"] and checks["after_logits_unchanged"] is True,
                "reference logits were not initially equal and finally unchanged")
        return {"initial_sft_adapter_sha256": source["sha256"], "reference_mode": reference["reference_mode"],
                "policy_adapter_tensors": len(before), "frozen_base_and_reference_tensors": len(hashes),
                "preference_init_reference_same_sft": True}

    def dpo_actual_loss_and_exposures(self):
        path = self.training / "training"
        trained = load(path / "dpo_result.json")
        _, pairs, _ = load_preference_bundle(self.training / "preferences/preference_manifest.json", allow_fixture=True)
        by_id = {row["pair_id"]: row for row in pairs}
        rows, _ = _jsonl(path / "loss_forwards.jsonl", trained["evidence_sha256"]["loss_forwards.jsonl"])
        consumed, _ = _jsonl(path / "consumed_pairs.jsonl", trained["evidence_sha256"]["consumed_pairs.jsonl"])
        require(trained["status"] == "completed" and trained["training_executed"] is True and trained["global_step"] == 2,
                "DPO did not complete two real optimizer updates")
        require(trained["config"]["dpo"]["beta"] == .1 and trained["config"]["dpo"]["loss_type"] == "sigmoid"
                and trained["config"]["dpo"]["label_smoothing"] == 0, "DPO objective differs from standard frozen baseline")
        require(trained["row_preparation"]["retokenization"] is False and trained["row_preparation"]["eos_insertion"] is False,
                "actual generated token sequence was rewritten")
        require(trained["dev_data_consumed"] is False and trained["test_data_consumed"] is False, "DPO consumed held-out data")
        exposures, totals, reconstructed, losses, errors = Counter(), Counter(), [], [], []
        stable_reference = {}
        for row in rows:
            ids = row["pair_ids"]
            require(ids and all(key in by_id for key in ids), "loss contains an unadmitted preference pair")
            require(row["reference_adapter"] == "ref" and row["completion_masks_verified"] is True and row["standard_sigmoid_loss_verified"] is True,
                    "loss forward lacks actual completion-mask/ref/objective checks")
            policy, reference = row["policy_completion_logps"], row["reference_completion_logps"]
            require(len(policy) == len(reference) == 2 * len(ids) and all(math.isfinite(value) for value in policy + reference), "invalid recorded completion log probabilities")
            expected_losses = []
            lengths, prompt_count, completion_count = [], 0, 0
            for index, pair_id in enumerate(ids):
                pair = by_id[pair_id]
                prompt, chosen, rejected = pair["prompt_input_ids"], pair["chosen_input_ids"], pair["rejected_input_ids"]
                chosen_sequence, rejected_sequence = prompt + chosen, prompt + rejected
                lengths.extend([len(chosen_sequence), len(rejected_sequence)])
                prompt_count += 2 * len(prompt)
                completion_count += len(chosen) + len(rejected)
                margin = .1 * ((policy[index] - reference[index]) - (policy[index + len(ids)] - reference[index + len(ids)]))
                expected_losses.append(max(-margin, 0) + math.log1p(math.exp(-abs(margin))))
                current_reference = (reference[index], reference[index + len(ids)])
                require(pair_id not in stable_reference or stable_reference[pair_id] == current_reference, "reference log probabilities changed on identical pair")
                stable_reference[pair_id] = current_reference
                reconstructed.append({
                    "pair_id": pair_id, "task_id": pair["task_id"], "before_optimizer_step": row["before_optimizer_step"],
                    "chosen_sequence_sha256": canonical_sha256(chosen_sequence),
                    "chosen_prefix_plus_next_token_sha256": reload_probe_prefix_sha256(chosen_sequence),
                    "chosen_sequence_length": len(chosen_sequence), "rejected_sequence_sha256": canonical_sha256(rejected_sequence),
                    "prompt_tokens": len(prompt), "chosen_tokens": len(chosen), "rejected_tokens": len(rejected),
                })
            expected = math.fsum(expected_losses) / len(ids)
            error = abs(expected - row["loss"])
            require(math.isclose(expected, row["loss"], abs_tol=1e-6, rel_tol=1e-5), "independently recomputed standard DPO loss differs")
            counts = {"pairs": len(ids), "sequences": 2 * len(ids), "input_tokens": sum(lengths),
                      "completion_tokens": completion_count, "prompt_tokens": prompt_count,
                      "padding_tokens": max(lengths) * len(lengths) - sum(lengths)}
            require(counts == row["counts"], "actual loss token counts differ from sampled raw sequence")
            exposures.update(ids)
            totals.update(batches=1, **counts, policy_input_tokens=counts["input_tokens"], reference_input_tokens=counts["input_tokens"],
                          policy_completion_tokens=completion_count, reference_completion_tokens=completion_count)
            losses.append(row["loss"])
            errors.append(error)
        require(consumed == reconstructed, "consumed pair ledger differs from actual loss forwards")
        require(dict(exposures) == trained["cost"]["trained_pair_exposures"] and dict(totals) == trained["cost"]["loss_forwards"], "reported training exposures/costs differ")
        require(list(exposures) == trained["consumed_ids"]["train"], "consumed pair IDs differ from training report")
        parameters, validation = trained["trainable_parameters"], trained["validation"]
        changed = [name for name in parameters["tensor_names"] if parameters["before_sha256"][name] != parameters["after_sha256"][name]]
        require(changed and changed == validation["changed_parameter_names"] and len(changed) == validation["changed_parameter_tensor_count"], "policy changed-tensor evidence differs")
        require(validation["actual_optimizer_state_steps"] == [2] * len(parameters["tensor_names"]), "AdamW state did not complete both steps")
        require(len(trained["gradient_steps"]) == 2 and all(math.isfinite(row["gradient_l2_norm"]) and row["gradient_l2_norm"] > 0 for row in trained["gradient_steps"]), "finite nonzero per-step gradients missing")
        return {"actual_loss_calls": len(rows), "pair_exposures": sum(exposures.values()), "losses": losses,
                "independent_loss_max_absolute_error": max(errors), "loss_token_costs": dict(totals),
                "changed_policy_tensors": len(changed), "optimizer_steps": 2}

    def reloads(self):
        evidence = {}
        _, pairs, _ = load_preference_bundle(self.training / "preferences/preference_manifest.json", allow_fixture=True)
        by_id = {row["pair_id"]: row for row in pairs}
        for method, directory, report_path in (("sft", self.training / "sft", self.training / "sft/reload_verification.json"),
                                                ("dpo", self.training / "training", self.training / "reload_verification.json")):
            trained, descriptor, metadata = probe_report(directory, method)
            report = load(report_path)
            require(report["kind"] == f"{method}_reload_verification" and report["ok"] is True and report["status"] == "passed", "independent reload did not pass")
            require(report["numerical_match"] is True and report["trainable_parameter_bytes_match"] is True
                    and report["artifact_inputs_unchanged"] is True and report["independent_process"] is True, "reload evidence lacks numerical/byte/process guarantees")
            require(report["training_report_sha256"] == file_sha256(directory / f"{method}_result.json")
                    and report["model_artifact_identity"] == trained["model_artifact_identity"]
                    and report["model_artifact_identity"] == canonical_sha256(trained["model_artifact_sha256"])
                    and report["probe_binding_sha256"] == descriptor["binding_sha256"], "reload identity differs from training/probe")
            require(report["capture_process_instance"] == metadata["capture_process_instance"]
                    and report["verification_process_instance"] != report["capture_process_instance"], "reload reused the originating process")
            require(report["runtime"] == metadata["runtime"] and report["environment_versions"] == trained["environment_versions"], "reload runtime differs from training")
            require(report["trainable_parameter_identity"] == metadata["trainable_parameter_identity"], "reload trainable byte identity differs")
            require(len(report["comparison"]) == len(metadata["probes"]), "numerical comparison lacks probe coverage")
            for original, measured in zip(metadata["probes"], report["comparison"], strict=True):
                require(measured["sample_id"] == original["sample_id"] and measured["tolerance_violations"] == 0
                        and measured["input_tokens"] == len(original["input_ids"]), "probe numerical coverage differs")
                if method == "dpo":
                    pair = by_id[original["pair_id"]]
                    sequence = pair["prompt_input_ids"] + pair["chosen_input_ids"]
                    require(original["source_sequence_sha256"] == canonical_sha256(sequence)
                            and original["input_ids"] == sequence[:min(len(sequence)-1, 256)]
                            and original["target_token_id"] == sequence[min(len(sequence)-1, 256)], "DPO reload probe does not bind actually trained chosen sequence")
            require(report["max_absolute_error"] == max(item["max_absolute_error"] for item in report["comparison"]), "reload numerical aggregate differs")
            evidence[method] = {"probe_count": len(metadata["probes"]), "max_absolute_error": report["max_absolute_error"],
                                "verified_parameter_tensors": report["trainable_parameter_tensor_count"]}
        negative = load(self.training / "negative_reload_verification.json")
        bad_training = load(self.training / "negative_probe_training/dpo_result.json")
        require(negative["ok"] is False and negative["numerical_match"] is False and negative["trainable_parameter_bytes_match"] is True
                and negative["max_absolute_error"] >= .9, "rehashed corrupted pre-save numerical probe was not actually rejected")
        require(negative["training_report_sha256"] == file_sha256(self.training / "negative_probe_training/dpo_result.json")
                and negative["model_artifact_identity"] == bad_training["model_artifact_identity"], "negative reload source identity differs")
        rejected = load(self.generation / "rejected_reload_report.json")
        require(rejected["ok"] is False and not (self.generation / "rejected_reload").exists(), "failed reload reached downstream generation")
        evidence["negative_corrupted_probe_max_absolute_error"] = negative["max_absolute_error"]
        evidence["negative_reload_rejected_before_inference"] = True
        return evidence

    def generation_and_paired_evaluation(self):
        bundle_path = self.generation / "eval_bundle/bundle_manifest.json"
        bundle, tasks, _ = load_eval_bundle(bundle_path, include_private=False)
        require(bundle["fixture"] is True and bundle["split"] == "dev" and len(tasks) == 3, "downstream fixture does not use three frozen dev tasks")
        metrics, policy_hashes, image_ids, execution_hashes = {}, {}, set(), set()
        trained = {"sft": load(self.training / "sft/sft_result.json"), "dpo": load(self.training / "training/dpo_result.json")}
        for name in ("base", "sft", "dpo"):
            generation_path = self.generation / f"{name}_generation/generation_manifest.json"
            prediction_path = generation_path.parent / "predictions.jsonl"
            generation = load(generation_path)
            predictions, prediction_hash = _jsonl(prediction_path)
            _validate_generation(generation, bundle, prediction_hash, len(predictions), True)
            require(generation["code_revision"] == self.commit and generation["code_dirty"] is False
                    and generation["model_execution_verified"] is True and generation["loading_api"] == "saved_offline_fixture", "downstream did not load saved weights under clean published source")
            require([row["task_id"] for row in predictions] == bundle["task_ids"] and all(row["attempt"] == 1 for row in predictions), "generation is not exactly one attempt per frozen task")
            require(generation["config"]["generation"]["do_sample"] is False
                    and generation["config"]["generation"]["max_new_tokens"] == 1, "downstream is not predeclared unrestricted greedy generation")
            require(generation["policy"]["training_stage"] == name, "downstream policy label differs from actual training method")
            if name == "base":
                require(generation["adapter"] is None and generation["policy"]["adapter_sha256"] is None, "base policy unexpectedly has an adapter")
            else:
                require(generation["adapter"]["sha256"] == generation["policy"]["adapter_sha256"] == trained[name]["model_artifact_identity"], "downstream generation loaded a different adapter")
                verification = self.training / ("sft/reload_verification.json" if name == "sft" else "reload_verification.json")
                require(generation["adapter"]["reload_verification"]["reload_report_sha256"] == file_sha256(verification), "downstream did not bind the actual independent reload")
                if name == "dpo":
                    require(generation["adapter"]["initial_sft_adapter"] == trained[name]["initial_sft_adapter"]
                            and generation["adapter"]["reference_identity"] == trained[name]["reference_identity"], "DPO source/reference lineage was lost downstream")
            eval_path = self.generation / f"{name}_evaluation/evaluation_manifest.json"
            evaluated, outcomes = _load_run(eval_path)
            require(evaluated["code_revision"] == self.commit and evaluated["generation_manifest_sha256"] == file_sha256(generation_path)
                    and evaluated["generation_manifest_id"] == generation["manifest_id"], "evaluation is not linked to actual generated bytes")
            require(evaluated["fixture"] is True and evaluated["model_quality_evaluated"] is False, "tiny dev evaluation claims model quality")
            require(evaluated["policy_sha256"] == generation["policy_sha256"], "evaluation policy differs from generation")
            require(evaluated["sandbox_preflight"]["image"] == bundle["protocol"]["sandbox"]["image"], "evaluation uses a different Docker image reference")
            require(bool(evaluated["sandbox_preflight"].get("docker_version")), "evaluation lacks actual daemon metadata")
            tokens = sum(row["completion_tokens"] for row in predictions)
            require(tokens == generation["costs"]["generated_tokens_including_eos"] == 3, "downstream completion cost differs")
            require([row["completion_tokens"] for row in outcomes] == [row["completion_tokens"] for row in predictions], "evaluation token counts differ from actual predictions")
            metrics[name] = {"correct": sum(row["success"] for row in outcomes), "tasks": len(outcomes),
                             "statuses": dict(Counter(row["status"] for row in outcomes)), "generated_tokens": tokens}
            policy_hashes[name] = generation["policy_sha256"]
            image_ids.add(evaluated["sandbox_preflight"]["image_id"])
            execution_hashes.add(evaluated["execution_config_sha256"])
        require(len(image_ids) == len(execution_hashes) == 1 and len(set(policy_hashes.values())) == 3, "policies are not distinct under a common evaluation runtime/backend")
        summaries = {}
        for left, right in (("base", "sft"), ("sft", "dpo")):
            saved = load(self.generation / f"{left}_vs_{right}.json")
            recomputed = compare_evaluations(self.generation / f"{left}_evaluation/evaluation_manifest.json",
                                             self.generation / f"{right}_evaluation/evaluation_manifest.json",
                                             bootstrap_samples=saved["bootstrap"]["samples"], seed=saved["bootstrap"]["seed"])
            require(saved == recomputed and saved["ok"] is True and saved["model_quality_comparison"] is False,
                    "independently recomputed paired statistics differ or imply model quality")
            summaries[f"{left}_vs_{right}"] = {key: saved[key] for key in ("task_count", "both_pass", "both_fail", "right_wins", "right_losses", "pass_at_1_difference", "mcnemar_exact_two_sided_p")}
        return {"fixture_metrics": metrics, "comparisons_recomputed": summaries, "same_docker_image_id": next(iter(image_ids)), "actual_generation_calls": 9}

    def unchanged(self):
        changed = [name for name, digest in self.inputs.items() if not Path(name).is_file() or file_sha256(Path(name)) != digest]
        require(not changed, "downloaded artifact bytes changed during audit: " + ", ".join(changed))
        return {"files_read_only_verified": len(self.inputs), "artifact_file_inventory_sha256": canonical_sha256(self.inputs)}

    def run(self):
        for label, action in (
            ("canonical_github_docker_scope_and_no_quality_claim", self.cloud_scope),
            ("actual_docker_rewards_full_coverage_and_deterministic_pairs", self.preferences),
            ("same_actual_sft_sampling_init_and_frozen_reference", self.sft_reference_lineage),
            ("actual_loss_arithmetic_consumed_pairs_masks_costs_and_updates", self.dpo_actual_loss_and_exposures),
            ("fresh_process_reload_and_corrupted_probe_negative_control", self.reloads),
            ("saved_weight_generation_actual_docker_eval_and_recomputed_pairs", self.generation_and_paired_evaluation),
            ("original_artifact_bytes_unchanged", self.unchanged),
        ):
            self.check(label, action)
        self.report["ok"] = all(row["ok"] for row in self.report["checks"])
        self.report["artifact_inputs"] = self.inputs
        self.report["audit_script_sha256"] = file_sha256(Path(__file__))
        self.report["audit_id"] = canonical_sha256(self.report)
        return self.report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--generation-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--github-run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "audit output must be a new file")
    audit = Audit(args.training_dir.resolve(), args.generation_dir.resolve(), args.expected_commit, args.github_run_id)
    report = audit.run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"ok": report["ok"], "checks": report["checks"], "limitations": report["limitations"], "report": str(args.output)}, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
