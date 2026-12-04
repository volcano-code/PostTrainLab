"""Orchestrator integrity tests. Mocked stages are never experimental evidence."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.experiment import _bind_stage_files, _run_stage, _stop_process, run_experiment, validate_experiment_config
from posttrainlab.ingestion import import_mbpp
from posttrainlab.provenance import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class ExperimentIntegrityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "run"
        source = json.loads((ROOT / "configs/datasets/mbpp_sanitized.json").read_text())
        raw = [{"task_id": task, "prompt": f"Implement the distinct function for task {task}.",
                "code": f"def task_{task}(x):\n    return x + {task}\n",
                "test_list": [f"assert task_{task}(1) == {task + 1}"],
                "test_imports": [], "source_file": "unit-test.json"} for task in (11, 511, 601)]
        raw_path = self.root / "raw.json"
        write(raw_path, raw)
        source.update(sha256=file_sha256(raw_path), expected_records=3,
                      expected_split_counts={"train": 1, "dev": 1, "test": 1, "prompt": 0})
        admitted = import_mbpp(raw_path, self.root / "data", source)
        self.assertTrue(admitted["ok"], admitted)
        for source_name, name in (("qwen35_2b_sft_pilot.json", "sft.json"),
                                  ("qwen35_2b_generation.json", "generation.json"),
                                  ("mbpp_code_eval_v1.json", "protocol.json"),
                                  ("qwen35_2b_grpo_train.json", "grpo.json"),
                                  ("qwen35_2b_dpo_train.json", "dpo.json"),
                                  ("qwen35_2b_preferences.json", "preferences.json")):
            (self.root / name).write_bytes((ROOT / "configs" / source_name).read_bytes())
        self.config = {
            "schema_version": 1, "name": "unit-orchestration-only",
            "admission": "data/admission_manifest.json", "sft_config": "sft.json",
            "generation_config": "generation.json", "eval_protocol": "protocol.json",
            "split": "dev", "stage_timeout_seconds": 60,
        }
        self.path = self.root / "experiment.json"
        write(self.path, self.config)
        self.checkout = patch("posttrainlab.cli.code_checkout", return_value=("a" * 40, False)).start()
        self.addCleanup(patch.stopall)

    def launch(self, **kwargs):
        return run_experiment(self.path, self.output, **kwargs)

    def enable_grpo(self):
        self.config["grpo_config"] = "grpo.json"
        write(self.path, self.config)

    def enable_dpo(self):
        self.config.update(dpo_config="dpo.json", preference_config="preferences.json")
        write(self.path, self.config)

    def contract_stage(self, root, name, args, timeout):
        """Mock subprocess envelopes only; never genuine training/evaluation evidence."""
        for flag in ("--output-dir", "--run-dir"):
            if flag in args:
                directory = Path(args[args.index(flag) + 1])
                directory.mkdir()
                write(directory / "contract_test_only.json", {"stage": name})
        result = {"ok": True, "scope": "contract_test_only"}
        if name in ("reload", "grpo_reload", "dpo_reload"):
            result.update(evidence_level="real_data_sft" if name == "reload" else f"real_data_{name.removesuffix('_reload')}",
                          independent_process=True, numerical_match=True)
            write(Path(args[args.index("--report") + 1]), result)
        if name == "preferences":
            result.update(kind="frozen_dpo_preference_bundle", fixture=False, evidence_level="model_preferences",
                          collection_executed=True, fixed_sft_policy=True, seed_search=False,
                          artifact_inputs_unchanged=True, pair_count=1)
        if name.startswith("comparison"):
            result.update(fixture=False, model_quality_comparison=True)
        return ({"name": name, "ok": True, "log": {"path": f"logs/{name}.log"},
                 "errors": [], "report": None}, result)

    def test_check_only_opens_no_test_data_and_creates_no_run_or_subprocess(self):
        (self.root / "data/test.jsonl").unlink()
        (self.root / "data/verifiers/test.jsonl").unlink()
        with patch("posttrainlab.experiment._run_stage") as stage:
            result = self.launch(check_only=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["status"], "inputs_validated")
        self.assertFalse(result["experiment_executed"])
        self.assertFalse(result["hardware_preflight_executed"])
        self.assertFalse(result["gpu_execution_verified"])
        self.assertFalse(self.output.exists())
        stage.assert_not_called()

    def test_unknown_fields_boolean_timeout_and_implicit_split_rejected(self):
        for field, value in (("unexpected", True), ("stage_timeout_seconds", True), ("split", None)):
            config = {**self.config, field: value}
            self.assertTrue(validate_experiment_config(config))
        for value in (None, "", " ", True):
            self.assertTrue(validate_experiment_config({**self.config, "grpo_config": value}))

    def test_grpo_check_only_validates_train_verifiers_without_test_or_subprocess(self):
        self.enable_grpo()
        (self.root / "data/test.jsonl").unlink()
        (self.root / "data/verifiers/test.jsonl").unlink()
        with patch("posttrainlab.experiment._run_stage") as stage:
            result = self.launch(check_only=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["kind"], "base_sft_grpo_experiment")
        self.assertEqual(result["policies"], ["base", "sft", "sft_grpo"])
        self.assertEqual(result["rl_input_preflight"]["task_ids"], ["mbpp:601"])
        self.assertIn(str(self.root / "data/verifiers/train.jsonl"), result["inputs"])
        self.assertFalse(result["rl_input_preflight"]["test_content_consumed"])
        self.assertFalse(result["model_quality_comparison"])
        self.assertFalse(self.output.exists())
        stage.assert_not_called()

    def test_grpo_configuration_model_precision_lora_license_and_tail_mismatch_rejected(self):
        self.enable_grpo()
        original = json.loads((self.root / "grpo.json").read_text())
        for transform in (
            lambda value: value["model"].update(revision="f" * 40),
            lambda value: value["grpo"].update(device="cpu", dtype="float32"),
            lambda value: value["grpo"]["lora"].update(r=8),
            lambda value: value["grpo"]["lora"].update(target_modules=["q_proj"]),
            lambda value: value.update(allowed_data_licenses=["MIT"]),
            lambda value: value["grpo"].update(batch_size=4),
        ):
            changed = copy.deepcopy(original)
            transform(changed)
            write(self.root / "grpo.json", changed)
            result = self.launch(check_only=True)
            self.assertFalse(result["ok"], result)
            self.assertFalse(self.output.exists())

    def test_grpo_missing_or_changed_train_verifiers_fail_before_hardware(self):
        self.enable_grpo()
        verifier = self.root / "data/verifiers/train.jsonl"
        original = verifier.read_bytes()
        for data in (original + b"{}\n", None):
            if data is None:
                verifier.unlink()
            else:
                verifier.write_bytes(data)
            with patch("posttrainlab.experiment._run_stage") as stage:
                result = self.launch(check_only=True)
            self.assertFalse(result["ok"], result)
            self.assertFalse(self.output.exists())
            stage.assert_not_called()

    def test_grpo_contract_stages_reuse_bundle_and_bind_both_reload_reports(self):
        self.enable_grpo()
        with patch("posttrainlab.experiment._run_stage", side_effect=self.contract_stage) as execute:
            result = self.launch()
        self.assertTrue(result["ok"], result)
        expected_order = ["doctor", "sandbox", "freeze_tasks", "base_generation", "base_evaluation",
                          "sft", "reload", "sft_generation", "sft_evaluation", "comparison",
                          "freeze_rl_tasks", "grpo", "grpo_reload", "grpo_generation", "grpo_evaluation",
                          "comparison_sft_grpo", "comparison_base_grpo"]
        self.assertEqual(result["stage_order"], expected_order)
        self.assertEqual([call.args[1] for call in execute.call_args_list], expected_order)
        by_name = {call.args[1]: call.args[2] for call in execute.call_args_list}
        for name in ("base_generation", "sft_generation", "grpo_generation", "base_evaluation", "sft_evaluation", "grpo_evaluation"):
            args = by_name[name]
            self.assertEqual(args[args.index("--bundle") + 1], str(self.output / "bundle/bundle_manifest.json"))
        args = by_name["grpo"]
        self.assertEqual(args[args.index("--sft-run") + 1], str(self.output / "sft/training_run.json"))
        self.assertEqual(args[args.index("--sft-reload") + 1], str(self.output / "sft/reload_verification.json"))
        for kind in ("sft", "grpo"):
            config = json.loads((self.output / f"configs/{kind}_generation.json").read_text())
            self.assertEqual(config[f"{kind}_run"], str(self.output / kind / "training_run.json"))
            self.assertEqual(config[f"{kind}_reload"], str(self.output / kind / "reload_verification.json"))
            self.assertEqual(config["generation"], json.loads((self.root / "generation.json").read_text())["generation"])
        self.assertEqual(set(result["comparisons"]), {"base_vs_sft", "sft_vs_grpo", "base_vs_grpo"})
        self.assertEqual(result["comparison"], result["comparisons"]["base_vs_sft"])
        self.assertEqual(result["statistical_scope"]["multiplicity_adjustment"], "none")
        self.assertFalse(result["statistical_scope"]["overall_winner_claimed"])

    def test_grpo_reload_must_be_independent_numerical_and_real_before_generation(self):
        self.enable_grpo()
        for field, value in (("independent_process", False), ("numerical_match", False),
                             ("evidence_level", "software_fixture")):
            self.output = self.root / f"run-{field}"
            def stage(root, name, args, timeout):
                record, result = self.contract_stage(root, name, args, timeout)
                if name == "grpo_reload":
                    result[field] = value
                return record, result
            with patch("posttrainlab.experiment._run_stage", side_effect=stage) as execute:
                result = self.launch()
            self.assertFalse(result["ok"], result)
            self.assertFalse(result["model_quality_comparison"])
            self.assertEqual(execute.call_args_list[-1].args[1], "grpo_reload")
            self.assertNotIn("sft_vs_grpo", result["comparisons"])

    def test_grpo_partial_pairwise_comparisons_cannot_mark_experiment_complete(self):
        self.enable_grpo()
        def stage(root, name, args, timeout):
            record, result = self.contract_stage(root, name, args, timeout)
            if name == "comparison_base_grpo":
                result.update(fixture=True, model_quality_comparison=False)
            return record, result
        with patch("posttrainlab.experiment._run_stage", side_effect=stage):
            result = self.launch()
        self.assertFalse(result["ok"])
        self.assertFalse(result["model_quality_comparison"])
        self.assertEqual(set(result["comparisons"]), {"base_vs_sft", "sft_vs_grpo"})

    def test_grpo_train_verifier_mutation_between_stages_aborts(self):
        self.enable_grpo()
        def stage(root, name, args, timeout):
            (self.root / "data/verifiers/train.jsonl").write_text("{}\n")
            return self.contract_stage(root, name, args, timeout)
        with patch("posttrainlab.experiment._run_stage", side_effect=stage) as execute:
            result = self.launch()
        self.assertFalse(result["ok"])
        self.assertEqual(execute.call_count, 1)
        self.assertTrue(any("input changed" in error for error in result["errors"]))

    def test_dpo_and_preference_configs_are_an_indivisible_pair(self):
        for field in ("dpo_config", "preference_config"):
            self.assertTrue(validate_experiment_config({**self.config, field: "config.json"}))
        self.enable_dpo()
        self.assertEqual(validate_experiment_config(self.config), [])

    def test_dpo_check_only_binds_train_verifiers_without_test_content_or_run(self):
        self.enable_dpo()
        (self.root / "data/test.jsonl").unlink()
        (self.root / "data/verifiers/test.jsonl").unlink()
        with patch("posttrainlab.experiment._run_stage") as stage:
            result = self.launch(check_only=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["kind"], "base_sft_dpo_experiment")
        self.assertEqual(result["policies"], ["base", "sft", "sft_dpo"])
        self.assertEqual(result["rl_input_preflight"]["task_ids"], ["mbpp:601"])
        self.assertIn(str(self.root / "data/verifiers/train.jsonl"), result["inputs"])
        self.assertFalse(result["rl_input_preflight"]["test_content_consumed"])
        self.assertFalse(result["training_compute_matched"])
        self.assertFalse(self.output.exists())
        stage.assert_not_called()

    def test_dpo_model_runtime_lora_license_and_truncation_mismatch_rejected(self):
        self.enable_dpo()
        original = json.loads((self.root / "dpo.json").read_text())
        for transform in (
            lambda value: value["model"].update(revision="f" * 40),
            lambda value: value["dpo"].update(device="cpu", dtype="float32"),
            lambda value: value["dpo"]["lora"].update(r=8),
            lambda value: value["dpo"]["lora"].update(target_modules=["q_proj"]),
            lambda value: value.update(allowed_data_licenses=["MIT"]),
            lambda value: value["dpo"].update(max_length=2559),
        ):
            changed = copy.deepcopy(original)
            transform(changed)
            write(self.root / "dpo.json", changed)
            result = self.launch(check_only=True)
            self.assertFalse(result["ok"], result)
            self.assertFalse(self.output.exists())

    def test_preference_model_runtime_and_license_mismatch_rejected(self):
        self.enable_dpo()
        original = json.loads((self.root / "preferences.json").read_text())
        for transform in (
            lambda value: value["model"].update(revision="f" * 40),
            lambda value: value["runtime"].update(device="cpu", dtype="float32"),
            lambda value: value.update(allowed_data_licenses=["MIT"]),
        ):
            changed = copy.deepcopy(original)
            transform(changed)
            write(self.root / "preferences.json", changed)
            result = self.launch(check_only=True)
            self.assertFalse(result["ok"], result)
            self.assertFalse(self.output.exists())

    def test_four_policy_contract_shares_sft_origin_and_eval_bundle_across_25_stages(self):
        self.enable_dpo()
        self.enable_grpo()
        with patch("posttrainlab.experiment._run_stage", side_effect=self.contract_stage) as execute:
            result = self.launch()
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(result["stage_order"]), 25)
        self.assertEqual(result["policies"], ["base", "sft", "sft_dpo", "sft_grpo"])
        self.assertEqual(result["kind"], "base_sft_dpo_grpo_experiment")
        self.assertEqual(result["stage_order"].count("freeze_rl_tasks"), 1)
        by_name = {call.args[1]: call.args[2] for call in execute.call_args_list}
        for name in ("preferences", "dpo", "grpo"):
            args = by_name[name]
            self.assertEqual(args[args.index("--sft-run") + 1], str(self.output / "sft/training_run.json"))
            self.assertEqual(args[args.index("--sft-reload") + 1], str(self.output / "sft/reload_verification.json"))
        args = by_name["dpo"]
        self.assertEqual(args[args.index("--bundle") + 1], str(self.output / "preferences/preference_manifest.json"))
        for method in ("base", "sft", "dpo", "grpo"):
            for step in ("generation", "evaluation"):
                args = by_name[f"{method}_{step}"]
                self.assertEqual(args[args.index("--bundle") + 1], str(self.output / "bundle/bundle_manifest.json"))
        self.assertEqual(result["statistical_scope"]["planned_pairwise_comparisons"], 6)
        self.assertEqual(set(result["comparisons"]), {"base_vs_sft", "sft_vs_dpo", "base_vs_dpo", "sft_vs_grpo", "base_vs_grpo", "dpo_vs_grpo"})
        self.assertFalse(result["training_compute_matched"])
        self.assertFalse(result["statistical_scope"]["overall_winner_claimed"])
        dpo = json.loads((self.output / "configs/dpo_generation.json").read_text())
        self.assertEqual(dpo["dpo_run"], str(self.output / "dpo/training_run.json"))
        self.assertEqual(dpo["dpo_reload"], str(self.output / "dpo/reload_verification.json"))

    def test_invalid_or_fixture_preferences_stop_before_dpo(self):
        self.enable_dpo()
        for field, value in (("fixture", True), ("evidence_level", "software_fixture"), ("pair_count", 0),
                             ("pair_count", True), ("fixed_sft_policy", False), ("seed_search", True),
                             ("artifact_inputs_unchanged", False), ("collection_executed", False)):
            self.output = self.root / f"run-{field}-{value}"
            def stage(root, name, args, timeout):
                record, result = self.contract_stage(root, name, args, timeout)
                if name == "preferences":
                    result[field] = value
                return record, result
            with patch("posttrainlab.experiment._run_stage", side_effect=stage) as execute:
                result = self.launch()
            self.assertFalse(result["ok"], result)
            self.assertFalse(result["model_quality_comparison"])
            self.assertEqual(execute.call_args_list[-1].args[1], "preferences")

    def test_dpo_reload_gate_stops_before_generation_and_grpo_branch(self):
        self.enable_dpo()
        self.enable_grpo()
        for field, value in (("independent_process", False), ("numerical_match", False),
                             ("evidence_level", "software_fixture")):
            self.output = self.root / f"run-dpo-{field}"
            def stage(root, name, args, timeout):
                record, result = self.contract_stage(root, name, args, timeout)
                if name == "dpo_reload":
                    result[field] = value
                return record, result
            with patch("posttrainlab.experiment._run_stage", side_effect=stage) as execute:
                result = self.launch()
            self.assertFalse(result["ok"], result)
            self.assertFalse(result["model_quality_comparison"])
            self.assertEqual(execute.call_args_list[-1].args[1], "dpo_reload")

    def test_final_dpo_grpo_comparison_failure_retains_prior_reports_without_quality_claim(self):
        self.enable_dpo()
        self.enable_grpo()
        def stage(root, name, args, timeout):
            record, result = self.contract_stage(root, name, args, timeout)
            if name == "comparison_dpo_grpo":
                result.update(fixture=True, model_quality_comparison=False)
            return record, result
        with patch("posttrainlab.experiment._run_stage", side_effect=stage):
            result = self.launch()
        self.assertFalse(result["ok"], result)
        self.assertFalse(result["model_quality_comparison"])
        self.assertEqual(len(result["comparisons"]), 5)
        self.assertNotIn("dpo_vs_grpo", result["comparisons"])

    def test_mismatched_model_budget_precision_and_baseline_adapter_rejected(self):
        original = json.loads((self.root / "generation.json").read_text())
        for transform in (
            lambda value: value["model"].update(revision="f" * 40),
            lambda value: value["generation"].update(max_new_tokens=511),
            lambda value: value["runtime"].update(device="cpu", dtype="float32"),
            lambda value: value.update(sft_run="old/training_run.json"),
        ):
            changed = copy.deepcopy(original)
            transform(changed)
            write(self.root / "generation.json", changed)
            self.assertFalse(self.launch(check_only=True)["ok"])

    def test_dirty_source_missing_config_and_existing_output_rejected(self):
        self.checkout.return_value = ("a" * 40, True)
        self.assertFalse(self.launch(check_only=True)["ok"])
        self.checkout.return_value = ("a" * 40, False)
        self.output.mkdir()
        keep = self.output / "keep.txt"
        keep.write_text("keep")
        self.assertFalse(self.launch()["ok"])
        self.assertEqual(keep.read_text(), "keep")

    def test_hardware_failure_stops_before_loading_models_and_persists_partial_report(self):
        def stage(root, name, args, timeout):
            return {"name": name, "ok": False, "log": {"path": "logs/doctor.log"},
                    "errors": ["unit-test GPU unavailable"], "report": None}, {"ok": False}
        with patch("posttrainlab.experiment._run_stage", side_effect=stage) as execute:
            result = self.launch()
        self.assertFalse(result["ok"])
        self.assertFalse(result["model_quality_comparison"])
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(result["stages"][0]["name"], "doctor")
        persisted = json.loads((self.output / "experiment_manifest.json").read_text())
        claimed = persisted.pop("manifest_id")
        self.assertEqual(claimed, canonical_sha256(persisted))
        self.assertEqual(persisted["status"], "failed")

    def test_input_mutation_between_stages_aborts(self):
        def stage(root, name, args, timeout):
            (self.root / "generation.json").write_text("{}")
            return {"name": name, "ok": True, "log": {"path": "logs/doctor.log"},
                    "errors": [], "report": None}, {"ok": True}
        with patch("posttrainlab.experiment._run_stage", side_effect=stage) as execute:
            result = self.launch()
        self.assertFalse(result["ok"])
        self.assertTrue(any("input changed" in error for error in result["errors"]))
        self.assertEqual(execute.call_count, 1)

    def test_stage_artifact_mutation_and_symlink_are_rejected(self):
        artifact = self.root / "sft"
        artifact.mkdir()
        path = artifact / "training_run.json"
        write(path, {"scope": "unit_test_mock"})
        tracked = {}
        _bind_stage_files(self.root, "sft", tracked)
        write(path, {"scope": "changed"})
        with self.assertRaisesRegex(ValueError, "prior stage artifact changed"):
            _bind_stage_files(self.root, "reload", tracked)
        tracked.clear()
        (artifact / "link").symlink_to(path)
        with self.assertRaisesRegex(ValueError, "symlink"):
            _bind_stage_files(self.root, "sft", tracked)

    def test_actual_child_process_uses_file_report_not_stdout_parsing(self):
        (self.root / "stages").mkdir()
        (self.root / "logs").mkdir()
        record, result = _run_stage(self.root, "unit_doctor", ["doctor"], 30)
        self.assertTrue(record["ok"], record)
        self.assertTrue(result["ok"])
        self.assertNotEqual(record["process_id"], __import__("os").getpid())
        self.assertEqual(file_sha256(self.root / record["report"]["path"]), record["report"]["sha256"])

    def test_managed_sigterm_runs_child_finally_before_forced_kill(self):
        # This is trusted controller test code, never a candidate program.
        ready, cleaned = self.root / "ready", self.root / "cleaned"
        script = ("from posttrainlab.cli import main\nfrom pathlib import Path\nimport time\n"
                  "main(['doctor'])\ntry:\n"
                  f"    Path({str(ready)!r}).write_text('ready')\n    time.sleep(30)\n"
                  f"finally:\n    Path({str(cleaned)!r}).write_text('cleaned')\n")
        env = {**os.environ, "POSTTRAINLAB_MANAGED_STAGE": "1"}
        process = subprocess.Popen([sys.executable, "-c", script], env=env, start_new_session=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(ready.exists())
            self.assertFalse(_stop_process(process))
            self.assertTrue(cleaned.exists())
            self.assertNotEqual(process.returncode, 0)
        finally:
            _stop_process(process)


if __name__ == "__main__":
    unittest.main()
