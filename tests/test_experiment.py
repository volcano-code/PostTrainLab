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
                                  ("mbpp_code_eval_v1.json", "protocol.json")):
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
