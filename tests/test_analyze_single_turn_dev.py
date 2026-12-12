"""Offline unit examples for DEV diagnostics. No model or candidate execution."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.provenance import canonical_sha256, file_sha256
from scripts import analyze_single_turn_dev as analysis


class SingleTurnAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.path = root / "run/experiment_manifest.json"
        self.path.parent.mkdir()
        self.output = root / "report.json"
        self.resolved = {"max_new_tokens": 2, "eos_token_id": [8, 9]}
        self.costs = {"generated_tokens_including_eos": 5, "generation_seconds": 6.0,
                      "gpu_peak_allocated_bytes": 300, "gpu_peak_reserved_bytes": 400,
                      "resolved_generation_config": self.resolved}
        self.gen = {"costs": self.costs, "model_loading_seconds": 1.25}
        self.evaluation = {"generation_config": {"max_new_tokens": 2, "max_prompt_tokens": 32},
                           "resolved_generation_config": self.resolved}
        self.predictions, self.grades = [], []
        for i, (tokens, status) in enumerate([([7, 9], "passed"), ([3, 4], "assertion_failed"),
                                              ([8], "timeout")], 1):
            common = {"task_id": f"private-{i}", "task_sha256": canonical_sha256(i),
                      "policy_sha256": "a" * 64, "prompt_tokens": i, "completion_tokens": len(tokens)}
            self.predictions.append({**common, "wall_seconds": float(i), "completion": "secret-code",
                                     "prompt_token_sha256": canonical_sha256([i]),
                                     "completion_token_ids": tokens, "termination": "length" if i == 2 else "eos",
                                     "eos_emitted": i != 2, "token_budget_reached": len(tokens) == 2})
            self.grades.append({**common, "status": status, "success": status == "passed",
                                "generation_wall_seconds": float(i), "execution_wall_seconds": 0.5})

    def summarize(self):
        return analysis._policy(self.gen, self.predictions[::-1], self.evaluation, self.grades)

    def test_status_and_truncation_overlap_and_eos_on_last_token(self):
        report = self.summarize()
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["status_counts"], {"passed": 1, "assertion_failed": 1, "timeout": 1})
        self.assertEqual(report["length_terminated"], 1)
        self.assertEqual(report["length_terminated_failures"], 1)
        self.assertNotIn("logic", report["status_counts"])
        self.assertNotIn("secret", json.dumps(report))
        self.assertNotIn("private", json.dumps(report))

    def test_measured_costs_and_missing_measurements(self):
        self.costs["gpu_peak_reserved_bytes"] = None
        report = self.summarize()
        self.assertEqual(report["prompt_tokens"], 6)
        self.assertEqual(report["completion_tokens_including_eos"], 5)
        self.assertEqual(report["generation_seconds"], 6)
        self.assertEqual(report["execution_seconds"], 1.5)
        self.assertEqual(report["mean_generation_seconds"], 2)
        self.assertEqual(report["mean_execution_seconds"], .5)
        self.assertIsNone(report["prefill_seconds"])
        self.assertEqual(report["gpu_peak_allocated_bytes"], 300)
        self.assertIsNone(report["gpu_peak_reserved_bytes"])

    def test_rejects_inconsistent_rows_times_and_token_budget(self):
        for row, field, change in (
            (self.predictions[0], "termination", "length"), (self.predictions[1], "completion_token_ids", [3]),
            (self.predictions[1], "task_id", "private-1"), (self.predictions[1], "policy_sha256", "b" * 64),
            (self.grades[1], "completion_tokens", 1), (self.grades[2], "execution_wall_seconds", -1),
            (self.grades[2], "generation_wall_seconds", True),
            (self.costs, "generated_tokens_including_eos", 6), (self.costs, "generation_seconds", 5),
        ):
            with self.subTest(field=field), patch.dict(row, {field: change}), self.assertRaises(ValueError):
                self.summarize()

    def trainer(self):
        cost = {"forwards": {"train": {"examples": 3, "input_tokens": 12, "supervised_tokens": 7}},
                "example_exposures": {"train": {"secret-A": 1, "secret-B": 2}},
                "wall_seconds": {"total": 5., "optimizer_training": 3.75},
                "gpu_memory": {"measured": True, "peak_allocated_bytes": 300, "peak_reserved_bytes": 400}}
        return {"global_step": 1, "cost": cost, "consumed_ids": {"train": ["secret-A", "secret-B"]}}

    def test_actual_training_forwards_are_distinct_from_unique_exposure(self):
        trainer = self.trainer()
        report = analysis._training(trainer)
        self.assertEqual(report["examples"], 3)
        self.assertEqual(report["unique_examples"], 2)
        self.assertEqual(report["supervised_tokens"], 7)
        self.assertEqual(report["wall_seconds"]["optimizer_training"], 3.75)
        self.assertNotIn("secret", json.dumps(report))
        trainer["cost"]["forwards"]["train"]["examples"] = 2
        with self.assertRaises(ValueError):
            analysis._training(trainer)

    def test_net_wins_include_regressions(self):
        comparison = {"right_wins": 2, "right_losses": 3, "both_pass": 1, "both_fail": 4,
                      "pass_at_1_difference": -.1, "paired_bootstrap_ci95": [-.5, .3],
                      "mcnemar_exact_two_sided_p": 1, "warnings": ["private"]}
        paired = analysis._paired(comparison)
        self.assertEqual(paired["sft_net_wins"], -1)
        self.assertNotIn("private", json.dumps(paired))

    def test_summary_after_mocked_admission_is_compact_and_rechecks_inputs(self):
        root = self.path.parent
        comparison = {"task_count": 3, "right_wins": 0, "right_losses": 0, "both_pass": 1,
                      "both_fail": 2, "pass_at_1_difference": 0., "paired_bootstrap_ci95": [0., 0.],
                      "mcnemar_exact_two_sided_p": 1.}
        report = {"comparison": comparison, "manifest_id": "unit-only", "code_revision": "test",
                  "total_wall_seconds": 42., "stages": [{"name": "sft", "wall_seconds": 7.}]}
        self.path.write_text(json.dumps(report))
        (root / "sft").mkdir()
        (root / "sft/training_run.json").write_text(json.dumps({"trainer_result": self.trainer()}))
        for name in ("base", "sft"):
            folder = root / f"{name}_generation"
            folder.mkdir()
            (folder / "generation_manifest.json").write_text(json.dumps(self.gen))
            (folder / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in self.predictions))
        tracked = {p: file_sha256(p) for p in root.rglob("*") if p.is_file()}
        inputs = ({"study_id": "unit-only"}, report, {}, {}, tracked)
        with patch.object(analysis, "validate_experiment", return_value=inputs), patch.object(
                analysis, "_load_run", return_value=(self.evaluation, self.grades)):
            result = analysis.analyze(self.path, self.output)
            self.assertEqual(result, json.loads(self.output.read_text()))
            self.assertEqual(result.pop("manifest_id"), canonical_sha256(result))
            self.assertEqual(result["policies"]["sft"]["passed"], 1)
            self.assertEqual(result["stage_wall_seconds"]["sft"], 7.)
            self.assertNotRegex(self.output.read_text(), "secret|private-|completion_token_ids")
            self.path.write_text("{}")
            again = self.output.with_suffix(".again")
            with self.assertRaisesRegex(ValueError, "changed"):
                analysis.analyze(self.path, again)
            self.assertFalse(again.exists())

    def test_cli_rejects_partial_or_fixture_before_reading_other_files(self):
        for changes in ({"status": "failed"}, {"fixture": True}, {"split": "test"}):
            data = {**changes, "manifest_id": canonical_sha256(changes)}
            self.path.write_text(json.dumps(data))
            proc = subprocess.run([sys.executable, "-S", str(Path(analysis.__file__)),
                                   "--experiment", str(self.path), "--output", str(self.output)],
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertFalse(self.output.exists())

    def test_never_overwrite_or_write_inside_original_experiment(self):
        self.output.write_text("keep")
        for dest in (self.output, self.path.parent / "diagnostic.json"):
            with self.assertRaisesRegex(ValueError, "output"):
                analysis.analyze(self.path, dest)
        self.assertEqual(self.output.read_text(), "keep")
