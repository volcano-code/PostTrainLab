"""Known paired statistics and identity mismatches, independent of model execution."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab.comparison import compare_evaluations
from posttrainlab.provenance import canonical_sha256, file_sha256


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.left = self.make_run("left", [True, False] + [False] * 8)
        self.right = self.make_run("right", [True, False] + [True] * 8)

    def make_run(self, name, successes, *, reverse=False):
        root = self.root / name
        root.mkdir()
        policy = {"base_model_id": "posttrainlab/fixture", "base_model_revision": "a" * 40,
                  "tokenizer_revision": "b" * 40, "chat_template_sha256": "c" * 64,
                  "adapter_sha256": canonical_sha256(name), "unit_fixture_variant": name}
        generation = {"do_sample": False, "max_new_tokens": 128}
        resolved = {**generation, "num_beams": 1, "num_return_sequences": 1, "eos_token_id": [7, 8]}
        execution = {"device": "cpu", "dtype": "float32", "backend": "fixture"}
        common = {"split": "test", "bundle_id": "d" * 64, "protocol_sha256": "e" * 64,
                  "generation_config_sha256": canonical_sha256(generation), "public_tasks_sha256": "f" * 64,
                  "source_sha256": "1" * 64, "policy_sha256": canonical_sha256(policy),
                  "fixture": True, "evidence_level": "software_fixture"}
        rows = [{**common, "task_id": f"task-{i}", "task_family": "python", "task_sha256": canonical_sha256(i),
                 "success": success, "completion_tokens": 10, "status": "passed" if success else "assertion_failed"}
                for i, success in enumerate(successes)]
        if reverse:
            rows.reverse()
        result_path = root / "results.jsonl"
        result_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = {**common, "schema_version": 1, "kind": "code_evaluation", "ok": True, "status": "completed",
                  "model_quality_evaluated": False, "policy": policy, "execution_config": execution,
                  "sandbox_preflight": {"ok": True, "image_id": "sha256:" + "2" * 64, "implementation_sha256": "3" * 64,
                                        "controller_python": "3.12.16", "controller_implementation": "CPython",
                                        "controller_machine": "x86_64", "controller_pointer_bits": 64, "image_architecture": "amd64"},
                  "execution_config_sha256": canonical_sha256(execution), "generation_config": generation,
                  "resolved_generation_config": resolved,
                  "resolved_generation_config_sha256": canonical_sha256(resolved),
                  "task_ids": [row["task_id"] for row in rows],
                  "results": {"path": "results.jsonl", "sha256": file_sha256(result_path), "records": len(rows)}}
        report["manifest_id"] = canonical_sha256(report)
        path = root / "evaluation_manifest.json"
        save(path, report)
        return path

    def compare(self, left=None, right=None):
        return compare_evaluations(left or self.left, right or self.right, bootstrap_samples=1000, seed=17)

    def mutate(self, path, mutation, *, rebind_rows=False):
        report = json.loads(path.read_text())
        mutation(report)
        if rebind_rows:
            result_path = path.parent / report["results"]["path"]
            rows = [json.loads(line) for line in result_path.read_text().splitlines()]
            for row in rows:
                for field in ("split", "bundle_id", "protocol_sha256", "generation_config_sha256", "public_tasks_sha256", "source_sha256", "policy_sha256", "fixture", "evidence_level"):
                    row[field] = report[field]
            result_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            report["results"]["sha256"] = file_sha256(result_path)
        report.pop("manifest_id")
        report["manifest_id"] = canonical_sha256(report)
        save(path, report)

    def test_known_paired_table_delta_and_exact_mcnemar(self):
        result = self.compare()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["both_pass"], 1)
        self.assertEqual(result["both_fail"], 1)
        self.assertEqual(result["right_wins"], 8)
        self.assertEqual(result["right_losses"], 0)
        self.assertAlmostEqual(result["pass_at_1_difference"], .8)
        self.assertEqual(result["mcnemar_exact_two_sided_p"], 2 / 256)
        self.assertFalse(result["model_quality_comparison"])
        self.assertFalse(result["cost_comparison"]["latency_speedup_claimed"])
        self.assertIn("independence", " ".join(result["warnings"]))

    def test_bootstrap_is_deterministic_paired_and_symmetric(self):
        first = self.compare()
        second = self.compare()
        reversed_result = self.compare(self.right, self.left)
        self.assertEqual(first["paired_bootstrap_ci95"], second["paired_bootstrap_ci95"])
        self.assertAlmostEqual(reversed_result["pass_at_1_difference"], -.8)
        self.assertAlmostEqual(reversed_result["paired_bootstrap_ci95"][0], -first["paired_bootstrap_ci95"][1])
        self.assertAlmostEqual(reversed_result["paired_bootstrap_ci95"][1], -first["paired_bootstrap_ci95"][0])

    def test_alignment_by_task_id_not_row_position(self):
        reversed_rows = self.make_run("reordered", [True, False] + [True] * 8, reverse=True)
        result = self.compare(self.left, reversed_rows)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["right_wins"], 8)

    def test_no_discordance_has_zero_interval_and_p_one(self):
        equal = self.make_run("equal", [True, False] + [False] * 8)
        result = self.compare(self.left, equal)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["paired_bootstrap_ci95"], [0, 0])
        self.assertEqual(result["mcnemar_exact_two_sided_p"], 1)

    def test_missing_tasks_and_identical_policies_rejected(self):
        shorter = self.make_run("shorter", [True, False])
        self.assertFalse(self.compare(self.left, shorter)["ok"])
        self.assertFalse(self.compare(self.left, self.left)["ok"])

    def test_precision_mismatch_and_protocol_mismatch_rejected(self):
        def precision(report):
            report["execution_config"]["dtype"] = "bfloat16"
            report["execution_config_sha256"] = canonical_sha256(report["execution_config"])
        self.mutate(self.right, precision)
        result = self.compare()
        self.assertFalse(result["ok"])
        self.assertIn("execution_config", result["errors"][0])
        other = self.make_run("protocol", [True, False] + [True] * 8)
        self.mutate(other, lambda report: report.update(protocol_sha256="9" * 64), rebind_rows=True)
        self.assertFalse(self.compare(self.left, other)["ok"])

    def test_different_base_or_template_rejected_even_with_rebound_identity(self):
        def change(report):
            report["policy"]["base_model_revision"] = "9" * 40
            report["policy_sha256"] = canonical_sha256(report["policy"])
        self.mutate(self.right, change, rebind_rows=True)
        self.assertFalse(self.compare()["ok"])

    def test_different_resolved_eos_defaults_rejected_even_with_same_public_budget(self):
        def change(report):
            report["resolved_generation_config"]["eos_token_id"] = [7]
            report["resolved_generation_config_sha256"] = canonical_sha256(report["resolved_generation_config"])
        self.mutate(self.right, change)
        result = self.compare()
        self.assertFalse(result["ok"])
        self.assertIn("resolved_generation_config", result["errors"][0])

    def test_changed_actual_verifier_implementation_rejected(self):
        self.mutate(self.right, lambda report: report["sandbox_preflight"].update(implementation_sha256="7" * 64))
        result = self.compare()
        self.assertFalse(result["ok"])
        self.assertIn("implementation_sha256", result["errors"][0])

    def test_verifier_runtime_major_minor_is_matched_but_patch_version_is_reported(self):
        self.mutate(self.right, lambda report: report["sandbox_preflight"].update(controller_python="3.12.17"))
        self.assertTrue(self.compare()["ok"])
        self.mutate(self.right, lambda report: report["sandbox_preflight"].update(controller_python="3.13.0"))
        self.assertFalse(self.compare()["ok"])

    def test_changed_result_bytes_and_failed_runs_have_no_statistics(self):
        with (self.right.parent / "results.jsonl").open("a") as handle:
            handle.write("{}\n")
        result = self.compare()
        self.assertFalse(result["ok"])
        self.assertIsNone(result["paired_bootstrap_ci95"])
        self.mutate(self.left, lambda report: report.update(status="failed", ok=False))
        self.assertFalse(self.compare()["ok"])

    def test_task_family_or_prompt_fingerprint_mismatch_rejected(self):
        path = self.right.parent / "results.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["task_sha256"] = "0" * 64
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.mutate(self.right, lambda report: report["results"].update(sha256=file_sha256(path)))
        self.assertFalse(self.compare()["ok"])

    def test_result_path_escape_and_invalid_sampling_controls_rejected(self):
        self.mutate(self.right, lambda report: report["results"].update(path="../results.jsonl"))
        self.assertFalse(self.compare()["ok"])
        for count in (True, 0, 20001):
            self.assertFalse(compare_evaluations(self.left, self.left, bootstrap_samples=count)["ok"])


if __name__ == "__main__":
    unittest.main()
