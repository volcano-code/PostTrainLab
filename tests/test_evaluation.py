"""Evaluation integrity tests using constructed outcomes, never model scores."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab.evaluation import summarize_results


def record(task_id: str = "task-1", **changes: object) -> dict:
    result = {
        "task_id": task_id,
        "task_family": "coding",
        "success": True,
        "completion_tokens": 10,
        "split": "test",
        "model_revision": "a" * 40,
        "protocol_sha256": "b" * 64,
    }
    result.update(changes)
    return result


class EvaluationIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "outcomes.jsonl"

    def write(self, *records: dict) -> Path:
        self.path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
        return self.path

    def assert_invalid(self, result: dict) -> None:
        self.assertFalse(result["ok"])
        self.assertTrue(result["errors"])
        for field in (
            "task_count", "correct", "pass_at_1", "pass_at_1_ci95",
            "macro_task_family_pass_at_1", "mean_completion_tokens", "mean_tool_calls",
        ):
            self.assertIsNone(result[field], field)
        self.assertEqual(result["family_metrics"], {})
        json.dumps(result, allow_nan=False)

    def test_known_wilson_interval_for_fifty_of_one_hundred(self) -> None:
        rows = [record(f"task-{i}", success=i < 50) for i in range(100)]
        report = summarize_results(self.write(*rows))
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["task_count"], 100)
        self.assertEqual(report["correct"], 50)
        self.assertEqual(report["pass_at_1"], 0.5)
        self.assertAlmostEqual(report["pass_at_1_ci95"][0], 0.4038315303659956, places=12)
        self.assertAlmostEqual(report["pass_at_1_ci95"][1], 0.5961684696340044, places=12)

    def test_imbalanced_families_have_distinct_micro_and_macro_rates(self) -> None:
        rows = [record(f"coding-{i}", tool_calls=2) for i in range(9)]
        rows.append(record("math-1", task_family="math", success=False, completion_tokens=20))
        report = summarize_results(self.write(*rows))
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["pass_at_1"], 0.9)
        self.assertEqual(report["macro_task_family_pass_at_1"], 0.5)
        self.assertEqual(report["family_metrics"]["coding"]["task_count"], 9)
        self.assertEqual(report["family_metrics"]["math"]["pass_at_1"], 0.0)
        self.assertEqual(report["mean_completion_tokens"], 11.0)
        self.assertEqual(report["mean_tool_calls"], 1.8)

    def test_endpoint_intervals_and_optional_tool_count(self) -> None:
        for success, expected in ((False, (0.0, 0.7934506856227626)),
                                  (True, (0.20654931437723745, 1.0))):
            with self.subTest(success=success):
                report = summarize_results(self.write(record(success=success)))
                self.assertTrue(report["ok"], report["errors"])
                self.assertEqual(report["mean_tool_calls"], 0.0)
                self.assertAlmostEqual(report["pass_at_1_ci95"][0], expected[0], places=12)
                self.assertAlmostEqual(report["pass_at_1_ci95"][1], expected[1], places=12)

    def test_duplicate_attempts_are_not_misreported_as_pass_at_one(self) -> None:
        report = summarize_results(self.write(record(success=False), record(success=True)))
        self.assert_invalid(report)
        self.assertTrue(any("duplicate task_id" in error for error in report["errors"]))

    def test_mixed_protocols_or_model_revisions_rejected(self) -> None:
        for changes in ({"protocol_sha256": "c" * 64}, {"model_revision": "d" * 40}):
            with self.subTest(changes=changes):
                report = summarize_results(self.write(record(), record("task-2", **changes)))
                self.assert_invalid(report)
                self.assertTrue(any("mixed " in error for error in report["errors"]))

    def test_hex_case_does_not_create_a_different_model_or_protocol(self) -> None:
        report = summarize_results(self.write(record(), record(
            "task-2", model_revision="A" * 40, protocol_sha256="B" * 64,
        )))
        self.assertTrue(report["ok"], report["errors"])

    def test_strict_types_and_single_attempt_success(self) -> None:
        cases = [
            {"success": 1}, {"success": "true"}, {"success": [False, True]},
            {"completion_tokens": True}, {"completion_tokens": -1},
            {"completion_tokens": 1.5}, {"completion_tokens": float("inf")},
            {"completion_tokens": float("nan")}, {"completion_tokens": 10 ** 400},
            {"tool_calls": False}, {"tool_calls": -1}, {"tool_calls": 2.0},
            {"task_id": 1}, {"task_family": " "}, {"split": "dev"},
            {"model_revision": "main"}, {"model_revision": "z" * 40},
            {"protocol_sha256": "b" * 63}, {"task_family": "\ud800"},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                self.assert_invalid(summarize_results(self.write(record(**changes))))

    def test_all_required_fields_must_be_explicit(self) -> None:
        for field in record():
            with self.subTest(field=field):
                item = record()
                del item[field]
                self.assert_invalid(summarize_results(self.write(item)))

    def test_empty_missing_malformed_and_duplicate_json_keys(self) -> None:
        self.assert_invalid(summarize_results(self.path))
        for content in ("", "\n", "{bad}\n", "[]\n", '{"success":true,"success":false}\n'):
            with self.subTest(content=content):
                self.path.write_text(content, encoding="utf-8")
                self.assert_invalid(summarize_results(self.path))

    def test_one_invalid_line_suppresses_all_statistics(self) -> None:
        self.write(record())
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write('{"extra":1e999}\n')
        self.assert_invalid(summarize_results(self.path))

    def test_invalid_utf8_is_reported_without_crashing(self) -> None:
        self.path.write_bytes(b"\xff\n")
        report = summarize_results(self.path)
        self.assert_invalid(report)
        self.assertTrue(any("invalid UTF-8" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
