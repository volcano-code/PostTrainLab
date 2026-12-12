"""Paired feedback accounting on actual episode structures, with a fake sandbox."""

from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair import _policy_identity, _run_episode
from posttrainlab.repair_comparison import compare_repair_episodes
from posttrainlab.repair_policy import RepairContextLimit
from tests.test_repair import BAD, GOOD, RecordedSandbox, ScriptedPolicy, fixtures

PASS, FAIL = "passed", "assertion_failed"


def _episode(key, outcomes, *, measured=False, empty=False, invalid=False):
    task, private, protocol = fixtures()
    task["task_id"] = private["task_id"] = key
    task["task_sha256"] = canonical_sha256(task)
    policy = ScriptedPolicy(["not python!" if invalid else BAD, GOOD])
    if empty:
        policy.generate = Mock(side_effect=RepairContextLimit(5000, effective_limit=4096))
    if measured:
        policy.identity = {"kind": "huggingface", "fixture": True,
                           "token_accounting": "model_token_ids"}
        policy.identity["policy_sha256"] = canonical_sha256(policy.identity)

        def generate(messages, **kwargs):
            return {"completion": BAD if len(messages) == 2 else GOOD, "prompt_token_ids": [1, 2],
                    "completion_token_ids": [3], "prompt_tokens": 2, "completion_tokens": 1,
                    "finish_reason": "eos", "model_generate_calls": 1, "generation_seconds": 0.1}

        policy.generate = generate
    result = _run_episode(task, private, protocol, policy, RecordedSandbox(outcomes),
                          identity=_policy_identity(policy, True), bundle_id="a" * 64,
                          run_nonce="b" * 32, fixture=True)
    if result["turns"] and not result["turns"][0]["public_result"]["success"]:
        result["shared_prefix_seconds"] = 0.000001
        _rehash(result)
    return result


def _rehash(row):
    row.pop("episode_sha256")
    row["episode_sha256"] = canonical_sha256(row)


def _pair(key="a", left=FAIL, right=PASS, **kwargs):
    return tuple(_episode(key, [FAIL, PASS, status], **kwargs) for status in (left, right))


class RepairComparisonTests(unittest.TestCase):
    def test_full_denominator_and_conditional_recovery(self):
        passed = _episode("b", [PASS, PASS])
        failed = _episode("c", [PASS, FAIL])
        truncated = _episode("e", [FAIL] * 4)
        pairs = [(passed, passed), (failed, failed), _pair("d", PASS, FAIL),
                 (truncated, _episode("e", [FAIL, PASS, PASS])), _pair()]
        report = compare_repair_episodes(pairs, expected_task_ids=list("abcde"))
        self.assertEqual(report["task_count"], 5)
        self.assertEqual([r["task_id"] for r in report["per_task"]], list("abcde"))
        self.assertEqual((report["both_pass"], report["both_fail"],
                          report["right_wins"], report["right_losses"]), (1, 1, 2, 1))
        self.assertAlmostEqual(report["success_rate_difference"], 0.2)
        self.assertEqual(report["first_public_failures"], 3)
        self.assertEqual(report["first_public_status_counts"], {FAIL: 3, PASS: 2})
        self.assertEqual(report["left"]["feedback_consuming_episodes"], 3)
        self.assertEqual(report["left"]["success_rate"], 2 / 5)
        self.assertEqual(report["right"]["success_rate"], 3 / 5)
        self.assertEqual(report["left"]["recovery_rate"], 1 / 3)
        self.assertEqual(report["right"]["recovery_rate"], 2 / 3)
        self.assertEqual(report["left"]["truncated_episodes"], 1)
        self.assertEqual(report["left"]["public_pass_final_fail"], 2)
        self.assertEqual(report["physical_cost"]["public_tool_calls"], 12)
        self.assertEqual(report["physical_cost"]["final_grader_calls"], 8)
        self.assertIsNone(report["physical_cost"]["generated_tokens"])
        self.assertFalse(report["model_quality_comparison"])
        self.assertNotIn("host/private-value", json.dumps(report))
        self.assertEqual(report, compare_repair_episodes(pairs[::-1], expected_task_ids=list("abcde")))

    def test_no_first_failure_is_not_zero_recovery(self):
        first = _episode("a", [PASS, FAIL])
        empty = _episode("b", [], empty=True)
        report = compare_repair_episodes([(first, first), (empty, empty)], expected_task_ids=["a", "b"])
        self.assertEqual(report["first_public_failures"], 0)
        self.assertEqual(report["first_public_status_counts"], {PASS: 1, "unscored": 1})
        self.assertIsNone(report["left"]["recovery_rate"])
        self.assertIsNone(report["right"]["recovery_rate"])
        self.assertEqual(report["both_fail"], 2)
        self.assertEqual(report["mcnemar_exact_two_sided_p"], 1)
        self.assertEqual(report["paired_bootstrap_ci95"], [0, 0])
        self.assertEqual(report["physical_cost"]["final_grader_calls"], 1)
        self.assertEqual(report["physical_cost"]["public_tool_calls"], 1)

    def test_measured_prefix_counted_once_physically_twice_logically(self):
        both = _episode("b", [PASS, PASS], measured=True)
        report = compare_repair_episodes([_pair(measured=True), (both, both)], expected_task_ids=["a", "b"])
        for name in ("left", "right"):
            self.assertEqual(report[name]["logical_cost"]["model_generate_calls"], 3)
            self.assertEqual(report[name]["logical_cost"]["prompt_tokens"], 6)
        cost = report["physical_cost"]
        self.assertEqual(cost["model_generate_calls"], 4)
        self.assertEqual(cost["generated_tokens"], 4)
        self.assertEqual(cost["prompt_tokens"], 8)
        self.assertEqual(cost["public_tool_calls"], 4)
        self.assertEqual(cost["final_grader_calls"], 3)
        self.assertAlmostEqual(cost["generation_seconds"], 0.4)

    def test_physical_duration_deducts_prefix_only_once(self):
        a, b = _pair()
        for row, seconds in ((a, 4), (b, 6)):
            row["shared_prefix_seconds"] = 2
            row["budget"]["used"].update(interaction_seconds=seconds,
                                         episode_seconds_including_final_grade=seconds + 0.01)
            _rehash(row)
        report = compare_repair_episodes([(a, b)], expected_task_ids=["a"])
        self.assertAlmostEqual(report["physical_cost"]["interaction_seconds"], 8)
        self.assertAlmostEqual(report["physical_cost"]["episode_seconds_including_final_grade"], 8.02)
        self.assertEqual(report["left"]["logical_cost"]["interaction_seconds"], 4)
        self.assertEqual(report["right"]["logical_cost"]["interaction_seconds"], 6)

    def test_invalid_first_candidate_has_feedback_but_no_docker_execution(self):
        first = _episode("a", [PASS, PASS], invalid=True)
        second = _episode("a", [PASS, FAIL], invalid=True)
        report = compare_repair_episodes([(first, second)], expected_task_ids=["a"])
        self.assertEqual(report["first_public_failures"], 1)
        self.assertEqual(report["physical_cost"]["public_tool_calls"], 2)
        self.assertEqual(report["physical_cost"]["tool_call_requests"], 3)

    def test_paired_statistics_are_right_minus_left(self):
        pairs = [_pair(x) for x in "abcdef"]
        report = compare_repair_episodes(pairs, expected_task_ids=list("abcdef"))
        self.assertEqual(report["paired_bootstrap_ci95"], [1, 1])
        self.assertEqual(report["mcnemar_exact_two_sided_p"], 2 / 64)
        self.assertEqual(report["success_rate_difference"], 1)

    def test_incomplete_duplicate_or_misaligned_tasks_rejected(self):
        a, b = _pair(), _pair("b")
        for ids, pairs in (([], []), (["a", "a"], [a, a]), (["a"], [a, a]),
                           (["a", "b"], [a]), (["a"], [b]), (["a"], [(a[0], b[1])])):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                compare_repair_episodes(pairs, expected_task_ids=ids)

    def test_rehashed_mismatches_rejected(self):
        for change in (
            lambda e: e.update(ok=False),
            lambda e: e.update(split="test"),
            lambda e: e.update(shared_prefix_seconds=0.5),
            lambda e: e.pop("shared_prefix_seconds"),
            lambda e: e.update(success=False),
            lambda e: e.update(truncated=True),
            lambda e: e.update(stop_reason="execution_error"),
            lambda e: e["policy_identity"].update(source_sha256="a" * 64),
            lambda e: e["budget"]["limits"].update(max_turns=7),
            lambda e: e["initial_messages"][0].update(content="another prompt"),
            lambda e: e["turns"][0]["action"].update(completion=GOOD),
            lambda e: e["turns"][0]["public_result"].update(status="runtime_error"),
            lambda e: e["turns"][0]["public_result"].update(ok=False),
        ):
            a, b = _pair()
            change(b)
            _rehash(b)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_repair_episodes([(a, b)], expected_task_ids=["a"])

    def test_shared_terminal_is_identical_even_when_private_grade_fails(self):
        a = _episode("a", [PASS, PASS])
        b = _episode("a", [PASS, FAIL])
        with self.assertRaises(ValueError):
            compare_repair_episodes([(a, b)], expected_task_ids=["a"])

    def test_changes_across_matched_pairs_rejected(self):
        b = _pair("b")
        for side in b:
            side["bundle_id"] = "c" * 64
            _rehash(side)
        with self.assertRaises(ValueError):
            compare_repair_episodes([_pair(), b], expected_task_ids=["a", "b"])
