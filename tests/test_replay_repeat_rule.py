"""Deterministic software tests only. No Docker or model loading."""

import unittest
from unittest.mock import patch

from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair import _invalid_source
from scripts import replay_repeat_rule as replay


def outcome(success=False):
    return dict(success=success, status="passed" if success else "assertion_failed",
                tests_passed=int(success), tests_total=1, candidate_executed=True,
                candidate_calls=1, wall_seconds=0.5, errors=["PRIVATE"])


def case():
    first = "def f(x): return [x]"
    def turn(code):
        action = dict(completion=code, model_generate_calls=1, generation_seconds=2.0,
                      prompt_tokens=12, completion_tokens=8)
        return dict(action=action, code_sha256=canonical_sha256(code), public_result=outcome())
    ep = dict(task_id="id", turns=[turn(first), turn(first), turn(first)],
              success=False, final_result=outcome(), episode_sha256="a"*64)
    row = dict(task_id="id", repeat_before_third=True,
               observation=dict(function="f", observed="list", expected="str", exception_type=None))
    return ep, dict(task_id="id"), row


class ReplayTests(unittest.TestCase):
    def test_frozen_first_proposal_only_depends_on_public_prefix(self):
        ep, _, row = case()
        decision = replay.decide(ep["turns"][:2], row)
        self.assertEqual(decision["rule"], "join_space")
        ep["turns"][2] = {"public_result": outcome(True)}
        ep["final_result"] = "PRIVATE"
        self.assertEqual(decision, replay.decide(ep["turns"][:2], row))
        ep["turns"][1]["public_result"] = outcome(True)
        with self.assertRaises(ValueError):
            replay.decide(ep["turns"][:2], row)
        row["repeat_before_third"] = False
        with patch.object(replay, "propose_edits", side_effect=AssertionError):
            self.assertIsNone(replay.decide(ep["turns"][:2], row))

    @patch.object(replay, "execute")
    def test_replay_reuses_prefix_and_keeps_terminal_results_out_of_edit(self, execute):
        ep, task, row = case()
        decision = replay.decide(ep["turns"][:2], row)
        execute.side_effect = [outcome(), outcome(), outcome(), outcome(True), outcome(True)]
        result = replay.replay_case(None, {}, ep, task, row, {"task_id": "id"}, decision)
        self.assertNotIn("PRIVATE", str(result))
        self.assertEqual([c.kwargs.get("final", False) for c in execute.call_args_list],
                         [False, False, True, False, True])
        stats = replay.summarize([result])
        self.assertEqual(stats["all"]["public_and_terminal_pass"]["b_only"], 1)
        self.assertEqual(stats["replaced"]["public_pass"]["n"], 1)
        self.assertEqual(stats["physical"]["public_calls"], 3)
        self.assertEqual(stats["physical"]["final_calls"], 2)
        self.assertEqual(stats["physical"]["model_generate_calls"], 0)
        self.assertEqual(stats["logical"]["a"]["completion_tokens"], 24)
        self.assertEqual(stats["logical"]["b"]["completion_tokens"], 16)

    @patch.object(replay, "execute")
    def test_invalid_source_and_no_edit_preserve_baseline(self, execute):
        ep, task, row = case()
        last = ep["turns"][-1]
        last["code_sha256"] = None
        last["action"]["completion"] = "def broken("
        last["public_result"] = ep["final_result"] = _invalid_source(1)
        execute.side_effect = [outcome(), _invalid_source(1), _invalid_source(1)]
        result = replay.replay_case(None, {}, ep, task, row, {"task_id": "id"}, None)
        stats = replay.summarize([result])
        self.assertEqual(stats["repeated"]["public_pass"]["neither"], 1)
        self.assertEqual(stats["replaced"]["public_pass"]["n"], 0)
        self.assertEqual(stats["physical"]["public_calls"], 1)
        self.assertEqual(stats["physical"]["final_calls"], 0)
        self.assertEqual(stats["logical"]["a"], stats["logical"]["b"])
        self.assertEqual(execute.call_count, 3)

    @patch.object(replay, "execute")
    def test_any_recorded_drift_is_fatal(self, execute):
        for n in range(3):
            ep, task, row = case()
            execute.side_effect = [outcome(i == n) for i in range(3)]
            with self.assertRaises(ValueError):
                replay.replay_case(None, {}, ep, task, row, {"task_id": "id"}, None)

    @patch.object(replay, "execute")
    def test_early_public_success_keeps_terminal_failure(self, execute):
        ep, task, row = case()
        ep["turns"].pop()
        ep["turns"][1]["public_result"] = outcome(True)
        row["repeat_before_third"] = False
        execute.side_effect = [outcome(True), outcome()]
        result = replay.replay_case(None, {}, ep, task, row, {"task_id": "id"}, None)
        stats = replay.summarize([result])
        self.assertEqual(stats["all"]["public_pass"]["both"], 1)
        self.assertEqual(stats["all"]["public_and_terminal_pass"]["neither"], 1)
        self.assertEqual(stats["repeated"]["public_pass"]["n"], 0)
        self.assertEqual(execute.call_count, 2)
