from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.code_eval import _write_json, _write_jsonl
from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair import (
    _check_execution, _policy_identity, _run_episode, load_repair_run, public_trace, run_fixture_repair,
)
from posttrainlab.repair_data import prepare_repair_bundle
from posttrainlab.repair_policy import RepairContextLimit
from posttrainlab.rl_data import prepare_fixture_rl_tasks


ROOT = Path(__file__).resolve().parents[1]
GOOD = "def add_one(x):\n    return x + 1"
BAD = "def add_one(x):\n    return x"
SECRET = "94247"


class ScriptedPolicy:
    def __init__(self, completions=None):
        self.completions = completions or [BAD, GOOD]
        self.seen = []
        self.identity = {"kind": "scripted_fixture", "fixture": True,
                         "token_accounting": "unavailable", "source_sha256": canonical_sha256(self.completions)}
        self.identity["policy_sha256"] = canonical_sha256(self.identity)

    def generate(self, messages, **kwargs):
        self.seen.append(copy.deepcopy(messages))
        return {"completion": self.completions[min(len(self.seen) - 1, len(self.completions) - 1)],
                "prompt_token_ids": None, "completion_token_ids": None, "prompt_tokens": None,
                "completion_tokens": None, "finish_reason": "scripted", "model_generate_calls": 0,
                "generation_seconds": 0.0}

    def verify_unchanged(self):
        return {"ok": True}


class RecordedSandbox:
    """A unit-test double; never executes candidate source on the host."""
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def preflight(self):
        return {"ok": True, "fixture": True}

    def run(self, code, tests, imports, **kwargs):
        self.calls.append({"code": code, "tests": tests})
        status = self.outcomes.pop(0)
        return {"ok": status != "infrastructure_error", "success": status == "passed", "status": status,
                "tests_total": len(tests), "tests_passed": len(tests) if status == "passed" else 0,
                "candidate_calls": 1, "candidate_executed": True, "cleanup_confirmed": status != "infrastructure_error",
                "wall_seconds": 0.01, "errors": ["host/private-value-not-feedback"]}


def fixtures():
    task = {"task_id": "fixture:add", "task_family": "python_code", "split": "train",
            "prompt": "Implement add_one(x) returning x + 1.", "public_tests": ["assert add_one(1) == 2"],
            "public_imports": [], "candidate_names": ["add_one"]}
    task["task_sha256"] = canonical_sha256(task)
    private = {"task_id": task["task_id"], "split": "train", "final_tests": ["assert add_one(94247) == 94248"],
               "final_imports": [], "candidate_names": ["add_one"]}
    protocol = json.loads((ROOT / "configs/mbpp_repair_v1.json").read_text())
    return task, private, protocol


def episode(policy, sandbox, changes=None):
    task, private, protocol = fixtures()
    protocol.update(changes or {})
    return _run_episode(task, private, protocol, policy, sandbox, identity=_policy_identity(policy, True),
                        bundle_id="a" * 64, run_nonce="b" * 32, fixture=True)


class RepairEpisodeTests(unittest.TestCase):
    def test_failed_public_feedback_then_repair_and_terminal_private_once(self):
        policy = ScriptedPolicy()
        sandbox = RecordedSandbox(["assertion_failed", "passed", "passed"])
        result = episode(policy, sandbox)
        self.assertTrue(result["ok"])
        self.assertTrue(result["success"])
        self.assertEqual(result["terminal_reward"], 1.0)
        self.assertEqual(result["budget"]["used"]["public_tool_calls"], 2)
        self.assertEqual(result["budget"]["used"]["final_grader_calls"], 1)
        self.assertEqual(len(policy.seen), 2)
        self.assertIn('"status": "assertion_failed"', policy.seen[1][-1]["content"])
        self.assertNotIn(SECRET, json.dumps(policy.seen))
        self.assertNotIn("host/private-value", json.dumps(policy.seen))
        self.assertNotIn(SECRET, json.dumps(public_trace(result)))
        self.assertEqual(sandbox.calls[-1]["tests"], fixtures()[1]["final_tests"])
        self.assertTrue(result["turns"][0]["feedback_consumed"])
        self.assertFalse(result["turns"][1]["feedback_consumed"])
        self.assertIsNone(result["budget"]["used"]["generated_tokens"])

    def test_public_pass_private_fail_has_no_second_policy_call(self):
        policy = ScriptedPolicy([GOOD])
        result = episode(policy, RecordedSandbox(["passed", "assertion_failed"]))
        self.assertTrue(result["terminated"])
        self.assertFalse(result["success"])
        self.assertEqual(result["terminal_reward"], 0.0)
        self.assertEqual(len(policy.seen), 1)

    def test_public_tool_budget_causes_zero_additional_public_execution(self):
        policy = ScriptedPolicy()
        sandbox = RecordedSandbox(["assertion_failed", "passed"])
        result = episode(policy, sandbox, {"max_public_tool_calls": 1})
        self.assertEqual(result["stop_reason"], "max_public_tool_calls")
        self.assertTrue(result["truncated"])
        self.assertFalse(result["success"])
        self.assertIsNone(result["terminal_reward"])
        self.assertEqual(len(policy.seen), 1)
        self.assertEqual(len(sandbox.calls), 2)  # one public, one terminal grader

    def test_invalid_program_consumes_turn_but_not_docker_call(self):
        policy = ScriptedPolicy(["not python!", GOOD])
        result = episode(policy, RecordedSandbox(["passed", "passed"]))
        self.assertTrue(result["success"])
        self.assertEqual(result["turns"][0]["public_result"]["status"], "invalid_source")
        self.assertEqual(result["budget"]["used"]["tool_call_requests"], 2)
        self.assertEqual(result["budget"]["used"]["public_tool_calls"], 1)

    def test_all_invalid_candidates_stop_at_turn_budget_without_container(self):
        policy = ScriptedPolicy(["not python!"])
        sandbox = RecordedSandbox([])
        result = episode(policy, sandbox, {"max_turns": 2})
        self.assertTrue(result["ok"])
        self.assertEqual(result["stop_reason"], "max_turns")
        self.assertEqual(len(policy.seen), 2)
        self.assertEqual(sandbox.calls, [])
        self.assertEqual(result["final_result"]["status"], "invalid_source")

    def test_public_infrastructure_failure_aborts_without_reward_or_private_grade(self):
        policy = ScriptedPolicy()
        sandbox = RecordedSandbox(["infrastructure_error"])
        result = episode(policy, sandbox)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["terminal_reward"])
        self.assertIsNone(result["success"])
        self.assertIsNone(result["final_result"])
        self.assertEqual(len(policy.seen), 1)
        self.assertEqual(len(sandbox.calls), 1)

    def test_private_infrastructure_failure_does_not_become_zero_reward(self):
        result = episode(ScriptedPolicy([GOOD]), RecordedSandbox(["passed", "infrastructure_error"]))
        self.assertFalse(result["ok"])
        self.assertIsNone(result["terminal_reward"])
        self.assertFalse(result["terminated"])

    def test_context_limit_does_not_execute_or_fabricate_action(self):
        policy = ScriptedPolicy()
        with patch.object(policy, "generate", side_effect=RepairContextLimit(5000, effective_limit=4096)):
            result = episode(policy, RecordedSandbox([]))
        self.assertEqual(result["stop_reason"], "max_prompt_tokens")
        self.assertEqual(result["turns"], [])
        self.assertEqual(result["rejected_prompt_tokens"], 5000)
        self.assertIsNone(result["final_result"])

    def test_generation_overrun_skips_public_dispatch_and_records_cost(self):
        now = [0.0]
        policy = ScriptedPolicy([GOOD])
        original = policy.generate
        def slow(*args, **kwargs):
            now[0] = 2.0
            return original(*args, **kwargs)
        sandbox = RecordedSandbox(["passed"])
        with patch("posttrainlab.repair.time.monotonic", side_effect=lambda: now[0]), patch.object(policy, "generate", slow):
            result = episode(policy, sandbox, {"max_episode_seconds": 1})
        self.assertEqual(result["stop_reason"], "max_episode_seconds")
        self.assertEqual(result["budget"]["used"]["public_tool_calls"], 0)
        self.assertEqual(result["budget"]["used"]["final_grader_calls"], 1)
        self.assertEqual(result["budget"]["used"]["generation_turns"], 1)
        self.assertFalse(result["success"])

    def test_measured_token_budget_reduces_second_call_maximum(self):
        policy = ScriptedPolicy(["not python!"])
        policy.identity = {"kind": "huggingface", "fixture": True, "token_accounting": "model_token_ids"}
        policy.identity["policy_sha256"] = canonical_sha256(policy.identity)
        maxima = []
        def generate(messages, *, max_new_tokens, max_prompt_tokens):
            maxima.append(max_new_tokens)
            return {"completion": "not python!", "prompt_token_ids": [1, 2], "completion_token_ids": [3] * max_new_tokens,
                    "prompt_tokens": 2, "completion_tokens": max_new_tokens, "finish_reason": "length",
                    "model_generate_calls": 1, "generation_seconds": 0.01}
        policy.generate = generate
        result = episode(policy, RecordedSandbox([]), {"max_turns": 5, "max_new_tokens_per_turn": 2,
                                                       "max_generated_tokens": 3})
        self.assertEqual(maxima, [2, 1])
        self.assertEqual(result["stop_reason"], "max_generated_tokens")
        self.assertEqual(result["budget"]["used"]["generated_tokens"], 3)

    def test_invalid_python_cannot_be_upgraded_to_passed_execution(self):
        result = RecordedSandbox(["passed"]).run(GOOD, ["assert add_one(1) == 2"], [])
        with self.assertRaises(RuntimeError):
            _check_execution(result, 1, invalid=True)

    def test_new_episode_has_no_previous_context_or_counters(self):
        policy = ScriptedPolicy([GOOD])
        first = episode(policy, RecordedSandbox(["passed", "passed"]))
        second = episode(policy, RecordedSandbox(["passed", "passed"]))
        self.assertEqual(policy.seen[0], policy.seen[1])
        self.assertEqual(first["budget"]["used"]["generation_turns"], 1)
        self.assertEqual(second["budget"]["used"]["generation_turns"], 1)


class RepairRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        protocol = json.loads((ROOT / "configs/mbpp_code_eval_v1.json").read_text())
        prepare_fixture_rl_tasks(self.root / "source", [{"task_id": "fixture:add", "description": "Return x+1.",
            "reference": GOOD, "test_list": ["assert add_one(1) == 2", "assert add_one(94247) == 94248"]}], protocol=protocol)
        prepare_repair_bundle(self.root / "source/rl_manifest.json", ROOT / "configs/mbpp_repair_v1.json",
                              self.root / "bundle", allow_fixture=True)

    def tearDown(self):
        self.temporary.cleanup()

    def run_fixture(self, completions=None, outcomes=None):
        sandbox = RecordedSandbox(outcomes or ["assertion_failed", "passed", "passed"])
        with patch("posttrainlab.repair.DockerSandbox", return_value=sandbox):
            return run_fixture_repair(self.root / "bundle/repair_manifest.json", self.root / "run",
                                      ScriptedPolicy(completions))

    def test_portable_snapshot_and_public_trace_reload(self):
        result = self.run_fixture()
        self.assertTrue(result["ok"], result)
        report, episodes = load_repair_run(self.root / "run/repair_run.json", allow_fixture=True)
        self.assertEqual(report["episode_count"], 1)
        self.assertTrue(episodes[0]["success"])
        with self.assertRaises(ValueError):
            load_repair_run(self.root / "run/repair_run.json")

    def rewrite(self, change):
        path = self.root / "run/repair_run.json"
        report = json.loads(path.read_text())
        episodes = [json.loads(x) for x in (path.parent / "episodes.jsonl").read_text().splitlines()]
        change(report, episodes)
        for row in episodes:
            row.pop("episode_sha256")
            row["episode_sha256"] = canonical_sha256(row)
        for name in ("episodes.jsonl", "public_traces.jsonl"):
            (path.parent / name).unlink()
        report["files"]["episodes.jsonl"]["sha256"] = _write_jsonl(path.parent / "episodes.jsonl", episodes)
        report["files"]["public_traces.jsonl"]["sha256"] = _write_jsonl(path.parent / "public_traces.jsonl", [public_trace(x) for x in episodes])
        report.pop("run_id")
        report["run_id"] = canonical_sha256(report)
        path.unlink()
        _write_json(path, report)

    def test_rehashed_private_text_in_feedback_is_rejected(self):
        self.run_fixture()
        self.rewrite(lambda run, rows: rows[0]["turns"][0].update(feedback_message="private " + SECRET))
        with self.assertRaisesRegex(ValueError, "feedback"):
            load_repair_run(self.root / "run/repair_run.json", allow_fixture=True)

    def test_rehashed_stop_before_budget_consumed_is_rejected(self):
        self.run_fixture([BAD], ["assertion_failed"] * 4)
        def change(run, rows):
            run["protocol"]["max_turns"] = 4  # even a rehashed run must match the frozen bundle
        self.rewrite(change)
        with self.assertRaises(ValueError):
            load_repair_run(self.root / "run/repair_run.json", allow_fixture=True)

    def test_rehashed_summary_inflation_is_rejected(self):
        self.run_fixture()
        self.rewrite(lambda run, rows: run["summary"].update(successful_episodes=100))
        with self.assertRaisesRegex(ValueError, "summary"):
            load_repair_run(self.root / "run/repair_run.json", allow_fixture=True)

    def test_failed_run_preserves_evidence_and_is_not_exportable(self):
        result = self.run_fixture([GOOD], ["infrastructure_error"])
        self.assertFalse(result["ok"])
        self.assertIsNone(json.loads((self.root / "run/episodes.jsonl").read_text())["terminal_reward"])
        with self.assertRaises(ValueError):
            load_repair_run(self.root / "run/repair_run.json", allow_fixture=True)

    def test_second_run_cannot_overwrite_the_first(self):
        self.run_fixture()
        with self.assertRaises(FileExistsError):
            self.run_fixture()


if __name__ == "__main__":
    unittest.main()
