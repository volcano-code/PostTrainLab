"""Reward contract tests with explicit fixtures; never execute Python on host."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.rewards import RewardInfrastructureError, RewardIntegrityError, VerifiedCodeReward
from posttrainlab.rl_data import load_rl_bundle, prepare_fixture_rl_tasks

ROOT = Path(__file__).resolve().parents[1]
IMAGE_ID = "sha256:" + "2" * 64
IMPLEMENTATION = "3" * 64


def outcome(status="passed", **changes):
    success = status == "passed"
    return {"ok": True, "success": success, "status": status, "tests_passed": 2 if success else 0,
            "tests_total": 2, "wall_seconds": .125, "candidate_executed": True, "worker_ready": True,
            "cleanup_confirmed": True, "attachment_disconnected": True,
            "sandbox": {"image_id": IMAGE_ID, "implementation_sha256": IMPLEMENTATION}, **changes}


class FixtureSandbox:
    def __init__(self, outcomes=None, *, ready=True, on_run=None):
        self.outcomes = list(outcomes or [])
        self.ready = ready
        self.on_run = on_run
        self.calls = []
        self.preflight_calls = 0

    def preflight(self):
        self.preflight_calls += 1
        return {"ok": self.ready, "image_id": IMAGE_ID, "implementation_sha256": IMPLEMENTATION,
                "evidence_level": "software_fixture"}

    def run(self, code, tests, imports, *, candidate_names=None):
        # Logging the supplied arguments is the complete implementation: no eval/exec.
        self.calls.append({"code": code, "tests": tests, "imports": imports, "candidate_names": candidate_names})
        if self.on_run:
            self.on_run()
        result = self.outcomes.pop(0) if self.outcomes else outcome()
        if isinstance(result, Exception):
            raise result
        return result


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        configuration = json.loads((ROOT / "configs/mbpp_code_eval_v1.json").read_text())
        prepare_fixture_rl_tasks(self.root / "bundle", [{
            "task_id": "fixture:sum", "description": "Add two integers.",
            "reference": "def sum(a, b):\n    return a + b\n",
            "test_list": ["assert sum(2, 3) == 5", "assert sum(-3, 4) == 1"], "test_imports": [],
        }], protocol=configuration)
        self.bundle = self.root / "bundle" / "rl_manifest.json"
        _, tasks, _ = load_rl_bundle(self.bundle, allow_fixture=True)
        self.task = tasks[0]
        self.ledger = self.root / "ledger.jsonl"
        self.sessions = []
        self.addCleanup(self.close_sessions)

    def close_sessions(self):
        for session in self.sessions:
            # Invalidated ledgers intentionally cannot produce successful finish reports.
            if session._fd is not None:
                session.__del__()
                session._fd = None

    def reward(self, backend=None):
        result = VerifiedCodeReward(self.bundle, self.ledger, policy_identity={"model": "tiny-fixture", "revision": "a" * 40},
                                    sandbox=backend or FixtureSandbox(), allow_fixture=True,
                                    evidence_level="software_fixture")
        self.sessions.append(result)
        return result

    def call(self, reward, completions=None, **kwargs):
        completions = ["def sum(a, b):\n    return a + b"] if completions is None else completions
        return reward(prompts=[self.task["prompt"]] * len(completions), completions=completions,
                      task_id=[self.task["task_id"]] * len(completions), **kwargs)

    def test_binary_complete_assertion_reward_and_frozen_builtin_name(self):
        backend = FixtureSandbox([outcome(), outcome("assertion_failed", tests_passed=1)])
        reward = self.reward(backend)
        values = self.call(reward, ["def sum(a,b): return a+b", "def sum(a,b): return 0"],
                           completion_ids=[[1, 2], [3]], trainer_state=SimpleNamespace(global_step=7),
                           split=["train", "train"], task_sha256=[self.task["task_sha256"]] * 2)
        self.assertEqual(values, [1.0, 0.0])
        self.assertEqual(backend.preflight_calls, 1)
        self.assertEqual([call["candidate_names"] for call in backend.calls], [["sum"], ["sum"]])
        self.assertEqual(reward.last_batch_rewards, values)
        self.assertEqual([row["trainer_global_step"] for row in reward.last_batch_records], [7, 7])
        self.assertEqual([row["completion_tokens"] for row in reward.last_batch_records], [2, 1])
        summary = reward.finish()
        self.assertTrue(summary["ok"])
        self.assertTrue(summary["fixture"])
        self.assertFalse(summary["model_quality_evaluated"])
        self.assertEqual(summary["rewarded_rollouts"], 2)
        self.assertEqual(summary["verified_tests_passed"], 3)
        self.assertEqual(summary["ledger"]["sha256"], file_sha256(self.ledger))
        self.assertEqual(summary, reward.finish())
        with self.assertRaises(RewardInfrastructureError):
            self.call(reward)

    def test_conversational_trl_inputs_require_exact_one_message(self):
        reward = self.reward()
        result = reward(prompts=[[{"role": "user", "content": self.task["prompt"]}]],
                        completions=[[{"role": "assistant", "content": "def sum(a,b): return a+b"}]],
                        task_id=[self.task["task_id"]])
        self.assertEqual(result, [1.0])
        with self.assertRaisesRegex(ValueError, "one exact user"):
            reward(prompts=[[{"role": "system", "content": "extra"}, {"role": "user", "content": self.task["prompt"]}]],
                   completions=["def sum(a,b): return 0"], task_id=[self.task["task_id"]])

    def test_syntax_errors_zero_without_running_candidate(self):
        backend = FixtureSandbox()
        reward = self.reward(backend)
        self.assertEqual(self.call(reward, ["not python!", "", "```python\ndef bad(:\n```"]), [0.0, 0.0, 0.0])
        self.assertEqual(backend.calls, [])
        self.assertEqual(reward.counters["status_counts"], {"syntax_error": 3})
        self.assertTrue(all(row["candidate_executed"] is False for row in reward.last_batch_records))
        self.assertTrue(all(row["verified_tests_total"] == 2 for row in reward.last_batch_records))

    def test_model_runtime_timeout_output_and_memory_failures_zero(self):
        statuses = ["runtime_error", "timeout", "output_limit", "memory_limit"]
        reward = self.reward(FixtureSandbox([outcome(status) for status in statuses]))
        self.assertEqual(self.call(reward, ["raise Exception()"] * len(statuses)), [0.0] * len(statuses))
        self.assertEqual([row["status"] for row in reward.last_batch_records], statuses)

    def test_infrastructure_unsupported_and_cleanup_failures_raise_never_zero(self):
        variants = [outcome("infrastructure_error", ok=False), outcome("unsupported_verifier", ok=False),
                    outcome(cleanup_confirmed=False), outcome(attachment_disconnected=False),
                    outcome(worker_ready=False), outcome(candidate_executed=False),
                    outcome(tests_passed=1), outcome(tests_total=3), outcome(wall_seconds=float("nan")),
                    outcome(sandbox={"image_id": IMAGE_ID, "implementation_sha256": "4" * 64}),
                    OSError("daemon unavailable")]
        for i, response in enumerate(variants):
            with self.subTest(i=i):
                self.ledger = self.root / f"invalid-{i}.jsonl"
                reward = self.reward(FixtureSandbox([response]))
                with self.assertRaises(RewardInfrastructureError):
                    self.call(reward)
                self.assertEqual(reward.last_batch_rewards, [])
                self.assertIsNone(reward.last_batch_records[-1]["reward"])
                self.assertTrue(reward.last_batch_records[-1]["optimization_must_abort"])
                self.assertFalse(reward.finish()["ok"])
                with self.assertRaises(RewardInfrastructureError):
                    self.call(reward)

    def test_infrastructure_after_partial_batch_never_returns_partial_rewards(self):
        reward = self.reward(FixtureSandbox([outcome(), outcome("infrastructure_error", ok=False)]))
        with self.assertRaises(RewardInfrastructureError):
            self.call(reward, ["def sum(a,b): return a+b"] * 2)
        summary = reward.finish()
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["rollouts"], 2)
        self.assertEqual(summary["rewarded_rollouts"], 1)
        self.assertEqual(reward.last_batch_rewards, [1.0])
        self.assertIsNone(reward.last_batch_records[-1]["reward"])

    def test_failed_preflight_does_not_invoke_backend_or_turn_into_reward(self):
        backend = FixtureSandbox(ready=False)
        reward = self.reward(backend)
        with self.assertRaises(RewardInfrastructureError):
            self.call(reward)
        self.assertEqual(backend.calls, [])
        self.assertEqual(reward.counters["rollouts"], 0)
        self.assertFalse(reward.finish()["ok"])

    def test_unknown_ids_prompt_edits_and_private_columns_rejected_before_any_run(self):
        backend = FixtureSandbox()
        reward = self.reward(backend)
        arguments = {"prompts": [self.task["prompt"]], "completions": ["def sum(a,b): return a+b"],
                     "task_id": [self.task["task_id"]]}
        bad_cases = [{"task_id": ["mbpp:11"]}, {"task_id": ["mbpp:511"]},
                     {"prompts": [self.task["prompt"] + " "]}, {"split": ["test"]},
                     {"task_sha256": ["a" * 64]}, {"test_list": ["secret"]},
                     {"completion_ids": [[True]]}, {"completion_ids": [[]]}, {"completions": []}]
        for updates in bad_cases:
            with self.subTest(updates=updates):
                with self.assertRaises(ValueError):
                    reward(**{**arguments, **updates})
        self.assertEqual(backend.calls, [])
        self.assertEqual(backend.preflight_calls, 0)

    def test_entire_batch_is_validated_before_first_candidate(self):
        backend = FixtureSandbox()
        reward = self.reward(backend)
        with self.assertRaises(ValueError):
            reward(prompts=[self.task["prompt"], self.task["prompt"]], completions=["pass", "pass"],
                   task_id=[self.task["task_id"], "mbpp:11"])
        self.assertEqual(backend.calls, [])

    def test_backend_injection_and_fixture_data_cannot_claim_production_scope(self):
        kwargs = {"policy_identity": {"model": "fixture"}}
        with self.assertRaisesRegex(ValueError, "injection"):
            VerifiedCodeReward(self.bundle, self.ledger, sandbox=FixtureSandbox(), **kwargs)
        with self.assertRaisesRegex(ValueError, "injection"):
            VerifiedCodeReward(self.bundle, self.ledger, sandbox=FixtureSandbox(), allow_fixture=True, **kwargs)
        with self.assertRaisesRegex(ValueError, "fixture tasks"):
            VerifiedCodeReward(self.bundle, self.ledger, allow_fixture=True, **kwargs)
        self.assertFalse(self.ledger.exists())

    def test_bundle_change_before_or_during_reward_invalidates_session(self):
        for timing in ("before", "during"):
            with self.subTest(timing=timing):
                path = self.bundle.parent / "public_tasks.jsonl"
                original = path.read_bytes()
                self.ledger = self.root / f"tamper-{timing}.jsonl"
                mutate = lambda: path.write_bytes(original + b"\n")
                reward = self.reward(FixtureSandbox(on_run=mutate if timing == "during" else None))
                if timing == "before":
                    mutate()
                with self.assertRaises(RewardIntegrityError):
                    self.call(reward)
                self.assertEqual(reward.last_batch_rewards, [])
                with self.assertRaises(RewardIntegrityError):
                    reward.finish()
                path.write_bytes(original)

    def test_ledger_is_exclusive_hash_chained_and_contains_hashes_not_text_or_tests(self):
        reward = self.reward()
        self.call(reward)
        self.call(reward, ["no python!"])
        summary = reward.finish()
        records = [json.loads(line) for line in self.ledger.read_text().splitlines()]
        previous = None
        for i, row in enumerate(records):
            self.assertEqual(row["sequence"], i)
            self.assertEqual(row["previous_record_sha256"], previous)
            body = dict(row)
            previous = body.pop("record_sha256")
            self.assertEqual(canonical_sha256(body), previous)
            self.assertNotIn("completion", row)
            self.assertNotIn("test_list", row)
            self.assertNotIn("prompt", row)
        self.assertEqual(summary["ledger"]["chain_head"], previous)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.reward()

    def test_changed_ledger_never_accepted_as_resume_or_valid_finish(self):
        reward = self.reward()
        self.call(reward)
        with self.ledger.open("a") as handle:
            handle.write("{}\n")
        with self.assertRaises(RewardIntegrityError):
            self.call(reward)
        with self.assertRaises(RewardIntegrityError):
            reward.finish()

    def test_constructor_copies_policy_and_backend_cannot_mutate_frozen_names(self):
        class Mutator(FixtureSandbox):
            def run(self, code, tests, imports, *, candidate_names=None):
                candidate_names.append("other")
                tests.clear()
                return outcome()
        reward = self.reward(Mutator())
        self.call(reward)
        self.call(reward)
        self.assertEqual(reward._private["fixture:sum"]["candidate_names"], ["sum"])
        self.assertEqual(len(reward._private["fixture:sum"]["test_list"]), 2)


if __name__ == "__main__":
    unittest.main()
