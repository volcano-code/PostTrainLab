"""Shared-prefix repair must preserve budgets and keep final tests private."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab import repair
from posttrainlab.cli import main
from posttrainlab.code_eval import _jsonl, _write_json, _write_jsonl
from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair_data import prepare_repair_bundle
from posttrainlab.repair_policy import RepairContextLimit
from posttrainlab.rl_data import prepare_fixture_rl_tasks

from tests.test_repair import BAD, GOOD, SECRET, ROOT, ScriptedPolicy, RecordedSandbox, fixtures


def pair(policy, sandbox, *, first="A", **changes):
    task, private, protocol = fixtures()
    return repair._run_pair(task, private, {**protocol, **changes}, policy, sandbox,
                            identity=policy.identity, bundle_id="a"*64, run_nonce="b"*32,
                            fixture=True, first=first)


class AuditedSandbox(RecordedSandbox):
    def __init__(self, config, outcomes):
        super().__init__(outcomes)
        files = {name: canonical_sha256(name) for name in ("python_worker.py", "sandbox.py", "verifier.py")}
        self.runtime = {"image_id": "sha256:" + "1" * 64, "image": config["image"], "limits": config,
                        "worker_sha256": files["python_worker.py"], "implementation_sha256": canonical_sha256(files)}
        self.files = files

    def preflight(self):
        return {**self.runtime, "ok": True, "implementation_files": self.files, "controller_python": "3.12",
                "controller_implementation": "CPython", "controller_machine": "test", "image_architecture": "amd64",
                "controller_pointer_bits": 64}

    def run(self, *args, **kwargs):
        return {**super().run(*args, **kwargs), "sandbox": self.runtime}


class PairedControllerTests(unittest.TestCase):
    def test_measured_stop_and_greedy_decoding_are_verified(self):
        decode = {"num_beams": 1, "num_return_sequences": 1, "do_sample": False, "max_new_tokens": 512,
                  "eos_token_id": [3], "use_cache": True}
        policy = {"resolved_generation_config": decode, "token_accounting": "model_token_ids"}
        effective = {**decode, "max_new_tokens": 2}
        action = {"resolved_generation_config": effective,
                  "resolved_generation_config_sha256": canonical_sha256(effective), "eos_token_ids": [3],
                  "completion_token_ids": [3], "prompt_token_ids": [5], "finish_reason": "eos"}
        repair._validate_pair_decode(action, policy, 2)
        repair._validate_pair_decode({**action, "completion_token_ids": [1, 2], "finish_reason": "length"}, policy, 2)
        for change in ({"finish_reason": "length"}, {"completion_token_ids": [3, 3]},
                       {"completion_token_ids": [1]}, {"eos_token_ids": [4]},
                       {"resolved_generation_config_sha256": "a" * 64}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                repair._validate_pair_decode({**action, **change}, policy, 2)
        for change in ({"do_sample": True}, {"max_new_tokens": 512}, {"use_cache": False}):
            mutated = {**effective, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                repair._validate_pair_decode({**action, "resolved_generation_config": mutated,
                                              "resolved_generation_config_sha256": canonical_sha256(mutated)}, policy, 2)

    def test_pair_protocol_and_study_agree(self):
        plan = json.loads((ROOT / "configs/phase32_study.json").read_text())["primary"]
        self.assertEqual(plan["protocol"], repair._PAIR_SPEC["name"])
        for arm in ("A", "B"):
            self.assertEqual(plan[arm], repair._PAIR_SPEC[arm])

    def test_actual_shared_execution_diverges_only_after_public_failure(self):
        for first in ("A", "B"):
            with self.subTest(first=first):
                policy = ScriptedPolicy([BAD, GOOD])
                sandbox = RecordedSandbox(["assertion_failed", "passed", "passed", "passed", "passed"])
                row = pair(policy, sandbox, first=first)
                self.assertTrue(row["ok"])
                a, b = row["A"], row["B"]
                self.assertEqual(len(policy.seen), 3)
                self.assertEqual(len(sandbox.calls), 5)
                self.assertEqual(policy.seen[1][:-1], policy.seen[2][:-1])
                self.assertEqual(a["turns"][0]["action"], b["turns"][0]["action"])
                self.assertNotEqual(a["episode_id"], b["episode_id"])
                self.assertNotIn(SECRET, json.dumps(policy.seen))
                self.assertNotIn("host/private", json.dumps(policy.seen))
                self.assertNotIn("assertion_failed", policy.seen[1 if first == "A" else 2][-1]["content"])
                self.assertIn("assertion_failed", policy.seen[1 if first == "B" else 2][-1]["content"])
                for ep in (a, b):
                    self.assertEqual(ep["budget"]["used"]["public_tool_calls"], 2)
                    self.assertEqual(ep["budget"]["used"]["final_grader_calls"], 1)
                    self.assertTrue(ep["success"])

    def test_first_public_pass_does_not_retry_after_private_failure(self):
        policy = ScriptedPolicy([GOOD])
        sandbox = RecordedSandbox(["passed", "assertion_failed"])
        row = pair(policy, sandbox)
        self.assertEqual(len(policy.seen), 1)
        self.assertEqual(len(sandbox.calls), 2)
        self.assertFalse(row["A"]["success"])
        self.assertEqual(row["A"], row["B"])

    def test_context_limit_before_first_turn_counts_once(self):
        policy = ScriptedPolicy()
        with patch.object(policy, "generate", side_effect=RepairContextLimit(5000, effective_limit=4096)) as gen:
            row = pair(policy, RecordedSandbox([]))
        self.assertEqual(row["A"], row["B"])
        self.assertEqual(row["B"]["stop_reason"], "max_prompt_tokens")
        self.assertEqual(gen.call_count, 1)

    def test_independent_deadlines_charge_prefix_but_not_other_arm(self):
        policy = ScriptedPolicy([BAD, GOOD])
        elapsed = [0]
        original = policy.generate
        def tick(*args, **kw):
            elapsed[0] += [5, 6, 3][len(policy.seen)]
            return original(*args, **kw)
        sandbox = RecordedSandbox(["assertion_failed", "passed", "passed", "passed"])
        with patch("posttrainlab.repair.time.monotonic", side_effect=lambda: elapsed[0]), patch.object(policy, "generate", tick):
            row = pair(policy, sandbox, max_episode_seconds=10)
        self.assertEqual(row["A"]["stop_reason"], "max_episode_seconds")
        self.assertIsNone(row["A"]["terminal_reward"])
        self.assertEqual(row["B"]["shared_prefix_seconds"], 5)
        self.assertEqual(row["B"]["budget"]["used"]["interaction_seconds"], 8)
        self.assertTrue(row["B"]["success"])

    def test_invalid_source_never_creates_a_synthetic_tool_call(self):
        row = pair(ScriptedPolicy(["invalid !"]), RecordedSandbox([]))
        for k in ("A", "B"):
            ep = row[k]
            self.assertEqual(len(ep["turns"]), 3)
            self.assertEqual(ep["budget"]["used"]["public_tool_calls"], 0)
            self.assertTrue(ep["truncated"])
            self.assertIsNone(ep["terminal_reward"])

    def test_reaching_tool_limit_stops_both_arms(self):
        sandbox = RecordedSandbox(["assertion_failed", "passed", "passed"])
        row = pair(ScriptedPolicy(), sandbox, max_public_tool_calls=1)
        for k in ("A", "B"):
            self.assertEqual(row[k]["stop_reason"], "max_public_tool_calls")
            self.assertEqual(len(row[k]["turns"]), 1)


class PairedRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        protocol = json.loads((ROOT / "configs/mbpp_code_eval_v1.json").read_text())
        prepare_fixture_rl_tasks(root / "source", [{"task_id": "fixture:add", "description": "Return x+1.",
            "reference": GOOD, "test_list": ["assert add_one(1) == 2", "assert add_one(94247) == 94248"]}],
            protocol=protocol)
        prepare_repair_bundle(root / "source/rl_manifest.json", ROOT / "configs/mbpp_repair_v1.json",
                              root / "bundle", allow_fixture=True)
        self.bundle = root / "bundle/repair_manifest.json"
        self.out = root / "run"
        self.manifest = self.out / "paired_run.json"

    def execute(self, outcomes=None):
        limits = json.loads(self.bundle.read_text())["sandbox"]
        statuses = outcomes or ["assertion_failed", "passed", "assertion_failed", "passed", "passed"]
        policy = ScriptedPolicy()
        post = {"ok": True, "policy_sha256": policy.identity["policy_sha256"]}
        with patch("posttrainlab.repair.DockerSandbox", return_value=AuditedSandbox(limits, statuses)), (
            patch.object(policy, "verify_unchanged", return_value=post)
        ):
            return repair.run_fixture_repair(self.bundle, self.out, policy, paired=True)

    def test_rehashed_environment_mismatch_rejected(self):
        original = self.execute()
        for stage, key, value in [("policy_postflight", "policy_sha256", "b" * 64),
                                  ("sandbox_preflight", "image_id", "sha256:" + "c" * 64),
                                  ("sandbox_preflight", "limits", {}),
                                  ("sandbox_preflight", "implementation_sha256", "f" * 64)]:
            with self.subTest(field=key):
                run = copy.deepcopy(original)
                run[stage][key] = value
                del run["run_id"]
                run["run_id"] = canonical_sha256(run)
                self.manifest.unlink()
                _write_json(self.manifest, run)
                with self.assertRaisesRegex(ValueError, "policy|sandbox"):
                    repair.compare_repair_run(self.manifest, allow_fixture=True)

    def test_strict_size_boundary_for_large_trajectory_files(self):
        path = self.bundle.parent / "test.jsonl"
        path.write_bytes(b'{"x":1}\n')
        self.assertEqual(_jsonl(path, max_bytes=8)[0], [{"x": 1}])
        with self.assertRaises(ValueError):
            _jsonl(path, max_bytes=7)

    def test_entire_paired_run_is_audited_and_isolated_from_v1(self):
        run = self.execute()
        self.assertTrue(run["ok"], run)
        report = repair.compare_repair_run(self.manifest, allow_fixture=True)
        self.assertEqual(report["summary"]["right_wins"], 1)
        self.assertEqual(report["summary"]["physical_cost"]["public_tool_calls"], 3)
        self.assertEqual(report["evidence_level"], "software_fixture")
        self.assertFalse(report["model_quality_evaluated"])
        self.assertNotIn(SECRET, (self.out / "public_traces.jsonl").read_text())
        with self.assertRaises(ValueError):
            repair.load_repair_run(self.manifest, allow_fixture=True)
        with self.assertRaises(ValueError):
            repair.compare_repair_run(self.manifest)
        with self.assertRaises(FileExistsError):
            self.execute()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["compare-repair", "--run", str(self.manifest), "--allow-fixture"]), 0)
        self.assertEqual(json.loads(output.getvalue())["summary"], report["summary"])

    def test_infrastructure_failure_aborts_without_score(self):
        for phase, outcomes in enumerate([["infrastructure_error"], ["assertion_failed", "infrastructure_error"],
                                         ["assertion_failed", "passed", "passed", "infrastructure_error"]]):
            self.out = self.out.parent / str(phase)
            self.manifest = self.out / "paired_run.json"
            run = self.execute(outcomes)
            self.assertFalse(run["ok"])
            self.assertFalse(run["complete_task_coverage"])
            self.assertIsNone(run["summary"])
            with self.assertRaises(ValueError):
                repair.compare_repair_run(self.manifest, allow_fixture=True)

    def test_rehashed_feedback_downgrade_rejected(self):
        run = self.execute()
        path = self.out / "pairs.jsonl"
        row = json.loads(path.read_text())
        ep = row["A"]
        ep["turns"][0]["feedback_message"] = row["B"]["turns"][0]["feedback_message"]
        del ep["episode_sha256"]
        ep["episode_sha256"] = canonical_sha256(ep)
        path.unlink()
        run["files"]["pairs.jsonl"]["sha256"] = _write_jsonl(path, [row])
        self.manifest.unlink()
        del run["run_id"]
        run["run_id"] = canonical_sha256(run)
        _write_json(self.manifest, run)
        with self.assertRaisesRegex(ValueError, "feedback"):
            repair.compare_repair_run(self.manifest, allow_fixture=True)

    def test_rehashed_arm_order_rejected(self):
        run = self.execute()
        path = self.out / "pairs.jsonl"
        row = json.loads(path.read_text())
        row["first"] = "B"
        path.unlink()
        run["files"]["pairs.jsonl"]["sha256"] = _write_jsonl(path, [row])
        del run["run_id"]
        run["run_id"] = canonical_sha256(run)
        self.manifest.unlink()
        _write_json(self.manifest, run)
        with self.assertRaisesRegex(ValueError, "arm order"):
            repair.compare_repair_run(self.manifest, allow_fixture=True)

    def test_rehashed_inflated_summary_rejected(self):
        run = self.execute()
        run["summary"]["right_wins"] = 45
        self.manifest.unlink()
        del run["run_id"]
        run["run_id"] = canonical_sha256(run)
        _write_json(self.manifest, run)
        with self.assertRaisesRegex(ValueError, "summary"):
            repair.compare_repair_run(self.manifest, allow_fixture=True)
