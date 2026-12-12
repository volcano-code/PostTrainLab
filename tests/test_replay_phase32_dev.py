"""Portable replay must reject cross-study joins and never infer retries from missing code."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab.provenance import canonical_sha256
from scripts.replay_phase32_dev import _bind, _diagnostics, replay


def episode(*hashes):
    return {"turns": [{"code_sha256": value} for value in hashes]}


class ReplayTests(unittest.TestCase):
    def test_missing_code_and_reverted_edits_are_not_unchanged(self):
        a, b = "a"*64, "b"*64
        rows = [{"A": episode(*turns), "B": episode(*turns[:1])} for turns in (
            (a,), (b,), (), (a, a, a), (a, b, a), (None, a), (None, None), (a, None, a))]
        rows[6]["B"] = episode(None, None)
        stats = _diagnostics(rows, [
            {"first_public_status": "passed", "left_success": False},
            {"first_public_status": "passed", "left_success": True},
            {"first_public_status": None, "left_success": False},
            *[{"first_public_status": "assertion_failed", "left_success": False}] * 5,
        ])
        self.assertEqual(stats["first_public_pass_final_fail"], 1)
        self.assertEqual(stats["A"]["comparable_retried_tasks"], 2)
        self.assertEqual(stats["A"]["unchanged_tasks"], 1)
        self.assertEqual(stats["A"]["unchanged_task_rate"], .5)
        self.assertEqual(stats["A"]["comparable_retries"], 4)
        self.assertEqual(stats["A"]["unchanged_retries"], 2)
        self.assertIsNone(stats["B"]["unchanged_task_rate"])
        self.assertEqual(stats["B"]["unchanged_retries"], 0)

    def test_non_dev_and_fixture_are_rejected_before_loading_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "base_evaluation"
            folder.mkdir()
            for split, fixture in [("test", False), ("train", False), ("dev", True)]:
                with self.subTest(split=split, fixture=fixture):
                    (folder / "evaluation_manifest.json").write_text(json.dumps({"split": split, "fixture": fixture}))
                    with self.assertRaises(ValueError):
                        replay(root, root / "absent.json")

    def test_different_protocols_require_same_task_source_policy_and_runtime(self):
        files = {"adapter_config.json": "a"*64, "adapter_model.safetensors": "b"*64}
        sha = canonical_sha256(files)
        rev, template = "d"*40, "e"*64
        model = {"id": "test/model", "revision": rev}
        runtime = {"device": "cuda", "dtype": "bfloat16"}
        policy = {"training_stage": "sft", "base_model_id": model["id"], "base_model_revision": rev,
                  "tokenizer_revision": rev, "adapter_sha256": sha, "chat_template_sha256": template}
        sandbox = {"image_id": "sha256:"+"a"*64, "implementation_sha256": "f"*64, "controller_python": "3.12",
                   "controller_implementation": "CPython", "controller_machine": "test",
                   "image_architecture": "amd64", "controller_pointer_bits": 64}
        source = {"task_ids": ["task"], "bundle_id": "source", "protocol_sha256": "single",
                  "source": {"sha256": "raw"}, "files": {"public_tasks.jsonl": {"sha256": "public"}},
                  "protocol": {"generation": {"max_prompt_tokens": 2048}}}
        decode = {"num_beams": 1, "do_sample": False, "max_new_tokens": 512, "use_cache": True}
        single = {"resolved_generation_config": decode, "task_ids": ["task"], "generation_code_revision": rev, "generation_config": {"max_prompt_tokens": 2048},
                  "bundle_id": "source", "protocol_sha256": "single", "source_sha256": "raw",
                  "public_tasks_sha256": "public", "policy": policy, "sandbox_preflight": sandbox,
                  "execution_config": {**runtime, "attention_implementation": "sdpa", "hub_kernels": False}}
        base = dict(single, policy={**policy, "training_stage": "base", "adapter_sha256": None})
        reload = {"model_artifact_identity": sha, "verification_code_revision": rev, "runtime": runtime,
                  "training_report_sha256": "1"*64}
        adapter = {"training_method": "sft", "sha256": sha, "chat_template_sha256": template,
                   "sft_variant": "admitted_single_turn", "files": files, "sft_run_sha256": "1"*64,
                   "reload_verification": reload}
        repair = {"resolved_generation_config": decode, "training_stage": "sft", "adapter": adapter, "model_id": model["id"],
                  "model_revision": rev, "runtime": runtime, "chat_template_sha256": template,
                  "attention_implementation": "sdpa", "hub_kernels": False,
                  "generation_config": {"max_prompt_tokens": 4096}}
        paired = {"task_ids": ["task"], "bundle_id": "derived", "protocol_sha256": "repair",
                  "policy_identity": repair, "sandbox_preflight": sandbox}
        config = {"model": model, "runtime": runtime, "generation": {"max_prompt_tokens": 4096}}
        self.assertEqual(_bind(base, single, paired, source, config), sha)
        for field, bad in (("task_ids", ["other"]), ("policy_identity/model_id", "other"),
                           ("policy_identity/model_revision", "1"*40), ("policy_identity/adapter/sha256", "0"*64),
                           ("policy_identity/adapter/reload_verification/model_artifact_identity", "b"*64),
                           ("policy_identity/adapter/files/adapter_config.json", "3"*64),
                           ("sandbox_preflight/image_id", "other"), ("policy_identity/runtime/dtype", "float32"),
                           ("policy_identity/resolved_generation_config/use_cache", False),
                           ("policy_identity/generation_config/max_prompt_tokens", 2048)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                other = copy.deepcopy(paired)
                target = other
                *segments, key = field.split("/")
                for part in segments:
                    target = target[part]
                target[key] = bad
                _bind(base, single, other, source, config)
        for field in ("source_sha256", "bundle_id", "public_tasks_sha256", "protocol_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                _bind(base, dict(single, **{field: "other"}), paired, source, config)
        with self.assertRaises(ValueError):
            _bind(single, base, paired, source, config)


class StartingCheckpointTests(unittest.TestCase):
    def test_exploratory_runs_require_the_same_policy_settings_and_frozen_tasks(self):
        from scripts.replay_phase32_dev import _check_start

        identity = {"adapter": None, "model_id": "frozen", "history_renderer": "Qwen",
                    "training_stage": "base", "config_sha256": "start", "policy_sha256": "left"}
        a = {"task_ids": [1, 2], "bundle_id": "dev", "protocol_sha256": "abc",
             "code_revision": "src", "policy_identity": identity, "sandbox_preflight": {
                 "image_id": "img", "implementation_sha256": "env", "controller_machine": "test",
                 "controller_python": "3.12", "controller_implementation": "CPython",
                 "controller_pointer_bits": 64, "image_architecture": "amd64"}}
        b = {**a, "policy_identity": {**identity, "adapter": {"weights": "digest"}, "training_stage": "sft",
                                      "config_sha256": "pilot", "policy_sha256": "right"}}
        _check_start(a, b, "start")
        for change in ({"task_ids": [2, 1]}, {"bundle_id": "wrong"}, {"protocol_sha256": "other"},
                       {"policy_identity": {**identity, "history_renderer": "other"}},
                       {"policy_identity": {**identity, "adapter": {"secret": "different"}}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _check_start({**a, **change}, b, "start")

    def test_common_first_failures_only_count_true_intersections(self):
        from scripts.replay_phase32_dev import _common_failures

        def trial(statuses):
            return [{"task_id": k, "first_public_failed": fail, "left_success": True, "right_success": False}
                    for k, fail in enumerate(statuses)]
        self.assertEqual(_common_failures(trial([True, False]), trial([False, True]))["tasks"], 0)
        shared = _common_failures(trial([True, True]), trial([False, True]))
        self.assertEqual(shared["tasks"], 1)
        self.assertEqual(shared["base_recovered"], {"A": 1, "B": 0})
        self.assertEqual(shared["sft_recovered"], {"A": 1, "B": 0})
