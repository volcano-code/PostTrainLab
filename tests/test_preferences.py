"""Stdlib-only preference provenance tests; synthetic backend never executes code."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.code_eval import _write_json, _write_jsonl
from posttrainlab.preferences import (
    _FILE_ROLES, _SELECTION, _policy, _select_pairs, _text_hash,
    checked_sft_source, collect_fixture_preferences, collect_preferences, load_preference_bundle,
    validate_preference_config,
)
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.rewards import RewardInfrastructureError, VerifiedCodeReward
from posttrainlab.rl_data import load_rl_bundle, prepare_fixture_rl_tasks

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "sha256:" + "2" * 64
IMPLEMENTATION = "3" * 64


def config():
    return {
        "schema_version": 1, "model": {"id": "fixture/local", "revision": "a" * 40, "trust_remote_code": False},
        "runtime": {"device": "cpu", "dtype": "float32"},
        "sampling": {"samples_per_task": 4, "max_prompt_tokens": 128, "max_new_tokens": 1,
                     "seed": 17, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "enable_thinking": False},
        "allowed_data_licenses": ["CC-BY-4.0"],
    }


def resolved(config_value):
    return {
        "do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
        "typical_p": 1.0, "min_p": 0.0, "epsilon_cutoff": 0.0, "eta_cutoff": 0.0,
        "num_beams": 1, "num_return_sequences": 1, "max_new_tokens": config_value["sampling"]["max_new_tokens"],
        "min_new_tokens": 0, "min_length": 0, "repetition_penalty": 1.0,
        "encoder_repetition_penalty": 1.0, "no_repeat_ngram_size": 0, "encoder_no_repeat_ngram_size": 0,
        "renormalize_logits": False, "remove_invalid_values": False, "use_cache": True,
        "eos_token_id": [2], "pad_token_id": 0, "return_dict_in_generate": False,
        "output_scores": False, "output_logits": False, "output_attentions": False, "output_hidden_states": False,
    }


def sft_identity():
    files = {"adapter_config.json": "1" * 64, "adapter_model.safetensors": "2" * 64}
    base = {"config.json": "3" * 64, "model.safetensors": "4" * 64}
    return {
        "sha256": canonical_sha256(files), "files": files, "sft_run_sha256": "5" * 64,
        "chat_template_sha256": "6" * 64, "training_method": "sft", "source_kind": "sft_fixture_result",
        "fixture_base": {"path": "/explicit/unit-test/base", "files": base, "sha256": canonical_sha256(base)},
        "reload_verification": {
            "reload_report_sha256": "7" * 64, "training_report_sha256": "5" * 64,
            "model_artifact_identity": canonical_sha256(files), "probe_binding_sha256": "8" * 64,
            "trainable_parameter_identity": "9" * 64, "verification_code_revision": "a" * 40,
            "runtime": {"device": "cpu", "dtype": "float32", "attn_implementation": "sdpa", "use_kernels": False},
        },
    }


class DeclaredFixtureBackend:
    """Contract outcomes only; no candidate Python is executed by this test."""

    def __init__(self, values):
        self.values = iter(values)

    def preflight(self):
        return {"ok": True, "image_id": IMAGE, "implementation_sha256": IMPLEMENTATION,
                "evidence_level": "software_fixture"}

    def run(self, code, tests, imports, *, candidate_names=None):
        value = next(self.values)
        if value is None:
            raise OSError("explicit simulated Docker loss")
        return {
            "ok": True, "success": bool(value), "status": "passed" if value else "assertion_failed",
            "tests_passed": len(tests) if value else 0, "tests_total": len(tests), "wall_seconds": 0.125,
            "candidate_executed": True, "worker_ready": True, "cleanup_confirmed": True,
            "attachment_disconnected": True,
            "sandbox": {"image_id": IMAGE, "implementation_sha256": IMPLEMENTATION},
        }


class PreferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        protocol = json.loads((ROOT / "configs/mbpp_code_eval_v1.json").read_text())
        tasks = [{"task_id": f"fixture:{name}", "description": f"{name}: return the sum of two integers.",
                  "reference": "def add(a,b): return a+b", "test_list": ["assert add(2,3) == 5"], "test_imports": []}
                 for name in ("mixed", "pass", "fail")]
        prepare_fixture_rl_tasks(self.root / "rl", tasks, protocol=protocol)
        self.rl = self.root / "rl/rl_manifest.json"
        self.source, self.tasks, _ = load_rl_bundle(self.rl, allow_fixture=True, include_private=False)
        self.output = self.root / "preferences"
        self.output.mkdir()
        self.path = self.output / "preference_manifest.json"

    def bundle(self, values=None):
        values = values if values is not None else [0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0]
        configuration = config()
        sft, effective = sft_identity(), resolved(configuration)
        policy = _policy(configuration, self.source, sft, effective, [2], 0, [3, 4])
        policy_hash = canonical_sha256(policy)
        shutil.copyfile(self.rl, self.output / "source_rl_manifest.json")
        shutil.copyfile(self.rl.parent / "public_tasks.jsonl", self.output / "public_tasks.jsonl")
        reward = VerifiedCodeReward(self.rl, self.output / "rewards.jsonl", policy_identity=policy,
                                    sandbox=DeclaredFixtureBackend(values), allow_fixture=True,
                                    evidence_level="software_fixture")
        candidates = []
        for task_index, task in enumerate(self.tasks):
            group_values = values[task_index * 4:task_index * 4 + 4]
            texts = ["def add(a,b): return a+b" if value else "def add(a,b): return 0" for value in group_values]
            token_ids = [[3 if value else 4] for value in group_values]
            rewards = reward(prompts=[task["prompt"]] * 4, completions=texts,
                             task_id=[task["task_id"]] * 4, completion_ids=token_ids)
            for sample_index, (text, ids, value, event) in enumerate(zip(texts, token_ids, rewards, reward.last_batch_records, strict=True)):
                prompt = [9, task_index + 10, 8]
                row = {
                    "schema_version": 1, **{key: task[key] for key in ("task_id", "task_family", "split", "task_sha256")},
                    "prompt_input_ids": prompt, "prompt_sha256": _text_hash(task["prompt"]),
                    "prompt_token_ids_sha256": canonical_sha256(prompt), "completion": text,
                    "completion_sha256": _text_hash(text), "completion_input_ids": ids,
                    "completion_token_ids_sha256": canonical_sha256(ids), "prompt_tokens": len(prompt),
                    "completion_tokens": len(ids), "sample_index": sample_index, "rollout_index": task_index * 4 + sample_index,
                    "policy_sha256": policy_hash, "termination": "length", "eos_emitted": False,
                    "token_budget_reached": True, "generation_seconds": 0.25,
                    "reward": value, "status": event["status"], "reward_record_sha256": event["record_sha256"],
                }
                row["candidate_id"] = canonical_sha256(row)
                candidates.append(row)
        summary = reward.finish()
        pairs, coverage, counts = _select_pairs(self.tasks, candidates, 4)
        _write_jsonl(self.output / "candidates.jsonl", candidates)
        _write_jsonl(self.output / "pairs.jsonl", pairs)
        records = {"source_rl_manifest.json": 1, "public_tasks.jsonl": 3, "candidates.jsonl": 12,
                   "pairs.jsonl": len(pairs), "rewards.jsonl": 14}
        manifest = {
            "schema_version": 1, "kind": "frozen_dpo_preference_bundle", "ok": bool(pairs),
            "status": "completed" if pairs else "no_preference_pairs", "fixture": True, "evidence_level": "software_fixture",
            "check_only": False, "collection_executed": True, "training_executed": False, "model_quality_evaluated": False,
            "train_only": True, "split": "train", "dev_content_consumed": False, "test_content_consumed": False,
            "fixed_sft_policy": True, "seed_search": False, "selection_rule": _SELECTION,
            "config": configuration, "config_sha256": canonical_sha256(configuration),
            "model": configuration["model"], "runtime": configuration["runtime"], "initial_sft_adapter": sft,
            "source_rl_bundle_id": self.source["bundle_id"], "source_rl_manifest_sha256": file_sha256(self.rl),
            "source_code": {"revision": "a" * 40, "dirty": True, "files": {"preferences.py": "b" * 64}},
            "task_count": 3, "task_ids": self.source["task_ids"], "candidate_count": 12, "pair_count": len(pairs),
            "artifact_inputs_unchanged": True, "backend_injected": True, "errors": [],
            "policy": policy, "policy_sha256": policy_hash, "resolved_generation_config": effective,
            "coverage": coverage, "coverage_counts": counts, "reward_summary": summary,
            "costs": {"sampled_candidates": 12, "model_loading_seconds": 0.125, "generation_seconds": 3.0,
                      "reward_execution_seconds": 1.5, "collection_wall_seconds": 5.0,
                      "prompt_tokens_processed": 36, "generated_tokens_including_eos": 12,
                      "seed_search": False, "generation_attempts_per_task": 4},
            "files": {name: {"sha256": file_sha256(self.output / name), "records": records[name], "role": role}
                      for name, role in _FILE_ROLES.items()},
        }
        manifest["bundle_id"] = canonical_sha256(manifest)
        _write_json(self.path, manifest)
        return manifest

    def resign(self, manifest, filename=None, rows=None):
        if filename is not None:
            (self.output / filename).unlink()
            _write_jsonl(self.output / filename, rows)
            manifest["files"][filename]["sha256"] = file_sha256(self.output / filename)
            manifest["files"][filename]["records"] = len(rows)
        manifest.pop("bundle_id", None)
        manifest["bundle_id"] = canonical_sha256(manifest)
        self.path.write_text(json.dumps(manifest))

    def assert_invalid(self, pattern=None):
        with self.assertRaisesRegex(ValueError, pattern or "."):
            load_preference_bundle(self.path, allow_fixture=True)

    def test_config_requires_unwarped_sampling_immutable_source_and_fixed_budget(self):
        self.assertEqual(validate_preference_config(config()), [])
        for section, key, value in (("sampling", "top_k", 50), ("sampling", "top_p", .9),
                                    ("sampling", "temperature", .8), ("sampling", "seed", True),
                                    ("sampling", "samples_per_task", 1), ("sampling", "enable_thinking", True),
                                    ("model", "revision", "main"), ("model", "trust_remote_code", True),
                                    ("runtime", "dtype", "bfloat16")):
            bad = config()
            bad[section][key] = value
            with self.subTest(section=section, key=key):
                self.assertTrue(validate_preference_config(bad))
        bad = config()
        bad["generation"] = {"do_sample": False}
        self.assertTrue(validate_preference_config(bad))

    def test_full_coverage_first_pass_first_fail_and_no_private_reader(self):
        self.bundle()
        # An accepted training bundle is self-contained, without source tests.
        shutil.rmtree(self.rl.parent)
        manifest, pairs, tracked = load_preference_bundle(self.path, allow_fixture=True)
        self.assertEqual(manifest["coverage_counts"], {"paired": 1, "all_passed": 1, "all_failed": 1})
        self.assertEqual(manifest["candidate_count"], 12)
        self.assertEqual(len(pairs), 1)
        candidates = [json.loads(line) for line in (self.output / "candidates.jsonl").read_text().splitlines()]
        self.assertEqual(pairs[0]["chosen_candidate_id"], candidates[1]["candidate_id"])
        self.assertEqual(pairs[0]["rejected_candidate_id"], candidates[0]["candidate_id"])
        self.assertEqual(pairs[0]["chosen_input_ids"], [3])  # no appended EOS
        self.assertEqual(len(tracked), 6)
        self.assertFalse(any(path.name == "verifiers.jsonl" for path in tracked))

    def test_signal_counts_groups_without_creating_more_pairs(self):
        from posttrainlab.preferences import preference_signal
        self.bundle()
        with self.assertRaises(ValueError):
            preference_signal(self.path)
        sig = preference_signal(self.path, allow_fixture=True)
        self.assertEqual(sig["passed_histogram"], [1, 0, 1, 0, 1])
        self.assertEqual(sig["mixed_groups"], 1)
        self.assertEqual(sig["pair_count"], 1)
        self.assertEqual(sig["constant_groups"], 2)
        self.assertAlmostEqual(sig["mean_population_variance"], 0.25 / 3)
        self.assertFalse(sig["on_policy_grpo_evaluated"])
        self.assertTrue(sig["fixture"])

    def test_zero_signal_can_be_audited_but_never_used_for_training(self):
        from posttrainlab.preferences import preference_signal
        manifest = self.bundle([0]*8+[1]*4)
        manifest["errors"] = ["all tasks have equal-reward candidates; no DPO pairs were manufactured"]
        self.resign(manifest)
        sig = preference_signal(self.path, allow_fixture=True)
        self.assertEqual(sig["passed_histogram"], [2, 0, 0, 0, 1])
        self.assertEqual(sig["pair_count"], 0)
        self.assertEqual(sig["mixed_groups"], 0)
        self.assertEqual(sig["mean_population_variance"], 0.0)
        self.assert_invalid()
        manifest["coverage"][0]["passed"] = 1
        self.resign(manifest)
        with self.assertRaises(ValueError):
            preference_signal(self.path, allow_fixture=True)

    def test_zero_signal_rejects_a_nonempty_or_misreported_ledger(self):
        from posttrainlab.preferences import preference_signal
        manifest = self.bundle([0]*12)
        manifest["errors"] = ["all tasks have equal-reward candidates; no DPO pairs were manufactured"]
        self.resign(manifest, "pairs.jsonl", [{"fake": True}])
        with self.assertRaises(ValueError):
            preference_signal(self.path, allow_fixture=True)

    def test_fixture_requires_explicit_opt_in_and_cannot_claim_production(self):
        manifest = self.bundle()
        with self.assertRaisesRegex(ValueError, "allow_fixture"):
            load_preference_bundle(self.path)
        manifest["fixture"] = False
        manifest["evidence_level"] = "model_preferences"
        self.resign(manifest)
        self.assert_invalid("real isolated backend")

    def test_re_signed_alternate_correct_candidate_is_not_first_pass(self):
        manifest = self.bundle()
        candidates = [json.loads(line) for line in (self.output / "candidates.jsonl").read_text().splitlines()]
        pairs = [json.loads(line) for line in (self.output / "pairs.jsonl").read_text().splitlines()]
        pairs[0]["chosen_candidate_id"] = candidates[2]["candidate_id"]
        pairs[0].pop("pair_id")
        pairs[0]["pair_id"] = canonical_sha256(pairs[0])
        self.resign(manifest, "pairs.jsonl", pairs)
        self.assert_invalid("deterministic")

    def test_re_signed_candidate_cannot_change_actual_reward_token_hash(self):
        manifest = self.bundle()
        candidates = [json.loads(line) for line in (self.output / "candidates.jsonl").read_text().splitlines()]
        row = candidates[0]
        row["completion_input_ids"] = [3]
        row["completion_token_ids_sha256"] = canonical_sha256([3])
        row.pop("candidate_id")
        row["candidate_id"] = canonical_sha256(row)
        self.resign(manifest, "candidates.jsonl", candidates)
        self.assert_invalid("reward ledger event")

    def test_re_signed_candidate_text_cannot_change_reward_binding(self):
        manifest = self.bundle()
        candidates = [json.loads(line) for line in (self.output / "candidates.jsonl").read_text().splitlines()]
        row = candidates[0]
        row["completion"] = "def add(a,b): return a+b"
        row["completion_sha256"] = _text_hash(row["completion"])
        row.pop("candidate_id")
        row["candidate_id"] = canonical_sha256(row)
        self.resign(manifest, "candidates.jsonl", candidates)
        self.assert_invalid("reward ledger event")

    def test_missing_last_candidate_and_equal_reward_coverage_cannot_be_hidden(self):
        manifest = self.bundle()
        candidates = [json.loads(line) for line in (self.output / "candidates.jsonl").read_text().splitlines()]
        manifest["candidate_count"] -= 1
        self.resign(manifest, "candidates.jsonl", candidates[:-1])
        self.assert_invalid("exactly K")

    def test_coverage_and_costs_are_recomputed_not_trusted(self):
        manifest = self.bundle()
        for field, value in (("coverage_counts", {"paired": 3, "all_passed": 0, "all_failed": 0}),
                             ("coverage", [])):
            original = copy.deepcopy(manifest)
            manifest[field] = value
            self.resign(manifest)
            self.assert_invalid("coverage")
            manifest = original
        manifest["costs"]["generated_tokens_including_eos"] += 1
        self.resign(manifest)
        self.assert_invalid("costs")

    def test_zero_pairs_retains_all_tasks_and_is_not_a_training_bundle(self):
        manifest = self.bundle([0] * 12)
        self.assertEqual(manifest["pair_count"], 0)
        self.assertEqual(manifest["coverage_counts"], {"paired": 0, "all_passed": 0, "all_failed": 3})
        self.assertEqual(len(manifest["coverage"]), 3)
        self.assert_invalid("successful complete")

    def test_chain_tamper_even_after_file_and_bundle_rehash_rejected(self):
        manifest = self.bundle()
        ledger = [json.loads(line) for line in (self.output / "rewards.jsonl").read_text().splitlines()]
        ledger[3]["previous_record_sha256"] = "b" * 64
        ledger[3].pop("record_sha256")
        ledger[3]["record_sha256"] = canonical_sha256(ledger[3])
        self.resign(manifest, "rewards.jsonl", ledger)
        self.assert_invalid("chain")

    def test_infrastructure_error_remains_invalid_never_a_rejected_candidate(self):
        policy = {"kind": "explicit-unit-fixture"}
        reward = VerifiedCodeReward(self.rl, self.root / "failed.jsonl", policy_identity=policy,
                                    sandbox=DeclaredFixtureBackend([1, None]), allow_fixture=True,
                                    evidence_level="software_fixture")
        with self.assertRaises(RewardInfrastructureError):
            reward(prompts=[self.tasks[0]["prompt"]] * 2, completions=["def add(a,b): return a+b"] * 2,
                   task_id=[self.tasks[0]["task_id"]] * 2, completion_ids=[[3], [3]])
        self.assertIsNone(reward.last_batch_records[-1]["reward"])
        self.assertTrue(reward.last_batch_records[-1]["optimization_must_abort"])
        self.assertFalse(reward.finish()["ok"])

    def test_complete_output_inventory_rejects_added_or_symlink_files(self):
        self.bundle()
        (self.output / "verifiers.jsonl").write_text("do not consume")
        self.assert_invalid("complete artifact inventory")
        (self.output / "verifiers.jsonl").unlink()
        copied = self.root / "candidates-copy.jsonl"
        shutil.copyfile(self.output / "candidates.jsonl", copied)
        (self.output / "candidates.jsonl").unlink()
        (self.output / "candidates.jsonl").symlink_to(copied)
        self.assert_invalid("file inventory")

    def test_same_runtime_and_independent_sft_source_are_hard_gates(self):
        metadata = sft_identity()
        metadata.pop("reload_verification")
        metadata.pop("fixture_base")
        metadata.pop("source_kind")
        identity = sft_identity()["reload_verification"]
        with patch("posttrainlab.generation._adapter_from_run", return_value=(self.root, metadata, {})), \
                patch("posttrainlab.reload.validate_sft_reload_evidence", return_value=(identity, {})):
            _, actual, _ = checked_sft_source(self.root / "sft.json", self.root / "reload.json", config()["model"], config()["runtime"])
            self.assertEqual(actual["source_kind"], "sft_launch")
            self.assertEqual(actual["reload_verification"], identity)
            with self.assertRaisesRegex(ValueError, "runtime"):
                checked_sft_source(self.root / "sft.json", self.root / "reload.json", config()["model"],
                                   {"device": "cuda", "dtype": "bfloat16"})
        with self.assertRaisesRegex(ValueError, "both required"):
            checked_sft_source(None, None, config()["model"], config()["runtime"])

    def test_fixture_wrapper_refuses_production_evidence_before_any_loading(self):
        with self.assertRaisesRegex(ValueError, "software_fixture"):
            collect_fixture_preferences("absent", "absent", self.output, fixture_base_path="absent",
                                        sft_result_path="absent", sft_reload_path="absent", evidence_level="model_preferences")

    def test_check_only_creates_nothing_and_never_loads_model_or_starts_sandbox(self):
        profile = self.root / "profile.json"
        _write_json(profile, config())
        output = self.root / "check-only-must-not-exist"
        source = {**self.source, "fixture": False, "task_count": 119,
                  "source": {"license": "CC-BY-4.0"}}
        code = {"revision": "a" * 40, "dirty": False, "files": {"preferences.py": "b" * 64}}
        with patch("posttrainlab.rl_data.load_rl_bundle", return_value=(source, self.tasks, None)), \
                patch("posttrainlab.rl_data.rl_bundle_files", return_value={}), \
                patch("posttrainlab.preferences.checked_sft_source", return_value=(self.root, sft_identity(), {})), \
                patch("posttrainlab.preferences._source_code", return_value=(code, {})), \
                patch("posttrainlab.generation._load_runtime") as loader, \
                patch("posttrainlab.rewards.VerifiedCodeReward") as scorer:
            report = collect_preferences(profile, self.rl, output, sft_run="not-opened", sft_reload="not-opened", check_only=True)
        self.assertTrue(report["ok"])
        self.assertTrue(report["check_only"])
        self.assertFalse(report["collection_executed"])
        self.assertFalse(output.exists())
        loader.assert_not_called()
        scorer.assert_not_called()

    def test_existing_output_rejected_before_preflight_including_check_only(self):
        for check_only in (False, True):
            with self.subTest(check_only=check_only), self.assertRaisesRegex(ValueError, "already exists"):
                collect_preferences("absent", "absent", self.output, sft_run="absent", sft_reload="absent", check_only=check_only)

    def test_import_and_consumer_do_not_import_optional_ml_packages(self):
        self.bundle()
        script = (
            "import sys\n"
            "class DenyML:\n"
            " def find_spec(self, fullname, path=None, target=None):\n"
            "  if fullname.split('.')[0] in {'torch','transformers','trl','datasets','peft','accelerate'}:\n"
            "   raise AssertionError('optional model import: ' + fullname)\n"
            "sys.meta_path.insert(0,DenyML())\n"
            "from posttrainlab.preferences import load_preference_bundle\n"
            f"manifest,pairs,tracked=load_preference_bundle({str(self.path)!r},allow_fixture=True)\n"
            "assert len(pairs)==1\n"
        )
        completed = subprocess.run([sys.executable, "-c", script], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
