"""Dependency-free GRPO admission/group/launcher tests; mocks are not run evidence."""

from __future__ import annotations

import builtins
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.grpo import (
    _bundle_inputs, _checked_adapter, _decode_reward_completions, launch_grpo, prepare_grpo_rows,
    reward_group_statistics, run_grpo, validate_grpo_config,
)
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.rl_data import prepare_fixture_rl_tasks


def config() -> dict:
    return {
        "schema_version": 1,
        "model": {"id": "Qwen/Qwen3.5-2B", "revision": "a" * 40, "trust_remote_code": False},
        "allowed_data_licenses": ["CC-BY-4.0"],
        "grpo": {
            "max_prompt_tokens": 32, "max_completion_length": 16, "max_steps": 2,
            "batch_size": 2, "gradient_accumulation_steps": 4, "num_generations": 8,
            "learning_rate": 1e-5, "seed": 17, "device": "cpu", "dtype": "float32",
            "temperature": 1.0, "top_p": 1.0, "top_k": 0, "beta": 0.0,
            "num_iterations": 1, "loss_type": "dapo", "scale_rewards": "group",
            "epsilon": 0.2, "epsilon_high": 0.2, "mask_truncated_completions": True,
            "activation_checkpointing": False,
            "lora": {"enabled": True, "r": 4, "alpha": 8, "dropout": 0.0,
                     "target_modules": ["q_proj", "v_proj"]},
        },
    }


def task(task_id="train-1", **changes) -> dict:
    record = {"task_id": task_id, "task_family": "python_code", "split": "train", "prompt": "Public prompt."}
    record.update(changes)
    record["task_sha256"] = canonical_sha256(record)
    return record


class TokenizerFixture:
    def __init__(self, ids=None):
        self.ids = [1, 2, 3] if ids is None else ids
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.ids


class ConfigurationTests(unittest.TestCase):
    def test_supported_explicit_profile(self):
        self.assertEqual(validate_grpo_config(config()), [])
        for loss in ("grpo", "dr_grpo", "dapo"):
            profile = config()
            profile["grpo"]["loss_type"] = loss
            self.assertEqual(validate_grpo_config(profile), [])

    def test_unknown_generation_overrides_and_implicit_defaults_are_rejected(self):
        for key, value in (("generation_kwargs", {"forced_eos_token_id": 2}), ("use_vllm", True),
                           ("max_prompt_length", 32), ("rollout_func", "anything")):
            profile = config()
            profile["grpo"][key] = value
            self.assertTrue(validate_grpo_config(profile))
        profile = config()
        del profile["grpo"]["mask_truncated_completions"]
        self.assertTrue(validate_grpo_config(profile))

    def test_filtered_or_tempered_sampling_offpolicy_reuse_and_dropout_fail_closed(self):
        for key, value in (("temperature", .9), ("top_p", .95), ("top_k", 10),
                           ("num_iterations", 2), ("beta", .01)):
            with self.subTest(key=key):
                profile = config()
                profile["grpo"][key] = value
                self.assertTrue(validate_grpo_config(profile))
        profile = config()
        profile["grpo"]["lora"]["dropout"] = .1
        self.assertTrue(validate_grpo_config(profile))

    def test_group_batch_and_finite_numeric_validation(self):
        for key, value in (("num_generations", 1), ("num_generations", 3), ("max_steps", True),
                           ("learning_rate", float("nan")), ("seed", -1), ("epsilon", float("inf")),
                           ("mask_truncated_completions", 0), ("dtype", "float16")):
            with self.subTest(key=key, value=value):
                profile = config()
                profile["grpo"][key] = value
                self.assertTrue(validate_grpo_config(profile))

    def test_immutable_model_and_lora_inventory_required(self):
        for field, value in (("revision", "main"), ("trust_remote_code", True), ("id", "local-path")):
            profile = config()
            profile["model"][field] = value
            self.assertTrue(validate_grpo_config(profile))
        for targets in ([], ["q_proj", "q_proj"], [".*"]):
            profile = config()
            profile["grpo"]["lora"]["target_modules"] = targets
            self.assertTrue(validate_grpo_config(profile))

    def test_injection_requires_complete_explicit_fixture(self):
        for kwargs in ({"model": object()}, {"model": object(), "tokenizer": object()},
                       {"fixture_sandbox": object()}, {"fixture_code_token_ids": [5, 6]},
                       {"fixture_base_path": "not-opened"},
                       {"evidence_level": "software_fixture", "model": object()}):
            with self.subTest(kwargs=list(kwargs)), self.assertRaises(ValueError):
                run_grpo(config(), "not-opened", "not-created", **kwargs)

    def test_sft_initialization_requires_a_paired_independent_reload_report(self):
        with self.assertRaisesRegex(ValueError, "requires its independent"):
            _checked_adapter(Path("not-opened"), None, config())
        with self.assertRaisesRegex(ValueError, "matching SFT run"):
            _checked_adapter(None, Path("not-opened"), config())
        self.assertEqual(_checked_adapter(None, None, config()), (None, None, {}))

    def test_sft_continuation_cannot_change_the_verified_reload_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "adapter_config.json").write_text(json.dumps({
                "r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"],
            }))
            with patch("posttrainlab.generation._adapter_from_run", return_value=(root, {}, {})), \
                    patch("posttrainlab.reload.validate_sft_reload_evidence", return_value=(
                        {"runtime": {"device": "cuda", "dtype": "bfloat16"}}, {})):
                with self.assertRaisesRegex(ValueError, "continuation device and dtype"):
                    _checked_adapter(root / "training_run.json", root / "reload.json", config())


class PromptAndGroupTests(unittest.TestCase):
    def test_reward_decodes_entire_sample_without_extracting_reasoning_content(self):
        class Decoder:
            def batch_decode(self, ids, **kwargs):
                self.seen = (ids, kwargs)
                return ["<think>hmm</think>def add_one(x):\n    return x + 1"]
        tokenizer = Decoder()
        output = _decode_reward_completions(tokenizer, [[3, 4, 5]])
        self.assertTrue(output[0].startswith("<think>hmm</think>"))
        self.assertEqual(tokenizer.seen, ([[3, 4, 5]], {
            "skip_special_tokens": True, "clean_up_tokenization_spaces": False,
        }))

    def test_reward_token_decode_rejects_empty_or_invalid_sequences(self):
        for token_ids in ([], [[]], [[True]], [[-1]], "ids"):
            with self.subTest(token_ids=token_ids), self.assertRaises(ValueError):
                _decode_reward_completions(object(), token_ids)

    def test_all_prompts_preserved_as_conversations_without_private_columns(self):
        tokenizer = TokenizerFixture()
        public = [task(), task("train-2")]
        rows, report = prepare_grpo_rows(public, tokenizer, 3)
        self.assertEqual(report["accepted_records"], 2)
        self.assertEqual(report["token_ids"], {"train-1": [1, 2, 3], "train-2": [1, 2, 3]})
        self.assertEqual(rows, [{"task_id": entry["task_id"], "prompt": [{"role": "user", "content": entry["prompt"]}]} for entry in public])
        for _, kwargs in tokenizer.calls:
            self.assertIs(kwargs["enable_thinking"], False)
            self.assertIs(kwargs["truncation"], False)

    def test_heldout_private_duplicate_and_changed_prompt_rejected(self):
        altered = task()
        altered["prompt"] = "different"
        cases = [[task(split="test")], [task(split="dev")], [task(answer="PRIVATE")],
                 [task(), task()], [altered], []]
        for public in cases:
            with self.subTest(public=public), self.assertRaises(ValueError):
                prepare_grpo_rows(public, TokenizerFixture(), 8)

    def test_any_overlength_prompt_rejects_whole_dataset_without_truncation(self):
        with self.assertRaisesRegex(ValueError, "entire input"):
            prepare_grpo_rows([task(), task("train-2")], TokenizerFixture(), 2)
        for ids in ([], [True], [-1], "text", {"input_ids": [1]}):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                prepare_grpo_rows([task()], TokenizerFixture(ids), 32)

    def test_template_error_does_not_copy_prompt_or_verifier_text(self):
        tokenizer = TokenizerFixture()
        tokenizer.apply_chat_template = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("PRIVATE"))
        with self.assertRaises(ValueError) as caught:
            prepare_grpo_rows([task(prompt="PRIVATE")], tokenizer, 32)
        self.assertNotIn("PRIVATE", str(caught.exception))

    def test_zero_groups_are_reported_alongside_actual_nonzero_advantages(self):
        result = reward_group_statistics(["a"] * 2 + ["b"] * 2, [0., 0., 0., 1.], [0., 0., -.7, .7], 2)
        self.assertTrue(result[0]["all_zero_reward"])
        self.assertTrue(result[0]["zero_variance"])
        self.assertEqual(result[0]["nonzero_advantages"], 0)
        self.assertEqual(result[1]["sample_reward_variance"], .5)
        self.assertEqual(result[1]["nonzero_advantages"], 2)

    def test_mixed_task_group_partial_group_and_nonfinite_advantages_rejected(self):
        cases = [(["a", "b"], [0., 1.], [0., 1.]), (["a"], [0.], [0.]),
                 (["a", "a"], [0., 1.], [float("nan"), 0.]), (["a", "a"], [0.], [0., 1.])]
        for ids, rewards, advantages in cases:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                reward_group_statistics(ids, rewards, advantages, 2)


class BundleTests(unittest.TestCase):
    def test_fixture_is_explicit_and_sampler_must_not_drop_train_tail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            protocol = json.loads((Path(__file__).resolve().parents[1] / "configs" / "mbpp_code_eval_v1.json").read_text())
            prepare_fixture_rl_tasks(root / "bundle", [{
                "task_id": "fixture:one", "description": "Return x plus one.",
                "reference": "def add_one(x):\n    return x + 1",
                "test_list": ["assert add_one(2) == 3"], "test_imports": [],
            }], protocol=protocol)
            manifest = root / "bundle" / "rl_manifest.json"
            with self.assertRaises(ValueError):
                _bundle_inputs(manifest, config())
            bundle, public, tracked = _bundle_inputs(manifest, config(), fixture=True)
            self.assertTrue(bundle["fixture"])
            self.assertEqual(len(public), 1)
            self.assertEqual(len(tracked), 3)
            profile = config()
            profile["grpo"]["batch_size"] = 4  # two prompts per generation; only one admitted
            with self.assertRaisesRegex(ValueError, "dropping a sampler tail"):
                _bundle_inputs(manifest, profile, fixture=True)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.configuration = self.root / "config.json"
        self.configuration.write_text(json.dumps(config()))
        self.bundle_path = self.root / "rl_manifest.json"
        self.bundle_path.write_text("{}")
        self.output = self.root / "run"
        self.bundle = {"bundle_id": "b" * 64, "files": {}}
        self.addCleanup(patch.stopall)
        patch("posttrainlab.grpo._bundle_inputs", side_effect=self._bundle).start()
        self.checkout = patch("posttrainlab.cli.code_checkout", return_value=("c" * 40, False)).start()
        patch("posttrainlab.grpo._environment", return_value={"python": "unit-test-mock"}).start()
        self.trainer = patch("posttrainlab.grpo.run_grpo", side_effect=self._run).start()

    def _bundle(self, path, configuration):
        return self.bundle, [task()], {self.bundle_path: file_sha256(self.bundle_path)}

    def _run(self, configuration, bundle, output, **kwargs):
        output.mkdir()
        return {"status": "completed", "training_executed": True, "global_step": 2, "evidence_level": "unit_test_mock"}

    def launch(self, **kwargs):
        return launch_grpo(self.configuration, self.bundle_path, self.output, **kwargs)

    def test_check_only_does_not_import_model_stack_invoke_trainer_or_create_output(self):
        importer = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "transformers", "peft", "datasets", "trl"}:
                raise AssertionError("check-only attempted a training-stack import")
            return importer(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded):
            result = self.launch(check_only=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["status"], "validated")
        self.assertFalse(result["training_executed"])
        self.assertFalse(result["dev_contents_opened"])
        self.assertFalse(result["test_contents_opened"])
        self.assertFalse(self.output.exists())
        self.trainer.assert_not_called()

    def test_invocation_has_only_train_bundle_and_persists_bound_identity(self):
        result = self.launch()
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.trainer.call_args.args[1], self.bundle_path)
        self.assertEqual(result["identity"]["config_sha256"], file_sha256(self.configuration))
        self.assertEqual(result["identity"]["train_task_ids"], ["train-1"])
        stored = json.loads((self.output / "training_run.json").read_text())
        self.assertEqual(stored["run_identity"], result["run_identity"])

    def test_dirty_source_invalidates_before_invocation(self):
        self.checkout.return_value = ("c" * 40, True)
        result = self.launch()
        self.assertFalse(result["ok"])
        self.trainer.assert_not_called()

    def test_input_mutation_after_actual_invocation_invalidates_report(self):
        def mutation(*args, **kwargs):
            result = self._run(*args, **kwargs)
            self.bundle_path.write_text('{"changed":true}')
            return result
        self.trainer.side_effect = mutation
        result = self.launch()
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "invalidated")
        self.assertTrue(result["training_executed"])

    def test_partial_failure_preserves_training_attempt_without_success_claim(self):
        def failure(*args, **kwargs):
            self.output.mkdir()
            (self.output / "grpo_result.json").write_text(json.dumps({
                "status": "failed", "training_executed": True, "global_step": 1,
                "evidence_level": "unit_test_mock", "error": "no nonzero advantage",
            }))
            raise RuntimeError("recorded failure")
        self.trainer.side_effect = failure
        result = self.launch()
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["training_executed"])
        self.assertEqual(result["trainer_result"]["global_step"], 1)

    def test_existing_output_cannot_be_overwritten(self):
        self.output.mkdir()
        self.assertFalse(self.launch()["ok"])
        self.trainer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
