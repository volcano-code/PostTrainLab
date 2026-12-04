"""Standard-library gates for admitted DPO pairs and exact loss support."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.dpo import (_inputs, launch_dpo, prepare_dpo_rows, run_dpo,
                              validate_dpo_batch, validate_dpo_config)


def config() -> dict:
    return {
        "schema_version": 1,
        "model": {"id": "Qwen/Qwen3.5-2B", "revision": "a" * 40, "trust_remote_code": False},
        "allowed_data_licenses": ["CC-BY-4.0"],
        "dpo": {
            "max_length": 32, "max_steps": 2, "batch_size": 1, "gradient_accumulation_steps": 2,
            "learning_rate": 1e-5, "seed": 17, "device": "cpu", "dtype": "float32",
            "beta": 0.1, "loss_type": "sigmoid", "label_smoothing": 0.0, "activation_checkpointing": False,
            "lora": {"enabled": True, "r": 4, "alpha": 8, "dropout": 0.0,
                     "target_modules": ["q_proj", "v_proj"]},
        },
    }


def pair(pair_id="pair-1", **changes) -> dict:
    result = {
        "pair_id": pair_id, "task_id": "train-1", "task_family": "python_code", "split": "train",
        "prompt": "Public prompt", "prompt_input_ids": [1, 2], "chosen": "passing code",
        "rejected": "failing code", "chosen_input_ids": [3, 9], "rejected_input_ids": [4],
        "chosen_reward": 1.0, "rejected_reward": 0.0,
        "chosen_candidate_id": "candidate-pass", "rejected_candidate_id": "candidate-fail",
    }
    result.update(changes)
    return result


class TokenizerFixture:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return [1, 2]

    def batch_decode(self, sequences, **kwargs):
        self.decode_call = sequences, kwargs
        return ["passing code", "failing code"]


class ConfigurationTests(unittest.TestCase):
    def test_standard_profile(self):
        self.assertEqual(validate_dpo_config(config()), [])

    def test_implicit_or_changed_objective_rejected(self):
        for key, value in (("beta", 0.2), ("label_smoothing", .1), ("loss_type", "ipo"),
                           ("precompute_ref_log_probs", True), ("sync_ref_model", True),
                           ("reference_free", True), ("max_prompt_length", 10),
                           ("learning_rate", float("nan")), ("seed", True), ("max_steps", False)):
            with self.subTest(key=key):
                profile = config()
                profile["dpo"][key] = value
                self.assertTrue(validate_dpo_config(profile))
        profile = config()
        del profile["dpo"]["label_smoothing"]
        self.assertTrue(validate_dpo_config(profile))

    def test_immutable_model_and_zero_dropout_required(self):
        for key, value in (("revision", "main"), ("trust_remote_code", True), ("id", "local-path")):
            profile = config()
            profile["model"][key] = value
            self.assertTrue(validate_dpo_config(profile))
        for key, value in (("enabled", False), ("dropout", .1), ("target_modules", ["q_proj", "q_proj"])):
            profile = config()
            profile["dpo"]["lora"][key] = value
            self.assertTrue(validate_dpo_config(profile))

    def test_fixture_cannot_be_implicitly_promoted_to_production(self):
        for kwargs in ({"fixture_base_path": "not-opened"}, {"evidence_level": "software_fixture"},
                       {"evidence_level": "real_data_grpo"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_dpo(config(), "not-opened", "not-created", sft_run="not-opened", sft_reload="not-opened", **kwargs)
        with self.assertRaisesRegex(ValueError, "initial SFT"):
            run_dpo(config(), "not-opened", "not-created", sft_run=None, sft_reload=None)

    def test_import_has_no_training_dependency_side_effects(self):
        code = "import sys; import posttrainlab.dpo; assert not {'torch','trl','transformers','peft'} & set(sys.modules)"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)


class PreparationTests(unittest.TestCase):
    def test_preserves_sampled_eos_and_no_eos_completions(self):
        tokenizer = TokenizerFixture()
        prepared, report = prepare_dpo_rows([pair()], tokenizer, 4)
        self.assertEqual(prepared, [{"pair_id": "pair-1", "task_id": "train-1", "prompt_ids": [1, 2],
                                    "chosen_ids": [3, 9], "rejected_ids": [4]}])
        self.assertFalse(report["eos_insertion"])
        self.assertFalse(report["retokenization"])
        self.assertIs(tokenizer.calls[0][1]["truncation"], False)
        self.assertIs(tokenizer.calls[0][1]["enable_thinking"], False)

    def test_overlength_rejects_entire_pair_without_shortening(self):
        with self.assertRaisesRegex(ValueError, "entire input"):
            prepare_dpo_rows([pair()], TokenizerFixture(), 3)

    def test_changed_prompt_or_completion_tokens_rejected(self):
        tokenizer = TokenizerFixture()
        with self.assertRaisesRegex(ValueError, "sampled prompt"):
            prepare_dpo_rows([pair(prompt_input_ids=[2, 1])], tokenizer, 8)
        with self.assertRaisesRegex(ValueError, "verified candidate texts"):
            prepare_dpo_rows([pair(chosen="different code")], tokenizer, 8)

    def test_no_heldout_duplicate_empty_or_invalid_token_rows(self):
        cases = [[], [pair(), pair()], [pair(split="dev")], [pair(split="test")],
                 [pair(chosen_input_ids=[])], [pair(chosen_input_ids=[True])],
                 [pair(rejected_input_ids=[-1])], [pair(chosen_reward=0)],
                 [pair(chosen_input_ids=[4])]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                prepare_dpo_rows(rows, TokenizerFixture(), 8)

    def test_tokenizer_errors_do_not_echo_candidate_text(self):
        tokenizer = TokenizerFixture()
        tokenizer.batch_decode = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("PRIVATE CODE"))
        with self.assertRaises(ValueError) as caught:
            prepare_dpo_rows([pair()], tokenizer, 8)
        self.assertNotIn("PRIVATE CODE", str(caught.exception))


class CompletionMaskTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"pair_id": "a", "task_id": "t", "prompt_ids": [1, 2],
                      "chosen_ids": [3, 9], "rejected_ids": [4]}]
        # The EOS=PAD ID 9 is supervised only where it was actually generated.
        self.ids = [[1, 2, 3, 9], [1, 2, 4, 9]]
        self.attention = [[1, 1, 1, 1], [1, 1, 1, 0]]
        self.mask = [[0, 0, 1, 1], [0, 0, 1, 0]]

    def test_exact_support_including_eos_but_excluding_pad(self):
        counts = validate_dpo_batch(self.rows, self.ids, self.attention, self.mask)
        self.assertEqual(counts["completion_tokens"], 3)
        self.assertEqual(counts["prompt_tokens"], 4)
        self.assertEqual(counts["padding_tokens"], 1)

    def test_prompt_supervision_pad_supervision_eos_masking_rejected(self):
        for row, column, value in ((0, 0, 1), (0, 3, 0), (1, 3, 1)):
            corrupted = copy.deepcopy(self.mask)
            corrupted[row][column] = value
            with self.subTest(row=row, column=column), self.assertRaisesRegex(ValueError, "completion-only masks"):
                validate_dpo_batch(self.rows, self.ids, self.attention, corrupted)

    def test_token_rewrite_branch_swap_or_truncation_rejected(self):
        for ids in ([[1, 2, 5, 9], [1, 2, 4, 9]], list(reversed(self.ids)), [[1, 2, 3], [1, 2, 4]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate_dpo_batch(self.rows, ids, self.attention, self.mask)


class LauncherTests(unittest.TestCase):
    def test_sampler_initialization_and_reference_cannot_use_different_sft(self):
        initial = {"sha256": "a" * 64}
        sampled = {"sha256": "b" * 64}
        with patch("posttrainlab.preferences.load_preference_bundle", return_value=(
            {"policy": {"initial_sft_adapter": sampled}}, [pair()], {},
        )), patch("posttrainlab.preferences.checked_sft_source", return_value=(Path("unused"), initial, {})):
            with self.assertRaisesRegex(ValueError, "exact verified SFT"):
                _inputs(config(), Path("unused"), Path("sft.json"), Path("reload.json"))

    def test_actual_source_license_is_checked_against_dpo_allowlist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source_rl_manifest.json"
            source.write_text(json.dumps({"source": {"license": "not-allowed"}}))
            from posttrainlab.provenance import file_sha256
            initial = {"sha256": "a" * 64}
            with patch("posttrainlab.preferences.load_preference_bundle", return_value=(
                {"policy": {"initial_sft_adapter": initial}, "model": config()["model"]}, [pair()],
                {source: file_sha256(source)},
            )), patch("posttrainlab.preferences.checked_sft_source", return_value=(root, initial, {})):
                with self.assertRaisesRegex(ValueError, "source license"):
                    _inputs(config(), root / "preference_manifest.json", root / "sft.json", root / "reload.json")

    def test_check_only_is_read_only_and_does_not_train(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg, bundle = root / "config.json", root / "preference_manifest.json"
            cfg.write_text(json.dumps(config()))
            bundle.write_text("{}")
            from posttrainlab.provenance import file_sha256
            with patch("posttrainlab.dpo._inputs", return_value=(
                {"bundle_id": "b" * 64}, [pair()], {bundle: file_sha256(bundle)}, root, {"sha256": "c" * 64},
            )), patch("posttrainlab.cli.code_checkout", return_value=("a" * 40, False)), \
                    patch("posttrainlab.dpo.run_dpo") as train:
                report = launch_dpo(cfg, bundle, root / "output", sft_run=root / "sft.json", sft_reload=root / "reload.json", check_only=True)
            self.assertTrue(report["ok"], report)
            self.assertFalse(report["training_executed"])
            self.assertFalse((root / "output").exists())
            train.assert_not_called()

    def test_missing_verified_sft_fails_before_consuming_preferences(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text(json.dumps(config()))
            report = launch_dpo(path, "not-opened", Path(temporary) / "output", sft_run=None, sft_reload=None, check_only=True)
            self.assertFalse(report["ok"])
            self.assertIn("initial SFT", report["errors"][0])


if __name__ == "__main__":
    unittest.main()
