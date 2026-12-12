"""Repair policy serialization/provenance checks without optional ML packages."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from posttrainlab.provenance import file_sha256
from posttrainlab.repair_history import history_identity
from posttrainlab.repair_policy import (
    HFRepairPolicy, RepairContextLimit, load_fixture_repair_policy,
    load_repair_policy, prepare_repair_prompt,
)


class Tokenizer:
    def __init__(self):
        self.calls = []
        self.template = "stable-char-fixture"

    def get_chat_template(self):
        return self.template

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), kwargs))
        text = "".join("<" + row["role"] + ">" + row["content"] + "</>" for row in messages)
        if kwargs["add_generation_prompt"]:
            text += "<assistant>"
        return [ord(char) for char in text]


def history():
    return [
        {"role": "system", "content": "Return Python."},
        {"role": "user", "content": "Increment x."},
        {"role": "assistant", "content": "def f(x): return x - 1"},
        {"role": "user", "content": '{"status":"assertion_failed","tests_passed":0}'},
    ]


def config():
    return {"schema_version": 1, "model": {"id": "Qwen/Qwen3.5-2B", "revision": "a" * 40,
                                           "trust_remote_code": False},
            "generation": {"do_sample": False, "max_new_tokens": 8, "max_prompt_tokens": 4096,
                           "enable_thinking": False, "seed": 17},
            "runtime": {"device": "cpu", "dtype": "float32"}}


class PromptTests(unittest.TestCase):
    def test_public_feedback_is_in_exact_tokenized_history(self):
        tokenizer = Tokenizer()
        messages = history()
        result = prepare_repair_prompt(messages, tokenizer, 4096)
        self.assertIn('"status":"assertion_failed"', "".join(map(chr, result)))
        self.assertEqual(tokenizer.calls[0][0], messages)
        for _, settings in tokenizer.calls:
            self.assertIs(settings["enable_thinking"], False)
            self.assertIs(settings["truncation"], False)
            self.assertIs(settings["return_dict"], False)

    def test_overlength_measured_before_generation_without_truncation(self):
        tokenizer = Tokenizer()
        with self.assertRaises(RepairContextLimit) as caught:
            prepare_repair_prompt(history(), tokenizer, 10)
        self.assertGreater(caught.exception.prompt_tokens, 10)
        self.assertEqual(caught.exception.effective_limit, 10)
        self.assertEqual(caught.exception.reason, "protocol_prompt_limit")
        self.assertEqual(len(tokenizer.calls), 1)

    def test_pinned_history_override_is_local_and_preserves_source(self):
        tokenizer = Tokenizer()
        original = tokenizer.template = "history {%- if loop.index0 > ns.last_query_index %}"
        key = hashlib.sha256(original.encode()).hexdigest()
        messages = history()
        messages[2]["content"] = 'def f(): return "</think>"'
        with patch("posttrainlab.repair_history._QWEN", key):
            result = prepare_repair_prompt(messages, tokenizer, 4096)
            self.assertEqual(history_identity(original)["history_renderer"], "qwen35_empty_thinking_v1")
        self.assertEqual(history_identity(original)["history_renderer"], "native_v1")
        self.assertEqual(tokenizer.get_chat_template(), original)
        self.assertEqual(tokenizer.calls[0][1]["chat_template"], "history {%- if true %}")
        self.assertEqual(tokenizer.calls[0][0][2]["reasoning_content"], "")
        self.assertNotIn("reasoning_content", messages[2])
        self.assertIn(messages[2]["content"], "".join(map(chr, result)))

    def test_template_that_rewrites_past_turns_is_rejected(self):
        class Rewriter(Tokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return [len(messages)] + super().apply_chat_template(messages, **kwargs)
        with self.assertRaisesRegex(ValueError, "prefix"):
            prepare_repair_prompt(history(), Rewriter(), 4096)

    def test_non_text_tool_fields_and_wrong_role_order_are_rejected(self):
        bad = [[], history()[:-1], [{"role": "tool", "content": "private"}],
               [{"role": "user", "content": "x", "hidden_tests": ["SECRET"]}],
               [{"role": "user", "content": "x"}, {"role": "system", "content": "late"},
                {"role": "user", "content": "more"}]]
        for messages in bad:
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                prepare_repair_prompt(messages, Tokenizer(), 4096)

    def test_eos_only_prior_answer_is_a_valid_empty_assistant_text(self):
        messages = history()
        messages[2]["content"] = ""
        self.assertTrue(prepare_repair_prompt(messages, Tokenizer(), 4096))

    def test_bool_and_malformed_token_ids_are_not_counts(self):
        with self.assertRaises(ValueError):
            prepare_repair_prompt(history(), Tokenizer(), True)
        class BadIDs(Tokenizer):
            def apply_chat_template(self, *args, **kwargs):
                return [True, 2]
        with self.assertRaises(ValueError):
            prepare_repair_prompt(history(), BadIDs(), 4096)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "config.json"

    def write(self, profile):
        self.path.write_text(json.dumps(profile))

    def test_sft_without_reload_is_rejected_before_loading_weights(self):
        profile = config()
        profile["sft_run"] = "unverified.json"
        self.write(profile)
        with patch("posttrainlab.cli.code_checkout", return_value=("a" * 40, False)), \
                patch("posttrainlab.repair_policy._load_runtime") as loader:
            with self.assertRaisesRegex(ValueError, "reload"):
                load_repair_policy(self.path)
            loader.assert_not_called()

    def test_offline_fixture_cannot_claim_pinned_real_model_identity(self):
        self.write(config())
        with patch("posttrainlab.cli.code_checkout", return_value=("a" * 40, False)), \
                patch("posttrainlab.repair_policy._load_runtime") as loader:
            with self.assertRaisesRegex(ValueError, "fixture identity"):
                load_fixture_repair_policy(self.path, Path(self.temp.name) / "base")
            loader.assert_not_called()

    def test_production_rejects_dirty_source_or_fixture_revision(self):
        for dirty, revision in ((True, "a" * 40), (False, "0" * 40)):
            profile = config()
            profile["model"]["revision"] = revision
            self.write(profile)
            with patch("posttrainlab.cli.code_checkout", return_value=("a" * 40, dirty)), \
                    patch("posttrainlab.repair_policy._load_runtime") as loader:
                with self.assertRaises(ValueError):
                    load_repair_policy(self.path)
                loader.assert_not_called()

    def test_saved_fixture_method_cannot_silently_ignore_artifact_pair(self):
        with self.assertRaises(ValueError):
            load_fixture_repair_policy(self.path, Path("base"), method="sft")
        with self.assertRaises(ValueError):
            load_fixture_repair_policy(self.path, Path("base"), trained_path=Path("run"),
                                       reload_path=Path("reload"), method="base")

    def test_changed_input_or_template_invalidates_execution(self):
        self.write(config())
        policy = HFRepairPolicy()
        policy._closed = False
        policy._tokenizer = Tokenizer()
        policy._template = policy._tokenizer.template
        policy._tracked = {self.path: file_sha256(self.path)}
        self.path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            policy.verify_unchanged()
        policy._tracked = {}
        policy._tokenizer.template = "rewritten"
        with self.assertRaisesRegex(ValueError, "template changed"):
            policy.verify_unchanged()

    def test_context_capacity_and_frozen_limits_fail_before_ml_import(self):
        policy = HFRepairPolicy()
        policy._closed = False
        policy._config = config()
        policy._tokenizer = Tokenizer()
        policy._template = policy._tokenizer.template
        policy._model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=10))
        with self.assertRaises(RepairContextLimit) as caught:
            policy.generate(history(), max_new_tokens=8, max_prompt_tokens=4096)
        self.assertEqual(caught.exception.effective_limit, 2)
        self.assertEqual(caught.exception.reason, "model_context_capacity")
        self.assertGreater(caught.exception.prompt_tokens, 2)
        with self.assertRaisesRegex(ValueError, "frozen"):
            policy.generate(history(), max_new_tokens=9, max_prompt_tokens=4096)


if __name__ == "__main__":
    unittest.main()
