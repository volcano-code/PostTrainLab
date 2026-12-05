"""Repair SFT admission/labels; scripted examples remain software evidence."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair_sft import (
    RepairSFTPreparationError, export_repair_sft, prepare_repair_sft_rows,
)


def episode(identity="episode-1", **changes):
    initial = [{"role": "system", "content": "Repair using public feedback."},
               {"role": "user", "content": "Return the sum."}]
    wrong, correct = "def add(a,b): return a-b", "def add(a,b): return a+b"
    feedback = "Public test failed. Try again."
    prior = initial + [{"role": "assistant", "content": wrong},
                       {"role": "user", "content": feedback}]
    result = {
        "schema_version": 1, "kind": "code_repair_episode", "episode_id": identity,
        "task_id": "task-1", "task_sha256": "a" * 64, "bundle_id": "b" * 64,
        "protocol_sha256": "c" * 64, "split": "train", "fixture": True,
        "initial_messages": initial,
        "turns": [
            {"turn_index": 0, "input_messages_sha256": canonical_sha256(initial),
             "action": {"completion": wrong, "private_extra": "RAW-ACTION-MARKER"},
             "feedback_message": feedback, "feedback_consumed": True,
             "public_result": {"status": "assertion_failed", "errors": ["RAW-RESULT-MARKER"]}},
            {"turn_index": 1, "input_messages_sha256": canonical_sha256(prior),
             "action": {"completion": correct}, "feedback_message": "UNCONSUMED-FEEDBACK-MARKER",
             "feedback_consumed": False, "public_result": {"status": "passed"}},
        ],
        "final_candidate_turn": 1, "terminated": True, "truncated": False,
        "success": True, "terminal_reward": 1.0,
        "final_result": {"errors": ["PRIVATE-GRADER-MARKER"], "test_list": ["PRIVATE-TEST-MARKER"]},
    }
    result.update(changes)
    result["episode_sha256"] = canonical_sha256(result)
    return result


def sft_record(identity="episode-1", **changes):
    source = episode(identity)
    messages = copy.deepcopy(source["initial_messages"])
    for turn in source["turns"]:
        messages.append({"role": "assistant", "content": turn["action"]["completion"]})
        if turn["feedback_consumed"]:
            messages.append({"role": "user", "content": turn["feedback_message"]})
    result = {
        "episode_id": identity, "task_id": "task-1", "split": "train", "fixture": True,
        "target_turn": 1, "episode_weight": 1, "messages": messages,
    }
    result.update(changes)
    return result


class Template:
    """Content-sensitive token fixture; never described as a model rollout."""

    def __init__(self):
        self.calls = []

    def get_chat_template(self):
        return "fixture: BOS (role content EOT)* assistant-generation-header"

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), kwargs))
        ids = [1]
        for message in messages:
            ids += [{"system": 10, "user": 11, "assistant": 12}[message["role"]]]
            ids += [100 + ord(character) for character in message["content"]] + [2]
        if kwargs["add_generation_prompt"]:
            ids += [12]
        return ids


class RepairSFTExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path, self.output = self.root / "run.json", self.root / "export"
        self.path.write_text('{"immutable":"run"}\n', encoding="utf-8")
        self.episodes = [episode()]
        self.run = {
            "ok": True, "split": "train", "train_only": True, "fixture": True,
            "evidence_level": "software_fixture", "episode_count": 1,
            "run_id": "d" * 64, "code_revision": "e" * 40,
        }

    def export(self, *, allow_fixture=True):
        with patch("posttrainlab.repair_sft._load_repair_run", return_value=(self.run, self.episodes)) as loader:
            result = export_repair_sft(self.path, self.output, allow_fixture=allow_fixture)
            loader.assert_called_once_with(self.path, allow_fixture=allow_fixture)
            return result

    def test_final_success_only_exports_public_consumed_history(self):
        snapshot = copy.deepcopy(self.episodes)
        report = self.export()
        raw = (self.output / "repair_sft_examples.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.split(b"\n") if line]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["messages"], sft_record()["messages"])
        self.assertEqual((row["target_turn"], row["episode_weight"]), (1, 1))
        self.assertEqual(row["source_episode_sha256"], self.episodes[0]["episode_sha256"])
        for marker in ("PRIVATE-GRADER", "PRIVATE-TEST", "RAW-RESULT", "RAW-ACTION", "UNCONSUMED-FEEDBACK"):
            self.assertNotIn(marker, raw.decode())
            self.assertNotIn(marker, json.dumps(report))
        self.assertEqual(report["files"]["repair_sft_examples.jsonl"]["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(report["source_episode_count"], 1)
        self.assertEqual(report["selected_episode_count"], 1)
        self.assertTrue(report["ok"])
        self.assertEqual(report["evidence_level"], "software_fixture")
        for field in ("token_supervision_verified", "rollout_token_alignment_verified", "online_rl_ready",
                      "rl_training_ready", "behavior_logprobs_available", "training_executed", "model_quality_evaluated"):
            self.assertIs(report[field], False)
        self.assertEqual(self.episodes, snapshot)

    def test_all_exclusions_are_counted_and_zero_success_is_not_ok(self):
        self.episodes = [
            episode("failed", success=False), episode("truncated", truncated=True, terminated=False),
            episode("active", terminated=False), episode("unscored", success=None),
            episode("missing", final_candidate_turn=None), episode("old", final_candidate_turn=0),
        ]
        self.run["episode_count"] = len(self.episodes)
        result = self.export()
        self.assertFalse(result["ok"])
        self.assertEqual(result["example_count"], 0)
        self.assertEqual(result["source_episode_count"], 6)
        self.assertEqual(result["excluded_episode_count"], 6)
        self.assertEqual(sum(result["excluded_reasons"].values()), 6)
        self.assertEqual(len(result["selection"]), 6)
        self.assertEqual((self.output / "repair_sft_examples.jsonl").read_bytes(), b"")
        self.assertTrue(result["errors"])

    def test_train_only_and_full_coverage_cannot_be_bypassed_by_fixture_flag(self):
        for field, bad_value in (("ok", False), ("split", "dev"), ("split", "test"),
                                 ("train_only", False), ("episode_count", 2)):
            original = self.run[field]
            self.run[field] = bad_value
            with self.subTest(field=field, value=bad_value), self.assertRaises(ValueError):
                self.export()
            self.assertFalse(self.output.exists())
            self.run[field] = original
        for split in ("dev", "test"):
            self.episodes = [episode(split=split, success=False)]
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "split=train"):
                self.export()
            self.assertFalse(self.output.exists())

    def test_source_loader_rejection_and_changed_manifest_cannot_export(self):
        with patch("posttrainlab.repair_sft._load_repair_run", side_effect=ValueError("hash mismatch")):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                export_repair_sft(self.path, self.output, allow_fixture=True)
        self.assertFalse(self.output.exists())

        def change_source(*args, **kwargs):
            self.path.write_text('{"changed":true}', encoding="utf-8")
            return self.run, self.episodes

        with patch("posttrainlab.repair_sft._load_repair_run", side_effect=change_source):
            with self.assertRaisesRegex(ValueError, "changed"):
                export_repair_sft(self.path, self.output, allow_fixture=True)
        self.assertFalse(self.output.exists())

    def test_fixture_opt_in_and_duplicate_episodes(self):
        with self.assertRaisesRegex(ValueError, "allow_fixture"):
            self.export(allow_fixture=False)
        self.episodes.append(copy.deepcopy(self.episodes[0]))
        self.run["episode_count"] = 2
        with self.assertRaisesRegex(ValueError, "unique"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_public_context_hash_and_feedback_consumption_are_enforced(self):
        cases = [(0, "turn_index", True), (1, "input_messages_sha256", "f" * 64),
                 (0, "feedback_consumed", False), (1, "feedback_consumed", True)]
        for index, field, value in cases:
            self.episodes = [episode()]
            self.episodes[0]["turns"][index][field] = value
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                self.export()
            self.assertFalse(self.output.exists())

    def test_unicode_line_separator_is_not_a_jsonl_record_boundary(self):
        self.episodes = [episode()]
        final = self.episodes[0]["turns"][-1]
        final["action"]["completion"] += "\n# Unicode \u2028\u2029 markers"
        self.export()
        raw = (self.output / "repair_sft_examples.jsonl").read_bytes()
        self.assertEqual(len([line for line in raw.split(b"\n") if line]), 1)
        self.assertIn("\u2028\u2029", json.loads(raw)["messages"][-1]["content"])

    def test_empty_earlier_assistant_remains_context_but_empty_target_is_rejected(self):
        earlier = self.episodes[0]["turns"][0]
        earlier["action"]["completion"] = ""
        prior = self.episodes[0]["initial_messages"] + [
            {"role": "assistant", "content": ""},
            {"role": "user", "content": earlier["feedback_message"]},
        ]
        self.episodes[0]["turns"][1]["input_messages_sha256"] = canonical_sha256(prior)
        self.export()
        rows = [json.loads(line) for line in (self.output / "repair_sft_examples.jsonl").read_bytes().split(b"\n") if line]
        prepared, report = prepare_repair_sft_rows(rows, Template(), 4096)
        self.assertTrue(report["token_supervision_verified"])
        self.assertEqual(rows[0]["messages"][2]["content"], "")
        self.assertTrue(prepared)
        rows[0]["messages"][-1]["content"] = ""
        with self.assertRaises(RepairSFTPreparationError):
            prepare_repair_sft_rows(rows, Template(), 4096)

    def test_existing_output_is_preserved(self):
        self.output.mkdir()
        marker = self.output / "existing.txt"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(marker.read_text(), "keep")


class RepairSFTPreparationTests(unittest.TestCase):
    def test_only_final_assistant_and_turn_ending_have_labels(self):
        item, tokenizer = sft_record(), Template()
        rows, report = prepare_repair_sft_rows([item], tokenizer, 4096)
        expected_target = [100 + ord(character) for character in item["messages"][-1]["content"]] + [2]
        row = rows[0]
        prefix_length = len(row["input_ids"]) - len(expected_target)
        self.assertEqual(row["labels"], [-100] * prefix_length + expected_target)
        self.assertEqual(row["attention_mask"], [1] * len(row["input_ids"]))
        self.assertEqual(tokenizer.calls[0][0], item["messages"][:-1])
        self.assertEqual(tokenizer.calls[1][0], item["messages"])
        self.assertEqual(report["supervised_tokens"], len(expected_target))
        self.assertEqual(report["masked_context_tokens"], prefix_length)
        self.assertTrue(report["token_supervision_verified"])
        self.assertEqual(report["evidence_level"], "software_fixture")
        self.assertEqual(report["fixture_records"], 1)
        for field in ("online_rl_ready", "rl_training_ready", "behavior_logprobs_available",
                      "rollout_token_alignment_verified", "training_executed", "model_quality_evaluated"):
            self.assertIs(report[field], False)
        for _, kwargs in tokenizer.calls:
            self.assertIs(kwargs["enable_thinking"], False)
            self.assertIs(kwargs["truncation"], False)
            self.assertIs(kwargs["return_dict"], False)

    def test_prefix_drift_rejects_instead_of_guessing_boundary(self):
        class Drift(Template):
            def apply_chat_template(self, messages, **kwargs):
                ids = super().apply_chat_template(messages, **kwargs)
                return ids if kwargs["add_generation_prompt"] else [999] + ids[1:]
        with self.assertRaises(RepairSFTPreparationError) as caught:
            prepare_repair_sft_rows([sft_record()], Drift(), 4096)
        self.assertEqual(caught.exception.report["prefix_mismatch_records"], 1)
        self.assertFalse(caught.exception.report["token_supervision_verified"])

    def test_overlength_rejects_entire_batch_without_truncating(self):
        first, second = sft_record(), sft_record("second")
        tokenizer = Template()
        short_length = len(tokenizer.apply_chat_template(first["messages"], add_generation_prompt=False))
        second["messages"][-1]["content"] += " many additional tokens"
        with self.assertRaises(RepairSFTPreparationError) as caught:
            prepare_repair_sft_rows([first, second], tokenizer, short_length)
        self.assertEqual(caught.exception.report["input_records"], 2)
        self.assertEqual(caught.exception.report["accepted_records"], 1)
        self.assertEqual(caught.exception.report["overlength_records"], 1)
        self.assertFalse(caught.exception.report["ok"])

    def test_bad_roles_extra_fields_duplicate_episodes_and_splits_are_rejected(self):
        examples = [sft_record(split="dev"), sft_record(split="test"),
                    sft_record(target_turn=0), sft_record(target_turn=True),
                    sft_record(episode_weight=2), sft_record(episode_weight=True)]
        for role in ("tool", "system", "assistant"):
            bad = sft_record()
            bad["messages"][-2]["role"] = role
            examples.append(bad)
        bad = sft_record()
        bad["messages"][-2]["private_result"] = "PRIVATE-MARKER"
        examples.append(bad)
        for item in examples:
            with self.subTest(item=item), self.assertRaises(RepairSFTPreparationError) as caught:
                prepare_repair_sft_rows([item], Template(), 4096)
            self.assertNotIn("PRIVATE-MARKER", str(caught.exception))
        with self.assertRaisesRegex(RepairSFTPreparationError, "duplicate"):
            prepare_repair_sft_rows([sft_record(), sft_record()], Template(), 4096)
        with self.assertRaisesRegex(RepairSFTPreparationError, "cannot be mixed"):
            prepare_repair_sft_rows([sft_record(), sft_record("second", fixture=False)], Template(), 4096)

    def test_empty_zero_target_invalid_tokens_and_private_exception_text(self):
        with self.assertRaises(RepairSFTPreparationError):
            prepare_repair_sft_rows([], Template(), 4096)
        for value in ([], [True], [1, -1], "tokens", {"input_ids": [1, 2]}):
            tokenizer = Template()
            tokenizer.apply_chat_template = lambda *args, **kwargs: value
            with self.subTest(value=value), self.assertRaises(RepairSFTPreparationError):
                prepare_repair_sft_rows([sft_record()], tokenizer, 4096)
        tokenizer = Template()
        tokenizer.apply_chat_template = lambda *args, **kwargs: [1, 2]
        with self.assertRaises(RepairSFTPreparationError) as caught:
            prepare_repair_sft_rows([sft_record()], tokenizer, 4096)
        self.assertEqual(caught.exception.report["zero_target_records"], 1)
        for method in ("get_chat_template", "apply_chat_template"):
            tokenizer = Template()
            setattr(tokenizer, method, lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("PRIVATE-MARKER")))
            with self.assertRaises(RepairSFTPreparationError) as caught:
                prepare_repair_sft_rows([sft_record()], tokenizer, 4096)
            self.assertNotIn("PRIVATE-MARKER", str(caught.exception))
        for length in (True, 1, "100"):
            with self.assertRaises(ValueError):
                prepare_repair_sft_rows([sft_record()], Template(), length)

    @unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("tokenizers"),
                         "optional tokenizer stack is not installed")
    def test_real_transformers_template_retains_only_final_response_tokens(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast

        engine = Tokenizer(WordLevel({"[UNK]": 0, "<s>": 1, "<u>": 2, "<a>": 3,
                                     "<eot>": 4, "wrong": 5, "feedback": 6, "correct": 7}, unk_token="[UNK]"))
        engine.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine, unk_token="[UNK]", eos_token="<eot>")
        tokenizer.chat_template = (
            "{% for m in messages %}{{ {'system':'<s>', 'user':'<u>', 'assistant':'<a>'}[m['role']] }} "
            "{{ m['content'] }} <eot> {% endfor %}{% if add_generation_prompt %}<a> {% endif %}"
        )
        item = sft_record()
        item["messages"][2]["content"] = "wrong"
        item["messages"][3]["content"] = "feedback"
        item["messages"][4]["content"] = "correct"
        rows, report = prepare_repair_sft_rows([item], tokenizer, 1024)
        self.assertEqual([label for label in rows[0]["labels"] if label != -100], [7, 4])
        self.assertIn(5, rows[0]["input_ids"])
        self.assertIn(6, rows[0]["input_ids"])
        self.assertTrue(report["token_supervision_verified"])
        self.assertEqual(report["evidence_level"], "software_fixture")


if __name__ == "__main__":
    unittest.main()
