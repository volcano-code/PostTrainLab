"""Dependency-free admission/masking tests; real torch training is a separate smoke."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.sft import (
    SFTPreparationError, _admit_inputs, prepare_sft_rows, run_sft, validate_sft_config,
)


def config() -> dict:
    return {
        "schema_version": 1,
        "model": {"id": "Qwen/Qwen3.5-2B", "revision": "a" * 40, "trust_remote_code": False},
        "sft": {
            "max_length": 32, "max_steps": 2, "batch_size": 1,
            "gradient_accumulation_steps": 1, "learning_rate": 0.001,
            "seed": 17, "device": "cpu", "dtype": "float32",
            "lora": {"enabled": True, "r": 4, "alpha": 8, "dropout": 0.0,
                     "target_modules": ["q_proj", "v_proj"]},
        },
        "allowed_data_licenses": ["Apache-2.0"],
    }


def record(split: str, **changes) -> dict:
    result = {
        "id": f"{split}-id", "task_family": "math", "split": split,
        "prompt": f"{split} question", "answer": "answer", "synthetic": False,
        "source": {"uri": "https://example.org/data", "revision": "source-v1", "license": "Apache-2.0"},
    }
    result.update(changes)
    return result


class Template:
    """Explicit token fixture, not a replacement for the real tokenizer smoke."""

    def __init__(self, prompt=None, full=None):
        self.prompt = [1, 7, 9] if prompt is None else prompt
        self.full = [1, 7, 9, 13, 2] if full is None else full
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.prompt if kwargs["add_generation_prompt"] else self.full


class SFTPreparationTests(unittest.TestCase):
    def test_response_only_labels_keep_turn_terminator(self):
        tokenizer = Template()
        rows, report = prepare_sft_rows([record("train")], tokenizer, 8)
        self.assertEqual(rows, [{
            "input_ids": [1, 7, 9, 13, 2], "attention_mask": [1] * 5,
            "labels": [-100, -100, -100, 13, 2],
        }])
        self.assertEqual(report["supervised_tokens"], 2)
        self.assertEqual(report["accepted_records"], 1)
        for _, kwargs in tokenizer.calls:
            self.assertIs(kwargs["enable_thinking"], False)
            self.assertIs(kwargs["truncation"], False)
            self.assertIs(kwargs["return_dict"], False)
        self.assertEqual(tokenizer.calls[0][0], [{"role": "user", "content": "train question"}])

    def test_prefix_mismatch_is_rejected_instead_of_guessing_mask(self):
        with self.assertRaises(SFTPreparationError) as caught:
            prepare_sft_rows([record("train")], Template(full=[1, 7, 8, 13, 2]), 8)
        self.assertEqual(caught.exception.report["prefix_mismatch_records"], 1)
        self.assertIn("exact token prefix", str(caught.exception))

    def test_overlength_rejects_whole_dataset_without_truncation(self):
        with self.assertRaises(SFTPreparationError) as caught:
            prepare_sft_rows([record("train"), record("train", id="second")], Template(), 4)
        report = caught.exception.report
        self.assertEqual(report["input_records"], 2)
        self.assertEqual(report["overlength_records"], 2)
        self.assertEqual(report["max_observed_length"], 5)
        self.assertEqual(report["accepted_records"], 0)

    def test_zero_response_tokens_and_empty_corpus_rejected(self):
        with self.assertRaises(SFTPreparationError) as caught:
            prepare_sft_rows([record("train")], Template(full=[1, 7, 9]), 8)
        self.assertEqual(caught.exception.report["zero_target_records"], 1)
        with self.assertRaises(SFTPreparationError):
            prepare_sft_rows([], Template(), 8)

    def test_bad_tokenizer_result_and_no_prompt_text_in_error(self):
        for value in ([], [1, -1], [True], "tokens", {"input_ids": [1, 2]}):
            with self.subTest(value=value), self.assertRaises(SFTPreparationError):
                prepare_sft_rows([record("train")], Template(full=value), 8)
        private = "PRIVATE-DATA-MARKER"
        with self.assertRaises(SFTPreparationError) as caught:
            prepare_sft_rows([record("train", prompt=private)], Template(full=[8, 9]), 8)
        self.assertNotIn(private, str(caught.exception))

    def test_tokenizer_error_text_is_not_exposed(self):
        tokenizer = Template()
        tokenizer.apply_chat_template = lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("PRIVATE"))
        with self.assertRaises(SFTPreparationError) as caught:
            prepare_sft_rows([record("train")], tokenizer, 8)
        self.assertNotIn("PRIVATE", str(caught.exception))

    def test_invalid_record_types_and_length(self):
        for item in (None, {}, record("train", answer=""), record("train", prompt=3)):
            with self.subTest(item=item), self.assertRaises(SFTPreparationError):
                prepare_sft_rows([item], Template(), 8)
        for length in (True, 1, 0, "8"):
            with self.subTest(length=length), self.assertRaises(ValueError):
                prepare_sft_rows([record("train")], Template(), length)


class SFTAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train = self.write("train", record("train"))
        self.dev = self.write("dev", record("dev"))
        self.output = self.root / "output"

    def write(self, name, *records):
        path = self.root / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        return path

    def train_attempt(self, **kwargs):
        return run_sft(config(), self.train, self.dev, self.output, **kwargs)

    def test_unicode_line_separators_inside_json_strings_remain_one_record(self):
        value = record("train", prompt="Unicode line\u2028separator\u2029within a prompt")
        self.write("train", value)
        partitions, audit = _admit_inputs(self.train, self.dev, {"Apache-2.0"}, "real_data_sft")
        self.assertTrue(audit["ok"])
        self.assertEqual(partitions["train"], [value])

    def test_schema_and_training_types_are_strict(self):
        self.assertEqual(validate_sft_config(config()), [])
        for field, value in (("max_steps", True), ("max_length", 1), ("seed", -1),
                             ("learning_rate", float("nan")), ("device", "auto"),
                             ("learning_rate", 10 ** 1000),
                             ("dtype", "float16"), ("batch_size", 0)):
            with self.subTest(field=field):
                bad = config()
                bad["sft"][field] = value
                self.assertTrue(validate_sft_config(bad))
        bad = config()
        bad["sft"]["lora"]["dropout"] = 10 ** 1000
        self.assertTrue(validate_sft_config(bad))
        for value in (None, [], "config"):
            self.assertTrue(validate_sft_config(value))

    def test_immutable_revision_and_remote_code_policy(self):
        for field, value in (("revision", "main"), ("revision", "a" * 39),
                             ("trust_remote_code", True), ("id", "/tmp/model")):
            bad = config()
            bad["model"][field] = value
            self.assertTrue(validate_sft_config(bad))
        bad = config()
        bad["sft"]["lora"]["target_modules"] = ["q_proj", "q_proj"]
        self.assertTrue(validate_sft_config(bad))

    def test_injection_and_unknown_evidence_cannot_claim_real_model(self):
        for kwargs in ({"model": object(), "tokenizer": object()},
                       {"model": object(), "evidence_level": "software_fixture"},
                       {"evidence_level": "model_quality"},
                       {"fixture_base_path": self.root}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.train_attempt(**kwargs)
        self.assertFalse(self.output.exists())

    def test_test_partition_cannot_be_read_as_dev(self):
        self.write("dev", record("test"))
        with self.assertRaisesRegex(ValueError, "split=dev"):
            self.train_attempt()
        self.assertFalse(self.output.exists())

    def test_cross_split_prompt_leakage_rejected_before_optional_imports(self):
        self.write("dev", record("dev", prompt="TRAIN question"))
        with self.assertRaisesRegex(ValueError, "cross-split prompt leakage"):
            self.train_attempt()

    def test_fixture_and_verifier_fields_rejected_in_production(self):
        for fields in ({"fixture": True}, {"verifier": {"tests": []}},
                       {"test_list": ["assert x"]}, {"test_imports": ["import os"]}):
            self.write("train", record("train", **fields))
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.train_attempt()

    def test_wrong_license_and_duplicate_files_rejected(self):
        item = record("train")
        item["source"]["license"] = "UNKNOWN"
        self.write("train", item)
        with self.assertRaisesRegex(ValueError, "source.license"):
            self.train_attempt()
        with self.assertRaisesRegex(ValueError, "different files"):
            run_sft(config(), self.dev, self.dev, self.output)

    def test_existing_directory_is_never_clobbered(self):
        self.output.mkdir()
        marker = self.output / "existing.txt"
        marker.write_text("preserve", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.train_attempt()
        self.assertEqual(marker.read_text(), "preserve")

    def test_training_setup_failure_leaves_atomic_failed_record(self):
        original = copy.deepcopy(config())
        with patch("posttrainlab.sft._environment_versions", side_effect=RuntimeError("missing stack")):
            with self.assertRaisesRegex(RuntimeError, "missing stack"):
                run_sft(original, self.train, self.dev, self.output)
        report = json.loads((self.output / "sft_result.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["training_executed"])
        self.assertFalse(report["model_quality_evaluated"])
        self.assertEqual(report["admitted_ids"], {"train": ["train-id"], "dev": ["dev-id"]})
        self.assertEqual(report["consumed_ids"], {"train": [], "dev": []})
        self.assertEqual(report["cost"]["forwards"]["train"]["examples"], 0)
        self.assertFalse((self.output / "sft_result.json.tmp").exists())
        self.assertEqual(original, config())


if __name__ == "__main__":
    unittest.main()
