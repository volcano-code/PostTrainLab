"""Frozen repair partitions; no candidate/reference code is executed here."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from posttrainlab.code_eval import prepare_eval_bundle
from posttrainlab.ingestion import import_mbpp
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair_data import (
    load_repair_bundle, prepare_repair_bundle, repair_bundle_files,
    validate_repair_protocol,
)
from posttrainlab.rl_data import prepare_fixture_rl_tasks, prepare_rl_tasks


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: dict):
    path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, values: list[dict]):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in values), encoding="utf-8")


def protocol():
    return {"schema_version": 1, "kind": "code_repair_protocol", "max_turns": 3,
            "max_public_tool_calls": 3, "max_new_tokens_per_turn": 512,
            "max_generated_tokens": 1536, "max_prompt_tokens": 4096,
            "max_episode_seconds": 120, "feedback_policy": "public_status_counts_v1",
            "public_test_policy": "first_assertion_v1",
            "final_test_policy": "remaining_assertions_once_after_stop_v1",
            "environment": "full_program_revision_v1"}


def rehash(path: Path, key: str):
    value = json.loads(path.read_text())
    value.pop(key, None)
    value[key] = canonical_sha256(value)
    write_json(path, value)
    return value


class RepairDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.eval_protocol = json.loads((ROOT / "configs/mbpp_code_eval_v1.json").read_text())
        self.protocol_path = self.root / "repair_protocol.json"
        write_json(self.protocol_path, protocol())
        self.tasks = [
            {"task_id": "fixture:add", "description": "Add one to the input integer.",
             "reference": "def add(x):\n    return x + 1\n",
             "test_list": ["assert add(1) == 2", "assert add(20) == 21", "assert add(-1) == 0"]},
            {"task_id": "fixture:double", "description": "Double the input integer.",
             "reference": "def double(x):\n    return 2 * x\n",
             "test_list": ["assert double(1) == 2", "assert double(7) == 14"]},
        ]
        self.source = self.root / "source"
        self.output = self.root / "repair"

    def freeze_source(self):
        return prepare_fixture_rl_tasks(self.source, self.tasks, protocol=self.eval_protocol)

    def prepare(self):
        self.freeze_source()
        return prepare_repair_bundle(self.source / "rl_manifest.json", self.protocol_path,
                                     self.output, allow_fixture=True)

    def manifest_path(self):
        return self.output / "repair_manifest.json"

    def update_output(self, filename: str, rows: list[dict]):
        target = self.output / filename
        write_jsonl(target, rows)
        manifest = json.loads(self.manifest_path().read_text())
        manifest["files"][filename]["sha256"] = file_sha256(target)
        write_json(self.manifest_path(), manifest)
        rehash(self.manifest_path(), "bundle_id")

    def test_complete_partition_and_exact_source_copy(self):
        manifest = self.prepare()
        loaded, public, private = load_repair_bundle(self.manifest_path(), allow_fixture=True)
        self.assertEqual(loaded, manifest)
        self.assertEqual(manifest["task_count"], 2)
        self.assertEqual(manifest["task_ids"], [task["task_id"] for task in self.tasks])
        self.assertEqual(manifest["partition"]["public_assertion_count"], 2)
        self.assertEqual(manifest["partition"]["final_assertion_count"], 3)
        self.assertEqual(manifest["partition"]["final_duplicate_assertions"], 0)
        self.assertTrue(manifest["train_only"])
        self.assertEqual(manifest["evidence_level"], "software_fixture")
        self.assertFalse(manifest["model_quality_evaluated"])
        self.assertFalse(manifest["rl_training_ready"])
        self.assertEqual(manifest["sandbox"], self.eval_protocol["sandbox"])
        for task, row, final in zip(self.tasks, public, private, strict=True):
            self.assertEqual(row["public_tests"], task["test_list"][:1])
            self.assertEqual(final["final_tests"], task["test_list"][1:])
            self.assertNotIn(task["test_list"][-1], json.dumps(row))
            self.assertNotIn(task["reference"], row["prompt"])
            self.assertEqual(row["candidate_names"], final["candidate_names"])
        for name in ("rl_manifest.json", "public_tasks.jsonl", "verifiers.jsonl"):
            self.assertEqual((self.source / name).read_bytes(), (self.output / "source" / name).read_bytes())
        self.assertEqual((self.output / "final_verifiers.jsonl").stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.output / "source/verifiers.jsonl").stat().st_mode & 0o777, 0o600)
        tracked = repair_bundle_files(self.manifest_path(), manifest)
        self.assertEqual(len(tracked), 6)
        shutil.rmtree(self.source)
        self.assertEqual(load_repair_bundle(self.manifest_path(), allow_fixture=True)[0], manifest)

    def test_fixture_requires_explicit_permission_at_both_boundaries(self):
        self.freeze_source()
        with self.assertRaisesRegex(ValueError, "fixture"):
            prepare_repair_bundle(self.source / "rl_manifest.json", self.protocol_path, self.output)
        self.assertFalse(self.output.exists())
        prepare_repair_bundle(self.source / "rl_manifest.json", self.protocol_path, self.output,
                              allow_fixture=True)
        with self.assertRaisesRegex(ValueError, "fixture"):
            load_repair_bundle(self.manifest_path())

    def test_public_loading_never_needs_either_private_file(self):
        manifest = self.prepare()
        (self.output / "source/verifiers.jsonl").unlink()
        (self.output / "final_verifiers.jsonl").unlink()
        loaded, public, private = load_repair_bundle(self.manifest_path(), allow_fixture=True,
                                                    include_private=False)
        self.assertEqual(loaded, manifest)
        self.assertEqual(len(public), 2)
        self.assertIsNone(private)
        with self.assertRaises(OSError):
            load_repair_bundle(self.manifest_path(), allow_fixture=True)

    def test_existing_output_is_never_overwritten(self):
        self.prepare()
        before = self.manifest_path().read_bytes()
        with self.assertRaisesRegex(ValueError, "exists"):
            prepare_repair_bundle(self.source / "rl_manifest.json", self.protocol_path, self.output,
                                  allow_fixture=True)
        self.assertEqual(self.manifest_path().read_bytes(), before)

    def test_one_bad_task_rejects_complete_source_without_partial_output(self):
        for tests in (["assert add(1) == 2"], ["assert add(1) == 2", "assert add(1) == 2"]):
            with self.subTest(tests=tests):
                if self.source.exists():
                    shutil.rmtree(self.source)
                self.tasks[0]["test_list"] = tests
                self.freeze_source()
                with self.assertRaisesRegex(ValueError, "at least two|duplicate"):
                    prepare_repair_bundle(self.source / "rl_manifest.json", self.protocol_path,
                                          self.output, allow_fixture=True)
                self.assertFalse(self.output.exists())

    def test_full_loader_rejects_rehashed_public_private_swap(self):
        self.prepare()
        _, public, private = load_repair_bundle(self.manifest_path(), allow_fixture=True)
        public[0]["public_tests"], private[0]["final_tests"] = private[0]["final_tests"][:1], public[0]["public_tests"] + private[0]["final_tests"][1:]
        identity = dict(public[0])
        identity.pop("task_sha256")
        public[0]["task_sha256"] = canonical_sha256(identity)
        self.update_output("public_tasks.jsonl", public)
        self.update_output("final_verifiers.jsonl", private)
        with self.assertRaisesRegex(ValueError, "partition differs"):
            load_repair_bundle(self.manifest_path(), allow_fixture=True)

    def test_duplicate_terminal_assertions_are_retained_and_counted(self):
        self.tasks[0]["test_list"].append(self.tasks[0]["test_list"][-1])
        manifest = self.prepare()
        _, public, private = load_repair_bundle(self.manifest_path(), allow_fixture=True)
        self.assertEqual(manifest["task_count"], 2)
        self.assertEqual(manifest["partition"]["final_duplicate_assertions"], 1)
        self.assertEqual(manifest["partition"]["final_assertion_count"], 4)
        self.assertEqual(private[0]["final_tests"], self.tasks[0]["test_list"][1:])
        self.assertEqual(public[0]["public_tests"], self.tasks[0]["test_list"][:1])

    def test_full_loader_rejects_rehashed_final_test_replacement(self):
        self.prepare()
        _, _, private = load_repair_bundle(self.manifest_path(), allow_fixture=True)
        private[0]["final_tests"] = ["assert add(1) == 2", "assert add(2) == 3"]
        self.update_output("final_verifiers.jsonl", private)
        with self.assertRaisesRegex(ValueError, "partition differs"):
            load_repair_bundle(self.manifest_path(), allow_fixture=True)

    def test_full_coverage_cannot_be_reduced_with_new_hashes(self):
        self.prepare()
        _, public, private = load_repair_bundle(self.manifest_path(), allow_fixture=True)
        self.update_output("public_tasks.jsonl", public[:1])
        self.update_output("final_verifiers.jsonl", private[:1])
        manifest = json.loads(self.manifest_path().read_text())
        manifest.update(task_count=1, task_ids=manifest["task_ids"][:1])
        for info in manifest["files"].values():
            info["records"] = 1
        manifest["partition"].update(public_assertion_count=1, final_assertion_count=2)
        write_json(self.manifest_path(), manifest)
        rehash(self.manifest_path(), "bundle_id")
        with self.assertRaisesRegex(ValueError, "entire frozen"):
            load_repair_bundle(self.manifest_path(), allow_fixture=True)

    def test_public_prompt_injection_cannot_be_relabelled_as_source_prompt(self):
        self.prepare()
        _, public, _ = load_repair_bundle(self.manifest_path(), allow_fixture=True)
        public[0]["prompt"] += "\nFinal test: assert add(20) == 21"
        identity = dict(public[0])
        identity.pop("task_sha256")
        public[0]["task_sha256"] = canonical_sha256(identity)
        self.update_output("public_tasks.jsonl", public)
        with self.assertRaisesRegex(ValueError, "source interface"):
            load_repair_bundle(self.manifest_path(), allow_fixture=True, include_private=False)

    def test_source_private_change_is_detected_without_output(self):
        self.freeze_source()
        target = self.source / "verifiers.jsonl"
        target.write_bytes(target.read_bytes() + b"{}\n")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            prepare_repair_bundle(self.source / "rl_manifest.json", self.protocol_path,
                                  self.output, allow_fixture=True)
        self.assertFalse(self.output.exists())

    def test_binding_catches_input_change_after_validation(self):
        manifest = self.prepare()
        target = self.output / "source/verifiers.jsonl"
        target.write_bytes(target.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            repair_bundle_files(self.manifest_path(), manifest)

    def test_source_path_cannot_escape_even_with_new_manifest_hash(self):
        self.prepare()
        manifest = json.loads(self.manifest_path().read_text())
        manifest["source_bundle"]["path"] = "../source/rl_manifest.json"
        write_json(self.manifest_path(), manifest)
        rehash(self.manifest_path(), "bundle_id")
        with self.assertRaisesRegex(ValueError, "source manifest"):
            load_repair_bundle(self.manifest_path(), allow_fixture=True)

    def test_same_directory_symlinks_cannot_change_snapshot_copy_paths(self):
        self.prepare()
        public = self.output / "public_tasks.jsonl"
        alternate = self.output / "alias.jsonl"
        public.rename(alternate)
        public.symlink_to(alternate.name)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            load_repair_bundle(self.manifest_path(), allow_fixture=True)

    def test_protocol_strictness_and_boolean_budget_rejection(self):
        self.assertEqual(validate_repair_protocol(protocol()), [])
        variants = []
        for key in ("max_turns", "max_public_tool_calls", "max_new_tokens_per_turn", "max_generated_tokens", "max_prompt_tokens", "max_episode_seconds"):
            for value in (True, 0, -1, float("inf")):
                item = protocol()
                item[key] = value
                variants.append(item)
        item = protocol()
        item["private_feedback"] = True
        variants.append(item)
        item = protocol()
        item["feedback_policy"] = "all_tests_and_traceback"
        variants.append(item)
        for value in variants:
            with self.subTest(value=value):
                self.assertTrue(validate_repair_protocol(value))

    def test_duplicate_json_keys_rejected(self):
        self.prepare()
        raw = self.manifest_path().read_text()
        self.manifest_path().write_text(raw.replace('"ok": true', '"ok": true, "ok": false'))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_repair_bundle(self.manifest_path(), allow_fixture=True)

    def test_strict_manifest_rejects_rehashed_false_claims(self):
        self.prepare()
        original = json.loads(self.manifest_path().read_text())
        for changes in ({"rl_training_ready": True}, {"model_quality_evaluated": True},
                        {"fixture": False}, {"split": "test"}, {"unknown": 1},
                        {"evidence_level": "admitted_train_data"}):
            with self.subTest(changes=changes):
                value = copy.deepcopy(original)
                value.update(changes)
                write_json(self.manifest_path(), value)
                rehash(self.manifest_path(), "bundle_id")
                with self.assertRaises(ValueError):
                    load_repair_bundle(self.manifest_path(), allow_fixture=True)
        write_json(self.manifest_path(), original)

    def test_official_train_dev_test_identity_remains_separate(self):
        # Synthetic admission is only a unit fixture; its source IDs exercise
        # the production admission/partition path without downloading MBPP.
        source_config = json.loads((ROOT / "configs/datasets/mbpp_sanitized.json").read_text())
        rows = [{"task_id": i, "prompt": f"Compute an offset for task {i}.",
                 "code": f"def solve_{i}(x):\n    return x + {i}\n",
                 "test_list": [f"assert solve_{i}(1) == {i + 1}", f"assert solve_{i}(2) == {i + 2}"],
                 "test_imports": [], "source_file": "software-unit-source"}
                for i in (11, 511, 601, 602)]
        raw = self.root / "raw.json"
        raw.write_text(json.dumps(rows), encoding="utf-8")
        source_config.update(sha256=file_sha256(raw), expected_records=4,
                             expected_split_counts={"train": 2, "dev": 1, "test": 1, "prompt": 0})
        admission_dir = self.root / "admitted"
        admitted = import_mbpp(raw, admission_dir, source_config)
        self.assertTrue(admitted["ok"], admitted)
        eval_path = self.root / "eval_protocol.json"
        write_json(eval_path, self.eval_protocol)
        for split, expected in (("train", ["mbpp:601", "mbpp:602"]), ("dev", ["mbpp:511"]), ("test", ["mbpp:11"])):
            with self.subTest(split=split):
                original_dir = self.root / ("original_" + split)
                if split == "train":
                    result = prepare_rl_tasks(admission_dir / "admission_manifest.json", eval_path, original_dir)
                    original_manifest = original_dir / "rl_manifest.json"
                else:
                    result = prepare_eval_bundle(admission_dir / "admission_manifest.json", eval_path, original_dir, split=split)
                    original_manifest = original_dir / "bundle_manifest.json"
                self.assertTrue(result["ok"], result)
                output = self.root / ("repair_" + split)
                manifest = prepare_repair_bundle(original_manifest, self.protocol_path, output)
                loaded, public, private = load_repair_bundle(output / "repair_manifest.json")
                self.assertEqual(manifest, loaded)
                self.assertEqual(manifest["task_ids"], expected)
                self.assertEqual(manifest["split"], split)
                self.assertEqual(manifest["train_only"], split == "train")
                self.assertEqual(manifest["dev_content_consumed"], split == "dev")
                self.assertEqual(manifest["test_content_consumed"], split == "test")
                self.assertFalse(manifest["fixture"])
                self.assertEqual([row["task_id"] for row in public], expected)
                self.assertEqual([row["task_id"] for row in private], expected)


if __name__ == "__main__":
    unittest.main()
