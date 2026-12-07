"""Source-bound repair SFT admission; sandbox calls are explicit unit doubles."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair import load_repair_run, public_trace, run_fixture_repair
from posttrainlab.repair_data import prepare_repair_bundle
from posttrainlab.repair_sft import export_repair_sft, load_repair_sft, repair_sft_input_files
from posttrainlab.rl_data import prepare_fixture_rl_tasks
from posttrainlab.training_run import _input_changes

from tests.test_repair import RecordedSandbox, ScriptedPolicy


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def seal(value: dict, key: str) -> dict:
    value.pop(key, None)
    value[key] = canonical_sha256(value)
    return value


class RepairSFTAdmissionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        protocol = json.loads((ROOT / "configs/mbpp_code_eval_v1.json").read_text())
        self.tasks = [
            {"task_id": "fixture:add", "description": "Add one to x.",
             "reference": "def add_one(x): return x + 1",
             "test_list": ["assert add_one(1) == 2", "assert add_one(94247) == 94248"]},
            {"task_id": "fixture:double", "description": "Double x.",
             "reference": "def double(x): return x * 2",
             "test_list": ["assert double(1) == 2", "assert double(94247) == 188494"]},
            {"task_id": "fixture:triple", "description": "Triple x.",
             "reference": "def triple(x): return x * 3",
             "test_list": ["assert triple(1) == 3", "assert triple(94247) == 282741"]},
        ]
        prepare_fixture_rl_tasks(self.root / "source", self.tasks, protocol=protocol)
        prepare_repair_bundle(self.root / "source/rl_manifest.json", ROOT / "configs/mbpp_repair_v1.json",
                              self.root / "bundle", allow_fixture=True)
        completions = ["def add_one(x): return x", *(task["reference"] for task in self.tasks)]
        sandbox = RecordedSandbox([
            "assertion_failed", "passed", "passed",  # repaired first task
            "passed", "passed",  # successful second task
            "passed", "assertion_failed",  # public overfit, excluded from SFT
        ])
        self.run_path = self.root / "run/repair_run.json"
        with patch("posttrainlab.repair.DockerSandbox", return_value=sandbox):
            result = run_fixture_repair(self.root / "bundle/repair_manifest.json", self.run_path.parent,
                                        ScriptedPolicy(completions))
        self.assertTrue(result["ok"], result)
        self.export_path = self.root / "export/repair_sft_manifest.json"
        self.manifest = export_repair_sft(self.run_path, self.export_path.parent, allow_fixture=True)
        self.examples_path = self.export_path.parent / "repair_sft_examples.jsonl"
        self.manifest_bytes = self.export_path.read_bytes()
        self.rows_bytes = self.examples_path.read_bytes()

    def load(self, *, allow_fixture=True):
        return load_repair_sft(self.export_path, self.run_path, allow_fixture=allow_fixture)

    def rows(self):
        return [json.loads(line) for line in self.examples_path.read_bytes().split(b"\n") if line]

    def rewrite_export(self, *, rows=None, change=None):
        manifest = json.loads(self.export_path.read_text())
        if rows is not None:
            self.examples_path.write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
            manifest["files"]["repair_sft_examples.jsonl"].update(
                sha256=file_sha256(self.examples_path), records=len(rows))
        if change:
            change(manifest)
        write_json(self.export_path, seal(manifest, "export_id"))

    def rewrite_run(self, change):
        run, episodes = load_repair_run(self.run_path, allow_fixture=True)
        change(run, episodes)
        for episode in episodes:
            seal(episode, "episode_sha256")
        for name, records in (("episodes.jsonl", episodes),
                              ("public_traces.jsonl", [public_trace(row) for row in episodes])):
            path = self.run_path.parent / name
            path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
                            encoding="utf-8")
            run["files"][name]["sha256"] = file_sha256(path)
        write_json(self.run_path, seal(run, "run_id"))
        # Renew all outer hashes to ensure the source semantic checks, rather
        # than a stale export digest, reject the altered controller evidence.
        self.rewrite_export(change=lambda value: value["source"].update(
            run_manifest_sha256=file_sha256(self.run_path), run_id=run["run_id"],
            code_revision=run["code_revision"]))

    def test_complete_source_selection_and_public_history_are_reconstructed(self):
        manifest, rows = self.load()
        self.assertEqual(manifest, self.manifest)
        self.assertEqual([row["task_id"] for row in rows], ["fixture:add", "fixture:double"])
        self.assertEqual([row["target_turn"] for row in rows], [1, 0])
        self.assertEqual(manifest["source_episode_count"], 3)
        self.assertEqual(manifest["excluded_reasons"], {"unsuccessful": 1})
        self.assertEqual(len(rows[0]["messages"]), 5)
        self.assertNotIn("94247", json.dumps(rows))
        self.assertNotIn("host/private-value", json.dumps(rows))
        self.assertTrue(manifest["fixture"])
        self.assertFalse(manifest["training_executed"])

    def test_fixture_opt_in_and_rehashed_evidence_promotion_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "fixture"):
            self.load(allow_fixture=False)
        rows = self.rows()
        for row in rows:
            row.update(fixture=False, source_evidence_level="model_execution")
        self.rewrite_export(rows=rows, change=lambda value: value.update(
            fixture=False, evidence_level="repair_sft_examples"))
        with self.assertRaisesRegex(ValueError, "differ|fixture"):
            self.load()
        with self.assertRaises(ValueError):
            self.load(allow_fixture=False)

    def test_source_fixture_cannot_be_promoted_even_with_fixture_opt_in(self):
        self.rewrite_run(lambda run, rows: run.update(fixture=False))
        with self.assertRaisesRegex(ValueError, "fixture source"):
            self.load()

    def test_rehashed_targets_feedback_weights_and_episode_ids_are_rejected(self):
        changes = [
            lambda rows: rows[0]["messages"][-1].update(content="def add_one(x): return 0"),
            lambda rows: rows[0]["messages"][3].update(content="Private answer leaked here."),
            lambda rows: rows[0].update(episode_weight=2),
            lambda rows: rows[0].update(episode_weight=True),
            lambda rows: rows[0].update(source_episode_sha256="a" * 64),
            lambda rows: rows[0].update(episode_id=rows[1]["episode_id"]),
            lambda rows: rows[0].update(target_turn=True),
            lambda rows: rows[0].update(extra_private_result={"score": 1}),
        ]
        for index, change in enumerate(changes):
            self.export_path.write_bytes(self.manifest_bytes)
            self.examples_path.write_bytes(self.rows_bytes)
            rows = self.rows()
            change(rows)
            self.rewrite_export(rows=rows)
            with self.subTest(case=index), self.assertRaisesRegex(ValueError, "reconstructed"):
                self.load()

    def test_rehashed_row_omission_duplicate_and_reorder_are_rejected(self):
        originals = self.rows()
        for rows in (originals[:1], originals + originals[:1], list(reversed(originals))):
            self.export_path.write_bytes(self.manifest_bytes)
            self.examples_path.write_bytes(self.rows_bytes)
            self.rewrite_export(rows=rows)
            with self.subTest(count=len(rows)), self.assertRaisesRegex(ValueError, "reconstructed"):
                self.load()

    def test_rehashed_selection_counts_flags_and_provenance_are_reconstructed(self):
        changes = [
            lambda value: value.update(source_episode_count=2),
            lambda value: value.update(excluded_reasons={}),
            lambda value: value["selection"][-1].update(selected=True, reason="selected_final_success"),
            lambda value: value.update(training_executed=True),
            lambda value: value.update(token_supervision_verified=True),
            lambda value: value.update(episode_weight=True),
            lambda value: value["source"].update(run_id="a" * 64),
            lambda value: value["source"].update(run_manifest_sha256="b" * 64),
            lambda value: value["source"].update(code_revision="c" * 40),
            lambda value: value.update(unknown_claim="not admitted"),
        ]
        for index, change in enumerate(changes):
            self.export_path.write_bytes(self.manifest_bytes)
            self.rewrite_export(change=change)
            with self.subTest(case=index), self.assertRaisesRegex(ValueError, "reconstructed"):
                self.load()

    def test_unselected_heldout_episode_is_still_checked(self):
        self.rewrite_run(lambda run, rows: rows[-1].update(split="dev"))
        with self.assertRaises(ValueError):
            self.load()

    def test_rehashed_source_feedback_cannot_override_verified_public_results(self):
        self.rewrite_run(lambda run, rows: rows[0]["turns"][0].update(feedback_message="private 94247"))
        with self.assertRaisesRegex(ValueError, "feedback"):
            self.load()

    def test_export_json_and_jsonl_reject_duplicates_and_nonfinite_numbers(self):
        for raw in (
            self.manifest_bytes.replace(b'"ok": true', b'"ok": true, "ok": true', 1),
            self.manifest_bytes.replace(b'"episode_weight": 1', b'"episode_weight": NaN', 1),
        ):
            self.export_path.write_bytes(raw)
            with self.assertRaises(ValueError):
                self.load()
        self.export_path.write_bytes(self.manifest_bytes)
        duplicate = self.rows_bytes.replace(b'"episode_weight": 1',
                                           b'"episode_weight": 1, "episode_weight": 1', 1)
        self.examples_path.write_bytes(duplicate)
        self.rewrite_export(change=lambda value: value["files"]["repair_sft_examples.jsonl"].update(
            sha256=file_sha256(self.examples_path)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load()

    def test_closed_filename_and_typed_file_metadata_reject_path_substitution(self):
        self.rewrite_export(change=lambda value: value["files"].update(
            {"../outside.jsonl": value["files"].pop("repair_sft_examples.jsonl")}))
        with self.assertRaisesRegex(ValueError, "declare only"):
            self.load()
        self.export_path.write_bytes(self.manifest_bytes)
        self.rewrite_export(change=lambda value: value["files"]["repair_sft_examples.jsonl"].update(records=True))
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.load()

    def test_manifest_rows_and_source_directory_symlinks_are_rejected(self):
        for path in (self.export_path, self.examples_path, self.run_path,
                     self.run_path.parent / "bundle/source"):
            backup = path.with_name(path.name + "-real")
            path.rename(backup)
            path.symlink_to(backup, target_is_directory=backup.is_dir())
            try:
                with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "symlink"):
                    self.load()
            finally:
                path.unlink()
                backup.rename(path)

    def test_inventory_binds_every_source_partition_and_survives_original_source_removal(self):
        tracked = repair_sft_input_files(self.export_path, self.run_path)
        expected = {
            self.export_path, self.examples_path, self.run_path,
            *(self.run_path.parent / name for name in ("episodes.jsonl", "public_traces.jsonl")),
            *(self.run_path.parent / "bundle" / name for name in (
                "repair_manifest.json", "public_tasks.jsonl", "final_verifiers.jsonl",
                "source/rl_manifest.json", "source/public_tasks.jsonl", "source/verifiers.jsonl")),
        }
        self.assertEqual(set(tracked), expected)
        self.assertEqual(len(tracked), 11)
        self.assertEqual(_input_changes(tracked), [])
        shutil.rmtree(self.root / "source")
        shutil.rmtree(self.root / "bundle")
        self.assertEqual(self.load()[0], self.manifest)
        private = self.run_path.parent / "bundle/source/verifiers.jsonl"
        private.write_bytes(private.read_bytes() + b"\n")
        self.assertTrue(_input_changes(tracked))
        with self.assertRaises(ValueError):
            repair_sft_input_files(self.export_path, self.run_path)

    def test_changed_input_during_semantic_validation_is_rejected(self):
        def change_after_load(*args, **kwargs):
            result = load_repair_run(*args, **kwargs)
            self.examples_path.write_bytes(self.rows_bytes + b"\n")
            return result

        with patch("posttrainlab.repair_sft._load_repair_run", side_effect=change_after_load):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.load()

    def test_semantically_identical_jsonl_whitespace_remains_byte_bound(self):
        self.examples_path.write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in self.rows()), encoding="utf-8")
        self.rewrite_export(change=lambda value: value["files"]["repair_sft_examples.jsonl"].update(
            sha256=file_sha256(self.examples_path)))
        manifest, rows = self.load()
        self.assertEqual(rows, [json.loads(line) for line in self.rows_bytes.split(b"\n") if line])
        self.assertNotEqual(manifest["export_id"], self.manifest["export_id"])


if __name__ == "__main__":
    unittest.main()
