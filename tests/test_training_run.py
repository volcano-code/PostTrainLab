"""Launcher integrity tests; mocked trainer outputs are never model evidence."""

from __future__ import annotations

import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.training_run import launch_sft


class TrainingRunIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "admitted"
        self.data.mkdir()
        self.output = self.root / "run"
        self.revision = "a" * 40
        self.source = {
            "repository": "google-research/google-research", "path": "mbpp/sanitized-mbpp.json",
            "revision": "b" * 40, "url": "https://example.test/source.json",
            "sha256": "c" * 64, "license": "Apache-2.0",
        }
        files = {}
        for index, split in enumerate(("train", "dev", "test")):
            row = {
                "id": f"task-{index}", "task_family": "python_code", "split": split,
                "prompt": f"Independent sample {index}", "answer": "return 1",
                "source": {"uri": self.source["url"], "revision": self.source["revision"],
                           "license": self.source["license"]},
                "synthetic": False, "fixture": False, "group_id": f"group-{index}",
            }
            path = self.data / f"{split}.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            files[path.name] = {"sha256": file_sha256(path), "records": 1,
                                "split": split, "role": "sft_records"}
        self.manifest = {
            "schema_version": 1, "kind": "dataset_admission", "ok": True,
            "protocol": "mbpp-sanitized-official-splits-dedup-v1", "fixture": False,
            "synthetic": False, "source": self.source,
            "split_counts": {"train": 1, "dev": 1, "test": 1},
            "output_files": files, "data_audit": {"ok": True},
        }
        self.manifest_path = self.data / "admission_manifest.json"
        self._save_manifest()
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps({
            "model": {"id": "owner/model", "revision": "d" * 40, "trust_remote_code": False},
            "allowed_data_licenses": ["Apache-2.0"],
        }), encoding="utf-8")
        self.trainer = Mock(side_effect=self._completed_training)
        self.validator = Mock(return_value=[])
        fake_sft = types.ModuleType("posttrainlab.sft")
        fake_sft.validate_sft_config = self.validator
        fake_sft.run_sft = self.trainer
        self.addCleanup(patch.stopall)
        patch.dict("sys.modules", {"posttrainlab.sft": fake_sft}).start()
        self.checkout = patch("posttrainlab.cli.code_checkout", return_value=(self.revision, False)).start()
        patch("posttrainlab.training_run._environment", return_value={"python": "test", "packages": {}}).start()

    def _save_manifest(self):
        self.manifest.pop("manifest_id", None)
        self.manifest["manifest_id"] = canonical_sha256(self.manifest)
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def _completed_training(self, config, train_path, dev_path, output_dir):
        output_dir.mkdir()
        result = {"status": "completed", "training_executed": True, "global_step": 1,
                  "evidence_level": "unit_test_mock", "model_quality_evaluated": False}
        (output_dir / "sft_result.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    def _launch(self, **kwargs):
        return launch_sft(self.config_path, self.manifest_path, self.output, **kwargs)

    def _rebind_row(self, split, transform):
        path = self.data / f"{split}.jsonl"
        row = json.loads(path.read_text())
        transform(row)
        path.write_text(json.dumps(row) + "\n")
        self.manifest["output_files"][path.name]["sha256"] = file_sha256(path)
        self._save_manifest()

    def test_check_only_never_invokes_trainer_or_opens_test_contents(self):
        (self.data / "test.jsonl").unlink()  # Held-out data need not be mounted for training.
        result = self._launch(check_only=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["status"], "validated")
        self.assertFalse(result["training_executed"])
        self.assertFalse(result["test_contents_opened"])
        self.assertFalse(result["held_out_fingerprint_verified"])
        self.assertEqual(result["identity"]["data"]["test"]["sha256"], self.manifest["output_files"]["test.jsonl"]["sha256"])
        self.trainer.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_actual_invocation_receives_only_train_and_dev_and_persists_identity(self):
        result = self._launch()
        self.assertTrue(result["ok"], result)
        args = self.trainer.call_args.args
        self.assertEqual(args[1:3], (self.data / "train.jsonl", self.data / "dev.jsonl"))
        self.assertNotIn(self.data / "test.jsonl", args)
        self.assertEqual(result["identity"]["code_revision"], self.revision)
        self.assertEqual(result["identity"]["config_sha256"], file_sha256(self.config_path))
        persisted = json.loads((self.output / "training_run.json").read_text())
        self.assertEqual(persisted["run_identity"], result["run_identity"])
        self.assertFalse(persisted["model_quality_evaluated"])

    def test_config_errors_and_dirty_code_stop_before_model_invocation(self):
        self.validator.return_value = ["unsupported model"]
        self.assertFalse(self._launch()["ok"])
        self.validator.return_value = []
        self.checkout.return_value = (self.revision, True)
        self.assertFalse(self._launch()["ok"])
        self.trainer.assert_not_called()

    def test_mutated_train_file_and_manifest_self_hash_are_rejected(self):
        train = self.data / "train.jsonl"
        original = train.read_bytes()
        train.write_bytes(original + b" ")
        self.assertFalse(self._launch()["ok"])
        train.write_bytes(original)
        self.manifest["source"]["license"] = "MIT"
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.assertFalse(self._launch()["ok"])
        self.trainer.assert_not_called()

    def test_config_changed_during_validation_cannot_bind_new_bytes_to_old_values(self):
        def mutate_config(config):
            changed = json.loads(self.config_path.read_text())
            changed["new_value"] = "changed while checking"
            self.config_path.write_text(json.dumps(changed))
            return []
        self.validator.side_effect = mutate_config
        result = self._launch(check_only=True)
        self.assertFalse(result["ok"])
        self.assertTrue(any("input changed" in error for error in result["errors"]))
        self.trainer.assert_not_called()

    def test_admission_path_traversal_and_symlink_escape_are_rejected(self):
        original = copy.deepcopy(self.manifest)
        entry = self.manifest["output_files"].pop("train.jsonl")
        self.manifest["output_files"]["../train.jsonl"] = entry
        self._save_manifest()
        self.assertFalse(self._launch()["ok"])
        self.manifest = original
        outside = self.root / "outside.jsonl"
        outside.write_bytes((self.data / "train.jsonl").read_bytes())
        (self.data / "train.jsonl").unlink()
        (self.data / "train.jsonl").symlink_to(outside)
        self._save_manifest()
        self.assertFalse(self._launch()["ok"])
        self.trainer.assert_not_called()

    def test_rebound_wrong_split_fixture_and_provenance_are_rejected(self):
        for transform in (
            lambda row: row.update(split="test"),
            lambda row: row.update(fixture=True),
            lambda row: row["source"].update(revision="e" * 40),
        ):
            with self.subTest(transform=transform):
                original = (self.data / "train.jsonl").read_bytes()
                self._rebind_row("train", transform)
                self.assertFalse(self._launch()["ok"])
                (self.data / "train.jsonl").write_bytes(original)
        self.trainer.assert_not_called()

    def test_false_or_fixture_admission_and_missing_split_are_rejected(self):
        original = copy.deepcopy(self.manifest)
        for key, value in (("ok", False), ("fixture", True), ("fixture", None)):
            self.manifest = copy.deepcopy(original)
            self.manifest[key] = value
            self._save_manifest()
            self.assertFalse(self._launch()["ok"])
        self.manifest = copy.deepcopy(original)
        self.manifest["output_files"].pop("test.jsonl")
        self._save_manifest()
        self.assertFalse(self._launch()["ok"])

    def test_input_mutation_after_training_invalidates_the_result(self):
        def mutate(config, train, dev, output):
            result = self._completed_training(config, train, dev, output)
            train.write_text(train.read_text() + "\n")
            return result
        self.trainer.side_effect = mutate
        result = self._launch()
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "invalidated")
        self.assertTrue(result["training_executed"])
        self.assertTrue(any("input changed" in error for error in result["errors"]))

    def test_changed_code_revision_after_training_invalidates_result(self):
        self.checkout.side_effect = [(self.revision, False), ("f" * 40, False)]
        result = self._launch()
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "invalidated")

    def test_failure_report_retains_partial_execution_without_claiming_success(self):
        def fail(config, train, dev, output):
            output.mkdir()
            (output / "sft_result.json").write_text(json.dumps({
                "status": "failed", "training_executed": True, "global_step": 1,
            }))
            raise RuntimeError("numerical failure")
        self.trainer.side_effect = fail
        result = self._launch()
        self.assertFalse(result["ok"])
        self.assertTrue(result["training_executed"])
        self.assertEqual(result["status"], "failed")
        self.assertTrue((self.output / "training_run.json").is_file())

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir()
        original = self.output / "keep.txt"
        original.write_text("existing artifact")
        result = self._launch()
        self.assertFalse(result["ok"])
        self.assertEqual(original.read_text(), "existing artifact")
        self.trainer.assert_not_called()

    def test_no_optimizer_step_cannot_be_reported_completed(self):
        def no_step(config, train, dev, output):
            output.mkdir()
            return {"status": "completed", "training_executed": True, "global_step": 0}
        self.trainer.side_effect = no_step
        self.assertFalse(self._launch()["ok"])


if __name__ == "__main__":
    unittest.main()
