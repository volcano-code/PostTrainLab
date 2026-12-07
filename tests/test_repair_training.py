"""Repair training lineage admission; no model or candidate code is executed.

The locally generated MBPP-shaped source is a unit-test input, not benchmark
evidence. Every repair run remains an explicit scripted software fixture.
"""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.ingestion import import_mbpp
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair import run_fixture_repair
from posttrainlab.repair_data import prepare_repair_bundle
from posttrainlab.repair_sft import export_repair_sft
from posttrainlab.repair_training import (
    DEV_OBJECTIVE, VARIANT, freeze_repair_training_inputs, inspect_repair_training_inputs,
    launch_repair_sft, validate_repair_training_lineage,
)
from posttrainlab.rl_data import load_rl_bundle, prepare_fixture_rl_tasks, prepare_rl_tasks

from tests.test_repair import RecordedSandbox, ScriptedPolicy


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line]


def seal(value: dict, field: str) -> dict:
    value.pop(field, None)
    value[field] = canonical_sha256(value)
    return value


def fixture_record(identity: str, split: str, prompt: str, answer: str) -> dict:
    return {
        "id": identity, "task_family": "python_code", "split": split,
        "prompt": prompt, "answer": answer, "synthetic": True, "fixture": True,
        "source": {"uri": "fixture://posttrainlab/repair-training-unit", "revision": "v1", "license": "Apache-2.0"},
    }


def make_fixture_run(parent: Path, source_manifest: Path, references: list[str]) -> tuple[Path, Path]:
    prepare_repair_bundle(source_manifest, ROOT / "configs/mbpp_repair_v1.json",
                          parent / "bundle", allow_fixture=True)
    outcomes = ["runtime_error", "passed", "passed"] + ["passed", "passed"] * (len(references) - 1)
    policy = ScriptedPolicy(["raise ValueError('unit fixture first attempt')", *references])
    with patch("posttrainlab.repair.DockerSandbox", return_value=RecordedSandbox(outcomes)):
        result = run_fixture_repair(parent / "bundle/repair_manifest.json", parent / "run", policy)
    if not result["ok"]:
        raise AssertionError(result)
    run_path = parent / "run/repair_run.json"
    export_repair_sft(run_path, parent / "export", allow_fixture=True)
    return parent / "export/repair_sft_manifest.json", run_path


def descriptor(rows: list[dict], partitions: dict, lineage: dict, licenses: set[str]) -> dict:
    """Only the fields consumed by the lineage validator; never training proof."""
    admitted = {"train": [row["episode_id"] for row in rows],
                "dev": [row["id"] for row in partitions["dev"]]}
    return {
        "sft_variant": VARIANT, "train_objective": VARIANT, "dev_objective": DEV_OBJECTIVE,
        "config": {"sft_variant": VARIANT, "allowed_data_licenses": sorted(licenses)},
        "evidence_level": "software_fixture", "training_executed": False,
        "repair_sft": lineage, "admitted_ids": admitted,
        "admitted_task_ids": {split: [row["id"] for row in values] for split, values in partitions.items()},
        "consumed_ids": copy.deepcopy(admitted),
        "cost": {"example_exposures": {split: {identity: 1 for identity in ids}
                                       for split, ids in admitted.items()}},
    }


class RepairTrainingFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = self.root / "original"
        self.inputs.mkdir()
        self.licenses = {"Apache-2.0"}
        self.tasks = [
            {"task_id": "fixture:add", "description": "Add one to x.",
             "reference": "def add_one(x): return x + 1",
             "test_list": ["assert add_one(1) == 2", "assert add_one(94247) == 94248"]},
            {"task_id": "fixture:double", "description": "Double x.",
             "reference": "def double(x): return x * 2",
             "test_list": ["assert double(1) == 2", "assert double(94247) == 188494"]},
        ]
        prepare_fixture_rl_tasks(self.inputs / "source", self.tasks,
                                 protocol=json.loads((ROOT / "configs/mbpp_code_eval_v1.json").read_text()))
        self.train_path, self.dev_path = self.inputs / "train.jsonl", self.inputs / "dev.jsonl"
        write_jsonl(self.train_path, [fixture_record(task["task_id"], "train", task["description"], task["reference"])
                                     for task in self.tasks])
        write_jsonl(self.dev_path, [fixture_record("fixture:dev", "dev", "Square x.", "def square(x): return x*x")])
        self.export_path, self.run_path = make_fixture_run(
            self.inputs / "repair", self.inputs / "source/rl_manifest.json",
            [task["reference"] for task in self.tasks],
        )

    def inspect(self, **kwargs):
        options = {"allowed_licenses": self.licenses, "evidence_level": "software_fixture"}
        options.update(kwargs)
        return inspect_repair_training_inputs(self.export_path, self.run_path, self.train_path, self.dev_path, **options)

    def freeze(self):
        rows, partitions, audit, lineage, plan = self.inspect()
        destination = self.root / "saved"
        destination.mkdir()
        freeze_repair_training_inputs(destination, plan)
        return destination, descriptor(rows, partitions, lineage, self.licenses), plan

    def test_snapshot_is_portable_and_reconstructs_without_original_files(self):
        destination, trained, plan = self.freeze()
        self.assertEqual(len(plan), 13)
        self.assertNotIn(str(self.inputs), json.dumps(trained["repair_sft"]))
        shutil.rmtree(self.inputs)
        moved = self.root / "relocated"
        destination.rename(moved)
        rows, tracked = validate_repair_training_lineage(moved, trained)
        self.assertEqual([row["task_id"] for row in rows], [task["task_id"] for task in self.tasks])
        self.assertEqual(len(tracked), 13)
        self.assertTrue(all(path.is_relative_to(moved) for path in tracked))
        self.assertTrue(all(path.stat().st_mode & 0o777 == 0o600 for path in tracked))

    def test_original_train_must_match_full_task_set_and_order(self):
        original = read_jsonl(self.train_path)
        for rows in (original[:1], list(reversed(original)), original + [
            fixture_record("fixture:extra", "train", "Negate the integer.", "def negate(x): return -x"),
        ]):
            write_jsonl(self.train_path, rows)
            with self.subTest(ids=[row["id"] for row in rows]), self.assertRaisesRegex(ValueError, "exact original train"):
                self.inspect()

    def test_train_dev_overlap_and_alias_are_rejected(self):
        rows = read_jsonl(self.dev_path)
        rows[0]["id"] = self.tasks[0]["task_id"]
        write_jsonl(self.dev_path, rows)
        with self.assertRaises(ValueError):
            self.inspect()
        with self.assertRaisesRegex(ValueError, "different files"):
            inspect_repair_training_inputs(self.export_path, self.run_path, self.train_path, self.train_path,
                                           allowed_licenses=self.licenses, evidence_level="software_fixture")

    def test_snapshot_cannot_rebind_dev_bytes_after_the_trainer_rows_were_parsed(self):
        from posttrainlab.sft import _admit_inputs

        def change_after_parse(*args, **kwargs):
            result = _admit_inputs(*args, **kwargs)
            dev = read_jsonl(self.dev_path)
            dev[0]["answer"] += "\n# bytes changed after parsed row admission"
            write_jsonl(self.dev_path, dev)
            return result

        with patch("posttrainlab.sft._admit_inputs", side_effect=change_after_parse):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.inspect()

    def test_fixture_never_enters_production_training(self):
        with self.assertRaisesRegex(ValueError, "fixture"):
            self.inspect(evidence_level="real_data_sft")
        destination, trained, _ = self.freeze()
        trained["evidence_level"] = "real_data_sft"
        with self.assertRaisesRegex(ValueError, "fixture"):
            validate_repair_training_lineage(destination, trained)

    def test_snapshot_missing_extra_or_symlink_entries_are_rejected(self):
        destination, trained, _ = self.freeze()
        path = destination / trained["repair_sft"]["dev_file"]
        payload = path.read_bytes()
        path.unlink()
        with self.assertRaises(ValueError):
            validate_repair_training_lineage(destination, trained)
        path.write_bytes(payload)
        extra = destination / "repair_inputs/untracked.json"
        extra.write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "inventory"):
            validate_repair_training_lineage(destination, trained)
        extra.unlink()
        outside = self.root / "same-bytes.jsonl"
        outside.write_bytes(payload)
        path.unlink()
        path.symlink_to(outside)
        with self.assertRaises(ValueError):
            validate_repair_training_lineage(destination, trained)

    def test_lineage_uses_strict_json_types_and_verified_self_identity(self):
        destination, trained, _ = self.freeze()
        original = copy.deepcopy(trained)
        for field, value in (("episode_weight", True), ("source_episode_count", 2.0),
                             ("lineage_sha256", "a" * 64)):
            altered = copy.deepcopy(original)
            altered["repair_sft"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "lineage"):
                validate_repair_training_lineage(destination, altered)

    def test_consumption_and_launch_identity_cannot_claim_other_rows_or_sources(self):
        destination, trained, _ = self.freeze()
        lineage = trained["repair_sft"]
        launch = {"sft_variant": VARIANT, "repair_sft": copy.deepcopy(lineage),
                  "data": copy.deepcopy(lineage["admitted_data"]),
                  "admission_id": lineage["admission_id"], "admission_sha256": lineage["admission_sha256"]}
        validate_repair_training_lineage(destination, trained, launch)
        launch["repair_sft"]["episode_weight"] = True
        with self.assertRaisesRegex(ValueError, "launch identity"):
            validate_repair_training_lineage(destination, trained, launch)
        for change in (
            lambda value: value["consumed_ids"]["train"].append("not-an-admitted-episode"),
            lambda value: value["cost"]["example_exposures"]["dev"].update({"fixture:dev": True}),
            lambda value: value["admitted_task_ids"]["dev"].append("mbpp:11"),
        ):
            altered = copy.deepcopy(trained)
            change(altered)
            with self.assertRaisesRegex(ValueError, "admitted|exposures"):
                validate_repair_training_lineage(destination, altered)

    def test_freezing_does_not_overwrite_existing_snapshot_and_binds_copied_bytes(self):
        destination, trained, plan = self.freeze()
        before = {path: path.read_bytes() for path in destination.rglob("*") if path.is_file()}
        with self.assertRaises(FileExistsError):
            freeze_repair_training_inputs(destination, plan)
        self.assertEqual(before, {path: path.read_bytes() for path in destination.rglob("*") if path.is_file()})
        self.train_path.write_bytes(self.train_path.read_bytes() + b"\n")
        second = self.root / "changed-source-snapshot"
        second.mkdir()
        with self.assertRaisesRegex(ValueError, "changed"):
            freeze_repair_training_inputs(second, plan)


class RepairTrainingAdmissionBindingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = self.root / "original"
        self.inputs.mkdir()
        self.licenses = {"CC-BY-4.0"}
        self.raw_rows = [{
            "task_id": identity, "prompt": f"Return x plus the value {identity}.",
            "code": f"def solve_{identity}(x): return x + {identity}",
            "test_list": [f"assert solve_{identity}(1) == {identity + 1}",
                          f"assert solve_{identity}(2) == {identity + 2}"],
            "test_imports": [], "source_file": "software-unit-source",
        } for identity in (11, 511, 601, 602, 603)]
        raw_path = self.inputs / "raw.json"
        write_json(raw_path, self.raw_rows)
        source = json.loads((ROOT / "configs/datasets/mbpp_sanitized.json").read_text())
        source.update(sha256=file_sha256(raw_path), expected_records=5,
                      expected_split_counts={"train": 3, "dev": 1, "test": 1, "prompt": 0})
        admitted = self.inputs / "admitted"
        imported = import_mbpp(raw_path, admitted, source)
        self.assertTrue(imported["ok"], imported)
        self.admission_path = admitted / "admission_manifest.json"
        self.train_path, self.dev_path = admitted / "train.jsonl", admitted / "dev.jsonl"
        self.source_path = self.inputs / "rl/rl_manifest.json"
        prepared = prepare_rl_tasks(self.admission_path, ROOT / "configs/mbpp_code_eval_v1.json", self.source_path.parent)
        self.assertTrue(prepared["ok"], prepared)
        self.references = [row["code"] for row in self.raw_rows if row["task_id"] >= 601]
        self.export_path, self.run_path = make_fixture_run(self.inputs / "repair", self.source_path, self.references)

    def inspect(self, **kwargs):
        options = {"allowed_licenses": self.licenses, "evidence_level": "software_fixture",
                   "admission_path": self.admission_path}
        options.update(kwargs)
        return inspect_repair_training_inputs(self.export_path, self.run_path, self.train_path, self.dev_path, **options)

    def test_admission_snapshot_reloads_without_test_or_dev_test_verifier_files(self):
        for name in ("test.jsonl", "verifiers/dev.jsonl", "verifiers/test.jsonl"):
            (self.admission_path.parent / name).unlink()
        rows, partitions, audit, lineage, plan = self.inspect()
        self.assertEqual(len(plan), 15)
        self.assertEqual(set(lineage["admitted_data"]), {"train", "dev", "test"})
        self.assertTrue(lineage["dev_contents_opened"])
        for flag in ("test_contents_opened", "dev_verifiers_opened", "test_verifiers_opened"):
            self.assertFalse(lineage[flag])
        self.assertTrue(audit["ok"])
        destination = self.root / "saved"
        destination.mkdir()
        freeze_repair_training_inputs(destination, plan)
        trained = descriptor(rows, partitions, lineage, self.licenses)
        shutil.rmtree(self.inputs)
        moved = self.root / "relocated"
        destination.rename(moved)
        reloaded, tracked = validate_repair_training_lineage(moved, trained)
        self.assertEqual(reloaded, rows)
        self.assertEqual(len(tracked), 15)
        self.assertFalse((moved / "repair_inputs/admission/test.jsonl").exists())
        self.assertFalse((moved / "repair_inputs/admission/verifiers/dev.jsonl").exists())
        self.assertFalse((moved / "repair_inputs/admission/verifiers/test.jsonl").exists())

    def test_original_admission_and_changed_train_bytes_cannot_be_rebound_alone(self):
        original = self.admission_path.read_bytes()
        admission = json.loads(original)
        admission["unit_changed_claim"] = True
        write_json(self.admission_path, seal(admission, "manifest_id"))
        with self.assertRaisesRegex(ValueError, "admitted train source"):
            self.inspect()
        self.admission_path.write_bytes(original)
        rows = read_jsonl(self.train_path)
        rows[0]["prompt"] += " New requirement absent from the frozen repair source."
        write_jsonl(self.train_path, rows)
        admission = json.loads(original)
        admission["output_files"]["train.jsonl"]["sha256"] = file_sha256(self.train_path)
        write_json(self.admission_path, seal(admission, "manifest_id"))
        with self.assertRaisesRegex(ValueError, "admitted train source"):
            self.inspect()

    def test_rehashed_frozen_source_prompt_and_private_verifier_need_fresh_reconstruction(self):
        source_manifest_bytes = self.source_path.read_bytes()
        original_public = (self.source_path.parent / "public_tasks.jsonl").read_bytes()
        original_private = (self.source_path.parent / "verifiers.jsonl").read_bytes()
        for index, filename in enumerate(("public_tasks.jsonl", "verifiers.jsonl")):
            self.source_path.write_bytes(source_manifest_bytes)
            (self.source_path.parent / "public_tasks.jsonl").write_bytes(original_public)
            (self.source_path.parent / "verifiers.jsonl").write_bytes(original_private)
            target = self.source_path.parent / filename
            rows = read_jsonl(target)
            if filename == "public_tasks.jsonl":
                rows[0]["prompt"] = "Altered requirement not present in the original admission. " + rows[0]["prompt"]
                seal(rows[0], "task_sha256")
            else:
                rows[0]["test_list"][-1] = "assert solve_601(3) == 604"
            write_jsonl(target, rows)
            manifest = json.loads(self.source_path.read_text())
            manifest["files"][filename]["sha256"] = file_sha256(target)
            write_json(self.source_path, seal(manifest, "bundle_id"))
            # The altered frozen bundle is internally coherent. Only binding
            # its contents back to the original admission catches this change.
            load_rl_bundle(self.source_path)
            self.export_path, self.run_path = make_fixture_run(
                self.inputs / f"modified-{index}", self.source_path, self.references,
            )
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, "fresh reconstruction"):
                self.inspect()

    def test_real_source_admission_is_mandatory_even_for_software_execution(self):
        with self.assertRaisesRegex(ValueError, "original dataset admission"):
            self.inspect(admission_path=None)

    def test_production_check_only_rejects_scripted_fixture_without_creating_run_dir(self):
        config = json.loads((ROOT / "configs/qwen35_2b_sft_pilot.json").read_text())
        config["sft_variant"] = VARIANT
        config_path = self.root / "config.json"
        write_json(config_path, config)
        destination = self.root / "must-not-be-created"
        with patch("posttrainlab.sft.run_sft") as trainer, \
                patch("posttrainlab.cli.code_checkout", return_value=("a" * 40, False)):
            result = launch_repair_sft(config_path, self.admission_path, self.export_path,
                                       self.run_path, destination, check_only=True)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["status"], "validation_failed")
        self.assertFalse(result["training_attempted"])
        self.assertFalse(result["training_executed"])
        self.assertTrue(any("fixture" in error for error in result["errors"]), result)
        trainer.assert_not_called()
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
