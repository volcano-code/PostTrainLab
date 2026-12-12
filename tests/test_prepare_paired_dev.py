"""Admission tests only. No generated weights or synthetic production runs."""

import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.phase32 import build_plan
from posttrainlab.provenance import canonical_sha256, file_sha256
from scripts import prepare_paired_dev as dev


class PreparePairedDevTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = build_plan(dev.ROOT)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="paired input ")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.source = self.base / "reference" / "experiment_manifest.json"
        self.source.parent.mkdir()
        self.output = self.base / "next"

    def test_cli_rejects_missing_or_malformed_source_without_model_stack(self):
        for raw in ("", '{"ok":true}', '{"ok":true,"ok":false}'):
            if raw:
                self.source.write_text(raw)
            res = subprocess.run([sys.executable, "-S", str(dev.ROOT / "scripts/prepare_paired_dev.py"),
                                  "--experiment", str(self.source), "--output-dir", str(self.output)],
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 2, res.stderr)
            self.assertNotIn("Traceback", res.stderr)
            self.assertNotIn("repair-paired", res.stdout)
            self.assertFalse(self.output.exists())

    def test_scope_checks_before_loading_any_source_artifacts(self):
        # Exercise only the in-memory envelope. No staged artifacts or weights.
        config = dev._config(self.source.parent)
        header = {
            "kind": "base_sft_experiment", "schema_version": 1, "status": "completed",
            "split": "dev", "errors": [], "policies": ["base", "sft"], "ok": True,
            "gpu_execution_verified": True, "hardware_preflight_executed": True,
            "experiment_executed": True, "model_quality_comparison": True,
            "check_only": False, "fixture": False, "code_dirty": False, "code_revision": "1" * 40,
            "admission_id": self.plan["admission_id"], "model": config["model"],
            "config": json.loads((dev.ROOT / "configs/qwen35_2b_sft_experiment.json").read_text()),
            "stage_order": dev._STAGES, "stages": [{"name": name} for name in dev._STAGES],
        }
        dev._check_experiment({**header, "manifest_id": canonical_sha256(header)}, config, self.plan)
        original = dev._read_hashed
        for changes in ({"split": "test"}, {"fixture": True}, {"check_only": True},
                        {"status": "running"}, {"ok": False}, {"gpu_execution_verified": False},
                        {"policies": ["base", "sft", "sft_dpo"]}, {"model": {}},
                        {"stages": header["stages"][:-1]}, {"code_dirty": True}):
            data = {**header, **changes}
            data["manifest_id"] = canonical_sha256(data)
            with self.subTest(change=changes), patch.object(dev, "_read_hashed") as read:
                # Inject a header in memory without writing synthetic experiment files.
                read.side_effect = lambda path: (data, "") if path == self.source else original(path)
                with patch.object(dev, "_evidence") as collect:
                    with self.assertRaisesRegex(ValueError, "two-policy"):
                        dev.validate_experiment(self.source)
                    collect.assert_not_called()

    def test_experiment_input_hashes_cannot_be_resealed_or_omitted(self):
        inputs = {str(dev.ROOT / key): sha for key, sha in self.plan["inputs_sha256"].items()
                  if Path(key).name in {"qwen35_2b_sft_experiment.json", "qwen35_2b_sft_pilot.json",
                                        "qwen35_2b_generation.json", "mbpp_code_eval_v1.json"}}
        admission, digest = dev._read_hashed(dev.ROOT / dev._ADMISSION)
        inputs["/external/admission_manifest.json"] = digest
        for name in ("train.jsonl", "dev.jsonl"):
            inputs["/external/" + name] = admission["output_files"][name]["sha256"]
        dev._check_inputs(inputs, inputs, self.plan)
        changed = {**inputs, "/external/dev.jsonl": "0" * 64}
        for source, tracked in ((inputs, changed), (changed, changed), ({}, {})):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "input"):
                dev._check_inputs(source, tracked, self.plan)

    def test_missing_or_tampered_stage_report_stops_collection(self):
        path = self.base / "stages/doctor.json"
        path.parent.mkdir()
        stage = {"name": "doctor", "ok": True, "returncode": 0, "timed_out": False,
                 "forced_kill": False, "report": {"path": "stages/doctor.json", "sha256": "0" * 64}}
        for mode in ("missing", "tampered", "symlink"):
            if mode == "tampered":
                path.write_text("invalid")
            if mode == "symlink":
                path.unlink()
                path.symlink_to(dev.ROOT / dev._ADMISSION)
                stage["report"]["sha256"] = file_sha256(path)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "stage evidence"):
                dev._evidence(self.base, {"stages": [stage]})

    def test_rejects_rewritten_manifest(self):
        self.source.write_text('{"manifest_id":"' + "0" * 64 + '","ok":true}')
        with self.assertRaisesRegex(ValueError, "self-hash"):
            dev.prepare(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_no_overwrite_or_source_tree_write(self):
        self.output.mkdir()
        original = self.output / "keep"
        original.write_text("untouched")
        alias = self.base / "alias"
        alias.symlink_to(self.output)
        self.source.write_text("{}")
        for output in (self.output, alias, self.source.parent / "nested"):
            with self.subTest(path=output), self.assertRaisesRegex(ValueError, "output"):
                dev.prepare(self.source, output)
        self.assertEqual(original.read_text(), "untouched")
        self.assertEqual(self.source.read_text(), "{}")

    def test_shell_quoted_fresh_command_and_immutable_template(self):
        template = dev.ROOT / "configs/qwen35_2b_repair_generation.json"
        before = file_sha256(template)
        config = dev._config(self.source.parent)
        self.assertEqual(config["generation"], json.loads(template.read_text())["generation"])
        self.assertEqual(Path(config["sft_run"]), self.source.parent / "sft/training_run.json")
        self.assertEqual(Path(config["sft_reload"]), self.source.parent / "sft/reload_verification.json")
        self.assertEqual(file_sha256(template), before)
        argv = shlex.split(dev._command(self.output))
        self.assertEqual(argv[1:4], ["-m", "posttrainlab", "repair-paired"])
        self.assertEqual(argv[argv.index("--config") + 1], str(self.output / "generation.json"))
        self.assertEqual(argv[argv.index("--bundle") + 1], str(self.output / "bundle/repair_manifest.json"))

    def test_adapter_selector_needs_actual_files(self):
        config = dev._config(self.source.parent)
        with self.assertRaises(OSError):
            dev._generation_adapter(config, self.output / "generation.json")

    def test_adapter_rejects_repair_variant_or_missing_reload(self):
        for metadata in (None, {"sft_variant": "repair_final_assistant"},
                         {"sft_variant": "admitted_single_turn", "training_method": "sft"}):
            with self.subTest(adapter=metadata), self.assertRaises(ValueError):
                dev._check_adapter(metadata, self.plan["model"]["revision"])

    def test_dev_bundle_guards_are_independent_of_declared_count(self):
        admission = json.loads((dev.ROOT / "evidence/mbpp-admission-2026-12-03.json").read_text())
        bundle = {"fixture": False, "split": "dev", "task_count": 42, "source": admission["source"],
                  "admission_id": admission["manifest_id"],
                  "admission_sha256": self.plan["inputs_sha256"]["evidence/mbpp-admission-2026-12-03.json"],
                  "source_split_sha256": admission["output_files"]["dev.jsonl"]["sha256"],
                  "source_verifiers_sha256": admission["output_files"]["verifiers/dev.jsonl"]["sha256"]}
        dev._check_dev_bundle(bundle, self.plan)
        for changes in ({"split": "test"}, {"task_count": 41}, {"fixture": True},
                        {"source_split_sha256": admission["output_files"]["test.jsonl"]["sha256"]},
                        {"source_verifiers_sha256": "0"*64}, {"admission_id": "0"*64}):
            with self.subTest(change=changes), self.assertRaises(ValueError):
                dev._check_dev_bundle({**bundle, **changes}, self.plan)
