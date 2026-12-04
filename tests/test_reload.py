"""Stdlib contracts; the offline CPU smoke exercises actual tensor comparison."""

from __future__ import annotations

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.reload import (
    _CAPTURE_SOURCE, _PROCESS_INSTANCE, _load_and_compare, _preflight, _worker,
    artifact_inventory, bind_reload_probe, validate_fixture_sft_reload_evidence, validate_sft_reload_evidence,
    verify_fixture_sft_reload, verify_sft_reload,
)


class ReloadEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "model"
        self.model.mkdir()
        self.probe = self.root / "reload_probe"
        self.probe.mkdir()
        self.config = {
            "schema_version": 1,
            "model": {"id": "Qwen/Qwen3.5-2B", "revision": "a" * 40, "trust_remote_code": False},
            "allowed_data_licenses": ["Apache-2.0"],
            "sft": {"max_length": 16, "max_steps": 2, "batch_size": 1,
                    "gradient_accumulation_steps": 1, "learning_rate": 0.001,
                    "seed": 17, "device": "cpu", "dtype": "float32",
                    "lora": {"enabled": True, "r": 2, "alpha": 4, "dropout": 0.0,
                             "target_modules": ["q_proj"]}},
        }
        (self.model / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "base_model_name_or_path": self.config["model"]["id"],
            "revision": self.config["model"]["revision"],
        }))
        (self.model / "adapter_model.safetensors").write_bytes(b"contract-only bytes; never loaded")
        (self.probe / "logits.safetensors").write_bytes(b"contract-only logits; never loaded")
        self.fingerprints = {"base_model.model.layer.lora_A.default.weight": "f" * 64}
        self.metadata = {
            "schema_version": 1, "kind": "sft_reload_probe", "evidence_level": "real_data_sft",
            "capture_source": _CAPTURE_SOURCE, "capture_process_id": 123,
            "capture_process_instance": "1" * 32, "model": self.config["model"],
            "config_sha256": canonical_sha256(self.config), "chat_template_sha256": "c" * 64,
            "enable_thinking": False, "test_data_consumed": False,
            "context_policy": "first_min(sequence_length_minus_one,256)_training_tokens",
            "runtime": {"device": "cpu", "dtype": "float32", "attention_implementation": "sdpa",
                        "hub_kernels": False, "use_cache": False, "logits_to_keep": 1,
                        "autocast_bfloat16": False, "float32_matmul_precision": "highest"},
            "trainable_parameter_sha256": self.fingerprints,
            "trainable_parameter_identity": canonical_sha256(self.fingerprints),
            "trainable_parameter_metadata": {
                name: {"shape": [2, 2], "dtype": "torch.float32"} for name in self.fingerprints
            },
            "probes": [{"tensor_key": "probe_0", "sample_id": "train-used", "split": "train",
                        "input_ids": [1, 2, 3], "attention_mask": [1, 1, 1],
                        "source_sequence_length": 4, "target_token_id": 4,
                        "vocab_size": 8, "logit_token_ids": [0, 4, 7]}],
        }
        files = artifact_inventory(self.model)
        self.trained = {
            "status": "completed", "training_executed": True, "evidence_level": "real_data_sft",
            "global_step": 2, "config": self.config, "config_sha256": canonical_sha256(self.config),
            "model": {**self.config["model"], "injected_fixture": False,
                      "hub_kernels": False, "attention_implementation": "sdpa"},
            "model_artifact_sha256": files, "model_artifact_identity": canonical_sha256(files),
            "chat_template_sha256": "c" * 64, "test_data_consumed": False,
            "consumed_ids": {"train": ["train-used"], "dev": ["dev-used"]},
            "trainable_parameters": {"tensor_names": list(self.fingerprints)},
            "environment_versions": {"torch": "recorded-test-version"},
        }
        identity = {"model": self.config["model"], "code_revision": "b" * 40}
        self.run = {
            "kind": "sft_launch", "ok": True, "status": "completed", "training_executed": True,
            "check_only": False, "trainer_result": self.trained,
            "identity": identity, "run_identity": canonical_sha256(identity),
        }
        self.path = self.root / "training_run.json"
        self.persist()

    def persist(self):
        (self.probe / "inputs.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        files = artifact_inventory(self.probe)
        probes = self.metadata["probes"]
        descriptor = {
            "schema_version": 1, "kind": "sft_reload_probe", "capture_source": _CAPTURE_SOURCE,
            "files": files, "files_sha256": canonical_sha256(files),
            "config_sha256": self.trained["config_sha256"],
            "trainable_parameter_identity": canonical_sha256(self.fingerprints),
            "probe_count": len(probes), "input_tokens": sum(len(p["input_ids"]) for p in probes),
            "selected_logits": sum(len(p["logit_token_ids"]) for p in probes),
            "test_data_consumed": False,
        }
        self.trained["reload_probe"] = bind_reload_probe(descriptor, self.trained["model_artifact_identity"])
        self.write_reports()

    def write_reports(self):
        (self.root / "sft_result.json").write_text(json.dumps(self.trained), encoding="utf-8")
        self.path.write_text(json.dumps(self.run), encoding="utf-8")

    def report(self):
        return {
            "schema_version": 1, "kind": "sft_reload_verification", "ok": True, "status": "passed",
            "evidence_level": "real_data_sft", "errors": [], "model_quality_evaluated": False,
            "test_data_consumed": False, "independent_process": True, "numerical_match": True,
            "trainable_parameter_bytes_match": True, "artifact_inputs_unchanged": True,
            "code_revision": "b" * 40, "training_report_sha256": file_sha256(self.path),
            "model_artifact_identity": self.trained["model_artifact_identity"],
            "probe_binding_sha256": self.trained["reload_probe"]["binding_sha256"],
            "trainable_parameter_identity": self.metadata["trainable_parameter_identity"],
            "model": self.config["model"], "runtime": self.metadata["runtime"],
            "tolerances": {"rtol": 1e-5, "atol": 1e-6},
            "environment_versions": self.trained["environment_versions"],
            "capture_process_id": 123, "capture_process_instance": "1" * 32,
            "verification_process_id": 456, "verification_process_instance": "2" * 32,
            "max_absolute_error": 0.0, "max_relative_error": 0.0,
            "comparison": [{"sample_id": "train-used", "split": "train", "input_tokens": 3,
                            "selected_logits": 3, "tolerance_violations": 0,
                            "max_absolute_error": 0.0, "max_relative_error": 0.0}],
        }

    def test_preflight_never_opens_any_dataset_or_optimizer(self):
        plan = _preflight(self.path, "cpu", "float32")
        self.assertEqual(plan["metadata"], self.metadata)
        self.assertEqual(set(plan["tracked"]), {
            self.path, self.root / "sft_result.json", self.model / "adapter_config.json",
            self.model / "adapter_model.safetensors", self.probe / "inputs.json",
            self.probe / "logits.safetensors",
        })
        self.assertFalse((self.root / "test.jsonl").exists())

    def test_fixture_check_only_and_mutable_base_rejected_as_production(self):
        original = copy.deepcopy(self.run)
        for change in ("fixture", "check_only", "revision"):
            with self.subTest(change=change):
                self.run = copy.deepcopy(original)
                self.trained = self.run["trainer_result"]
                if change == "fixture":
                    self.trained["evidence_level"] = "software_fixture"
                elif change == "check_only":
                    self.run["check_only"] = True
                else:
                    self.trained["config"]["model"]["revision"] = "main"
                self.write_reports()
                with self.assertRaises(ValueError):
                    _preflight(self.path, "cpu", "float32")

    def test_complete_inventory_and_model_bytes_are_checked(self):
        extra = self.model / "unexpected.json"
        extra.write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory"):
            _preflight(self.path, "cpu", "float32")
        extra.unlink()
        (self.model / "adapter_model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            _preflight(self.path, "cpu", "float32")

    def test_symlink_artifact_and_report_are_forbidden(self):
        (self.model / "linked.json").symlink_to(self.path)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            _preflight(self.path, "cpu", "float32")
        (self.model / "linked.json").unlink()
        link = self.root / "run-link.json"
        link.symlink_to(self.path)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            _preflight(link, "cpu", "float32")

    def test_probe_tampering_and_unexpected_files_fail(self):
        (self.probe / "inputs.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            _preflight(self.path, "cpu", "float32")
        self.persist()
        (self.probe / "extra.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            _preflight(self.path, "cpu", "float32")

    def test_pre_save_source_and_actually_consumed_train_ids_required(self):
        original = copy.deepcopy(self.metadata)
        for change in ("source", "dev", "unconsumed", "template", "parameter"):
            with self.subTest(change=change):
                self.metadata = copy.deepcopy(original)
                if change == "source":
                    self.metadata["capture_source"] = "two_fresh_loads"
                elif change == "dev":
                    self.metadata["probes"][0]["split"] = "dev"
                elif change == "unconsumed":
                    self.metadata["probes"][0]["sample_id"] = "admitted_but_never_trained"
                elif change == "template":
                    self.metadata["chat_template_sha256"] = "d" * 64
                else:
                    self.metadata["trainable_parameter_metadata"] = {}
                self.persist()
                with self.assertRaises(ValueError):
                    _preflight(self.path, "cpu", "float32")

    def test_runtime_dtype_and_backend_must_match_training(self):
        with self.assertRaisesRegex(ValueError, "same dtype/device"):
            _preflight(self.path, "cuda", "bfloat16")
        self.metadata["runtime"]["hub_kernels"] = True
        self.persist()
        with self.assertRaisesRegex(ValueError, "runtime"):
            _preflight(self.path, "cpu", "float32")

    def test_probe_context_vocab_and_tensor_bounds_are_enforced(self):
        original = copy.deepcopy(self.metadata)
        for change in ("context", "vocab", "positions", "too_many", "wrong_prefix"):
            with self.subTest(change=change):
                self.metadata = copy.deepcopy(original)
                probe = self.metadata["probes"][0]
                if change == "context":
                    probe["input_ids"] = [1] * 257
                elif change == "vocab":
                    probe["vocab_size"] = 1_000_001
                elif change == "positions":
                    probe["logit_token_ids"] = list(range(65))
                elif change == "too_many":
                    self.metadata["probes"] *= 3
                else:
                    probe["source_sequence_length"] = 5
                self.persist()
                with self.assertRaises(ValueError):
                    _preflight(self.path, "cpu", "float32")

    def test_missing_or_mismatched_probe_binding_fails(self):
        self.trained["reload_probe"]["model_artifact_identity"] = "0" * 64
        self.write_reports()
        with self.assertRaisesRegex(ValueError, "binding"):
            _preflight(self.path, "cpu", "float32")

    def test_worker_rejects_training_interpreter_before_optional_imports(self):
        self.metadata["capture_process_instance"] = _PROCESS_INSTANCE
        with self.assertRaisesRegex(RuntimeError, "new interpreter"):
            _load_and_compare({"metadata": self.metadata, "trained": self.trained}, "cpu", "float32")

    def test_worker_requires_clean_source_before_loading(self):
        with patch("posttrainlab.cli.code_checkout", return_value=("b" * 40, True)), \
                patch("posttrainlab.reload._load_and_compare") as load:
            result = _worker(self.path, self.root / "failed.json", "cpu", "float32", None)
        self.assertFalse(result["ok"])
        self.assertIn("clean committed", str(result["errors"]))
        load.assert_not_called()

    def test_artifact_added_during_check_invalidates_apparent_match(self):
        def compare(*args):
            (self.model / "late.json").write_text("{}")
            return {"numerical_match": True}

        with patch("posttrainlab.cli.code_checkout", return_value=("b" * 40, False)), \
                patch("posttrainlab.reload._load_and_compare", side_effect=compare):
            result = _worker(self.path, self.root / "invalidated.json", "cpu", "float32", None)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "invalidated")
        self.assertFalse(result["artifact_inputs_unchanged"])

    def test_source_change_and_numerical_mismatch_fail_closed(self):
        with patch("posttrainlab.cli.code_checkout", side_effect=[("b" * 40, False), ("c" * 40, False)]), \
                patch("posttrainlab.reload._load_and_compare", return_value={"numerical_match": False}):
            result = _worker(self.path, self.root / "changed.json", "cpu", "float32", None)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "invalidated")
        self.assertTrue(any("logits" in error for error in result["errors"]))
        self.assertTrue(any("source" in error for error in result["errors"]))

    def test_public_api_launches_a_fresh_interpreter(self):
        output = self.root / "new-report.json"

        def child(command, **kwargs):
            self.assertEqual(command[1:4], ["-m", "posttrainlab.reload", "--worker"])
            self.assertEqual(kwargs["env"]["USE_HUB_KERNELS"], "NO")
            self.assertIn("PYTHONPATH", kwargs["env"])
            output.write_text(json.dumps({"ok": True}))
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with patch("posttrainlab.reload.subprocess.run", side_effect=child) as process:
            self.assertTrue(verify_sft_reload(self.path, output, device="cpu", dtype="float32")["ok"])
        process.assert_called_once()

    def test_output_never_overwrites_or_mutates_an_input_inventory(self):
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            verify_sft_reload(self.path, self.path)
        with self.assertRaisesRegex(ValueError, "outside immutable"):
            verify_sft_reload(self.path, self.model / "new-report.json")
        self.assertFalse((self.model / "new-report.json").exists())
        self.assertEqual(original, self.path.read_bytes())

    def test_fixture_wrapper_requires_explicit_fixture_label(self):
        with self.assertRaisesRegex(ValueError, "explicit software_fixture"):
            verify_fixture_sft_reload(self.path, self.root, self.root / "out.json",
                                      evidence_level="real_data_sft")
        with self.assertRaisesRegex(ValueError, "explicit software_fixture"):
            validate_fixture_sft_reload_evidence(self.path, self.root, self.root / "out.json",
                                                 evidence_level="real_data_sft")

    def test_fixture_sft_consumer_binds_the_saved_base_and_cannot_enter_production(self):
        base = self.root / "fixture_base"
        base.mkdir()
        (base / "model.safetensors").write_bytes(b"contract-only base; never loaded")
        base_files = artifact_inventory(base)
        self.trained.update(evidence_level="software_fixture", fixture_base={
            "path": str(base), "files": base_files, "sha256": canonical_sha256(base_files),
        })
        self.trained["model"]["injected_fixture"] = True
        self.metadata["evidence_level"] = "software_fixture"
        (self.model / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "base_model_name_or_path": str(base),
        }))
        self.trained["model_artifact_sha256"] = artifact_inventory(self.model)
        self.trained["model_artifact_identity"] = canonical_sha256(self.trained["model_artifact_sha256"])
        self.persist()
        trained_path = self.root / "sft_result.json"
        report = self.report()
        report.update(evidence_level="software_fixture", training_report_sha256=file_sha256(trained_path))
        path = self.root / "verification.json"
        path.write_text(json.dumps(report))
        identity, tracked = validate_fixture_sft_reload_evidence(
            trained_path, base, path, evidence_level="software_fixture",
        )
        self.assertEqual(identity["runtime"], self.metadata["runtime"])
        self.assertIn(base / "model.safetensors", tracked)
        with self.assertRaises(ValueError):
            validate_sft_reload_evidence(trained_path, path)
        (base / "added-tokenizer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory"):
            validate_fixture_sft_reload_evidence(trained_path, base, path, evidence_level="software_fixture")

    def test_downstream_binds_report_and_all_training_artifacts(self):
        path = self.root / "verification.json"
        path.write_text(json.dumps(self.report()))
        identity, tracked = validate_sft_reload_evidence(self.path, path)
        self.assertEqual(identity["reload_report_sha256"], file_sha256(path))
        self.assertEqual(identity["model_artifact_identity"], self.trained["model_artifact_identity"])
        self.assertIn(self.probe / "inputs.json", tracked)
        self.assertIn(path, tracked)
        (self.model / "adapter_model.safetensors").write_bytes(b"changed after successful check")
        with self.assertRaises(ValueError):
            validate_sft_reload_evidence(self.path, path)

    def test_downstream_rejects_fixture_mismatch_or_invented_comparison(self):
        path = self.root / "verification.json"
        for field, value in (("evidence_level", "software_fixture"), ("ok", False),
                             ("training_report_sha256", "f" * 64),
                             ("verification_process_instance", "1" * 32),
                             ("tolerances", {"rtol": 99, "atol": 99}),
                             ("comparison", []), ("max_absolute_error", 1.0)):
            with self.subTest(field=field):
                report = self.report()
                report[field] = value
                path.write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    validate_sft_reload_evidence(self.path, path)


if __name__ == "__main__":
    unittest.main()
