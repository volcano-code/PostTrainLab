"""DPO persistence contracts; real tensors and workers are exercised by CPU smoke."""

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
    _CAPTURE_SOURCE, _preflight, _validate_dpo_lineage, _worker, artifact_inventory,
    bind_reload_probe, validate_dpo_reload_evidence, validate_fixture_dpo_reload_evidence,
    verify_dpo_reload, verify_fixture_dpo_reload,
)


class DPOReloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model, self.probe = self.root / "model", self.root / "reload_probe"
        self.model.mkdir()
        self.probe.mkdir()
        self.config = {
            "schema_version": 1, "allowed_data_licenses": ["Apache-2.0"],
            "model": {"id": "Qwen/Qwen3.5-2B", "revision": "a" * 40, "trust_remote_code": False},
            "dpo": {"max_length": 16, "max_steps": 2, "batch_size": 1, "gradient_accumulation_steps": 1,
                    "learning_rate": 0.001, "beta": 0.1, "loss_type": "sigmoid", "label_smoothing": 0.0,
                    "seed": 17, "device": "cpu", "dtype": "float32", "activation_checkpointing": False,
                    "lora": {"enabled": True, "r": 2, "alpha": 4, "dropout": 0.0, "target_modules": ["q_proj"]}},
        }
        (self.model / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "base_model_name_or_path": self.config["model"]["id"],
            "revision": self.config["model"]["revision"],
        }))
        (self.model / "adapter_model.safetensors").write_bytes(b"contract-only policy; never loaded")
        (self.probe / "logits.safetensors").write_bytes(b"contract-only logits; never loaded")
        self.fingerprints = {"base_model.model.layer.lora_A.default.weight": "f" * 64}
        self.pair_id = "9" * 64
        self.pair = {"pair_id": self.pair_id, "task_id": "train-used",
                     "chosen_sequence_sha256": canonical_sha256([1, 2, 3, 4]),
                     "chosen_prefix_plus_next_token_sha256": canonical_sha256([1, 2, 3, 4]),
                     "chosen_sequence_length": 4}
        self.pairs = [copy.deepcopy(self.pair), copy.deepcopy(self.pair)]
        self.losses = [{"pair_ids": [self.pair_id]}, {"pair_ids": [self.pair_id]}]
        sft_files = {"adapter_config.json": "d" * 64, "adapter_model.safetensors": "e" * 64}
        initial = {
            "sha256": canonical_sha256(sft_files), "files": sft_files, "sft_run_sha256": "f" * 64,
            "chat_template_sha256": "c" * 64, "training_method": "sft", "source_kind": "sft_launch",
            "reload_verification": {
                "model_artifact_identity": canonical_sha256(sft_files), "training_report_sha256": "f" * 64,
                "reload_report_sha256": "a" * 64, "probe_binding_sha256": "b" * 64,
                "trainable_parameter_identity": "c" * 64, "runtime": {"device": "cpu", "dtype": "float32"},
            },
        }
        reference_parameters = {"base.layer.weight": "1" * 64, "base.layer.lora_A.ref.weight": "2" * 64}
        reference = {
            "kind": "frozen_initial_sft", "initial_sft_adapter_sha256": initial["sha256"],
            "parameter_sha256": reference_parameters, "parameter_identity": canonical_sha256(reference_parameters),
            "frozen": True, "reference_mode": "trl_cloned_sft_adapter",
        }
        identity = {"model": self.config["model"], "config_sha256": canonical_sha256(self.config),
                    "code_revision": "b" * 40, "preference_bundle_id": "5" * 64,
                    "preference_bundle_sha256": "6" * 64, "initial_sft_adapter": copy.deepcopy(initial),
                    "reference_identity": copy.deepcopy(reference)}
        self.metadata = {
            "schema_version": 1, "kind": "dpo_reload_probe", "evidence_level": "real_data_dpo",
            "capture_source": _CAPTURE_SOURCE, "capture_process_id": 123,
            "capture_process_instance": "1" * 32, "model": self.config["model"],
            "config_sha256": canonical_sha256(self.config), "chat_template_sha256": "c" * 64,
            "enable_thinking": False, "test_data_consumed": False,
            "context_policy": "first_min(sequence_length_minus_one,256)_consumed_chosen_preference_tokens",
            "runtime": {"device": "cpu", "dtype": "float32", "attention_implementation": "sdpa",
                        "hub_kernels": False, "use_cache": False, "logits_to_keep": 1,
                        "autocast_bfloat16": False, "float32_matmul_precision": "highest"},
            "trainable_parameter_sha256": self.fingerprints,
            "trainable_parameter_identity": canonical_sha256(self.fingerprints),
            "trainable_parameter_metadata": {
                name: {"shape": [2, 2], "dtype": "torch.float32"} for name in self.fingerprints
            },
            "probes": [{"tensor_key": "probe_0", "sample_id": self.pair_id, "split": "train",
                        "input_ids": [1, 2, 3], "attention_mask": [1, 1, 1],
                        "source_sequence_length": 4, "target_token_id": 4,
                        "vocab_size": 8, "logit_token_ids": [0, 4, 7],
                        "pair_id": self.pair_id, "task_id": "train-used", "preference_branch": "chosen",
                        "source_sequence_sha256": self.pair["chosen_sequence_sha256"]}],
        }
        files = artifact_inventory(self.model)
        self.trained = {
            "kind": "dpo_training", "status": "completed", "training_executed": True,
            "evidence_level": "real_data_dpo", "global_step": 2,
            "identity": identity, "run_identity": canonical_sha256(identity),
            "initial_sft_adapter": initial, "reference_identity": reference,
            "reference_checks": {
                "before_parameter_sha256": reference_parameters, "after_parameter_sha256": copy.deepcopy(reference_parameters),
                "initial_adapter_parameter_bytes_equal": True, "initial_policy_reference_logits_equal": True,
                "after_logits_unchanged": True, "before_logits_sha256": ["7" * 64], "after_logits_sha256": ["7" * 64],
            },
            "config": self.config, "config_sha256": canonical_sha256(self.config),
            "model": {**self.config["model"], "injected_fixture": False, "hub_kernels": False,
                      "attention_implementation": "sdpa"},
            "model_artifact_sha256": files, "model_artifact_identity": canonical_sha256(files),
            "chat_template_sha256": "c" * 64, "test_data_consumed": False,
            "consumed_ids": {"train": [self.pair_id]}, "cost": {"trained_pair_exposures": {self.pair_id: 2}},
            "admitted_pair_ids": [self.pair_id], "admitted_train_task_ids": ["train-used"],
            "trainable_parameters": {"tensor_names": list(self.fingerprints), "after_sha256": self.fingerprints},
            "environment_versions": {"torch": "recorded-contract-version"},
        }
        self.run = {"kind": "dpo_launch", "ok": True, "status": "completed", "training_executed": True,
                    "check_only": False, "trainer_result": self.trained,
                    "identity": copy.deepcopy(identity), "run_identity": canonical_sha256(identity)}
        self.run["identity"]["train_pair_ids"] = [self.pair_id]
        self.run["run_identity"] = canonical_sha256(self.run["identity"])
        self.path = self.root / "training_run.json"
        self.persist()

    def persist(self):
        for name, rows in (("consumed_pairs.jsonl", self.pairs), ("loss_forwards.jsonl", self.losses)):
            (self.root / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.trained["evidence_sha256"] = {
            name: file_sha256(self.root / name) for name in ("consumed_pairs.jsonl", "loss_forwards.jsonl")
        }
        (self.probe / "inputs.json").write_text(json.dumps(self.metadata))
        files = artifact_inventory(self.probe)
        probes = self.metadata["probes"]
        self.trained["reload_probe"] = bind_reload_probe({
            "schema_version": 1, "kind": "dpo_reload_probe", "capture_source": _CAPTURE_SOURCE,
            "files": files, "files_sha256": canonical_sha256(files), "config_sha256": self.trained["config_sha256"],
            "trainable_parameter_identity": canonical_sha256(self.fingerprints),
            "probe_count": len(probes), "input_tokens": sum(len(p["input_ids"]) for p in probes),
            "selected_logits": sum(len(p["logit_token_ids"]) for p in probes), "test_data_consumed": False,
        }, self.trained["model_artifact_identity"])
        (self.root / "dpo_result.json").write_text(json.dumps(self.trained))
        self.path.write_text(json.dumps(self.run))

    def report(self):
        return {
            "schema_version": 1, "kind": "dpo_reload_verification", "ok": True, "status": "passed",
            "evidence_level": "real_data_dpo", "errors": [], "model_quality_evaluated": False,
            "test_data_consumed": False, "independent_process": True, "numerical_match": True,
            "trainable_parameter_bytes_match": True, "artifact_inputs_unchanged": True,
            "code_revision": "b" * 40, "training_report_sha256": file_sha256(self.path),
            "model_artifact_identity": self.trained["model_artifact_identity"],
            "probe_binding_sha256": self.trained["reload_probe"]["binding_sha256"],
            "trainable_parameter_identity": self.metadata["trainable_parameter_identity"],
            "model": self.config["model"], "runtime": self.metadata["runtime"],
            "tolerances": {"rtol": 1e-5, "atol": 1e-6}, "environment_versions": self.trained["environment_versions"],
            "capture_process_id": 123, "capture_process_instance": "1" * 32,
            "verification_process_id": 456, "verification_process_instance": "2" * 32,
            "max_absolute_error": 0.0, "max_relative_error": 0.0,
            "comparison": [{"sample_id": self.pair_id, "split": "train", "input_tokens": 3,
                            "selected_logits": 3, "tolerance_violations": 0,
                            "max_absolute_error": 0.0, "max_relative_error": 0.0}],
        }

    def test_actual_pair_and_all_exposure_ledgers_are_bound(self):
        plan = _preflight(self.path, "cpu", "float32", training_kind="dpo")
        self.assertEqual(plan["metadata"], self.metadata)
        self.assertTrue(all(self.root / name in plan["tracked"]
                            for name in ("consumed_pairs.jsonl", "loss_forwards.jsonl", "dpo_result.json")))
        self.assertFalse((self.root / "train.jsonl").exists())

    def test_unused_pair_and_incomplete_exposure_counts_fail(self):
        for mutate in (lambda: self.losses.pop(), lambda: self.pairs.pop(),
                       lambda: self.trained["cost"]["trained_pair_exposures"].update({self.pair_id: 3})):
            original = (copy.deepcopy(self.losses), copy.deepcopy(self.pairs), copy.deepcopy(self.trained["cost"]))
            mutate()
            self.persist()
            with self.assertRaisesRegex(ValueError, "actual loss forwards"):
                _preflight(self.path, "cpu", "float32", training_kind="dpo")
            self.losses, self.pairs, self.trained["cost"] = original

    def test_consistent_ledgers_still_require_admitted_pairs_and_train_tasks(self):
        original = {key: copy.deepcopy(self.trained[key]) for key in ("admitted_pair_ids", "admitted_train_task_ids")}
        for field, value in (("admitted_pair_ids", ["8" * 64]), ("admitted_train_task_ids", ["unseen-task"]),
                             ("admitted_pair_ids", [self.pair_id, self.pair_id]),
                             ("admitted_train_task_ids", [])):
            self.trained.update(copy.deepcopy(original))
            self.trained[field] = value
            self.run["identity"]["train_pair_ids"] = copy.deepcopy(self.trained["admitted_pair_ids"])
            self.run["run_identity"] = canonical_sha256(self.run["identity"])
            self.persist()
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "admitted"):
                _preflight(self.path, "cpu", "float32", training_kind="dpo")

    def test_changed_prefix_cannot_be_hidden_by_rebinding_probe_inventory(self):
        self.metadata["probes"][0]["input_ids"] = [2, 2, 3]
        self.persist()
        with self.assertRaisesRegex(ValueError, "actually consumed chosen"):
            _preflight(self.path, "cpu", "float32", training_kind="dpo")

    def test_changed_repeated_pair_sequence_is_rejected(self):
        self.pairs[1]["chosen_sequence_sha256"] = "8" * 64
        self.persist()
        with self.assertRaisesRegex(ValueError, "repeated pair exposures"):
            _preflight(self.path, "cpu", "float32", training_kind="dpo")

    def test_wrong_branch_task_or_pair_cannot_authorize_a_probe(self):
        original = copy.deepcopy(self.metadata["probes"][0])
        for field, value in (("preference_branch", "rejected"), ("task_id", "unused"),
                             ("pair_id", "8" * 64), ("sample_id", "7" * 64), ("split", "dev")):
            self.metadata["probes"][0] = {**original, field: value}
            self.persist()
            with self.subTest(field=field), self.assertRaises(ValueError):
                _preflight(self.path, "cpu", "float32", training_kind="dpo")

    def test_final_policy_bytes_and_frozen_reference_cannot_change(self):
        self.trained["trainable_parameters"]["after_sha256"] = {"other": "1" * 64}
        self.persist()
        with self.assertRaisesRegex(ValueError, "final optimizer result"):
            _preflight(self.path, "cpu", "float32", training_kind="dpo")
        self.trained["trainable_parameters"]["after_sha256"] = self.fingerprints
        self.trained["reference_checks"]["after_parameter_sha256"] = {"changed": "1" * 64}
        self.persist()
        with self.assertRaisesRegex(ValueError, "unchanged frozen initial SFT"):
            _preflight(self.path, "cpu", "float32", training_kind="dpo")

    def test_base_reference_or_another_policy_cannot_replace_initial_sft(self):
        original = copy.deepcopy(self.trained["reference_identity"])
        for field, value in (("kind", "frozen_base"), ("initial_sft_adapter_sha256", "9" * 64),
                             ("frozen", False), ("reference_mode", "disable_adapter")):
            reference = {**original, field: value}
            self.trained["reference_identity"] = reference
            self.trained["identity"]["reference_identity"] = reference
            self.trained["run_identity"] = canonical_sha256(self.trained["identity"])
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unchanged frozen"):
                _validate_dpo_lineage(self.trained)

    def test_reference_unchanged_flag_cannot_hide_changed_logit_hashes(self):
        self.trained["reference_checks"]["after_logits_sha256"] = ["8" * 64]
        with self.assertRaisesRegex(ValueError, "logit identities changed"):
            _validate_dpo_lineage(self.trained)

    def test_source_kind_and_sft_reload_runtime_are_not_interchangeable(self):
        original = copy.deepcopy(self.trained["initial_sft_adapter"])
        for field, value in (("source_kind", "sft_fixture_result"), ("training_method", "grpo"),
                             ("sha256", "9" * 64)):
            initial = {**original, field: value}
            self.trained["initial_sft_adapter"] = initial
            self.trained["identity"]["initial_sft_adapter"] = initial
            self.trained["run_identity"] = canonical_sha256(self.trained["identity"])
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "SFT adapter/reload"):
                _validate_dpo_lineage(self.trained)
        initial = copy.deepcopy(original)
        initial["reload_verification"]["runtime"] = {"device": "cuda", "dtype": "bfloat16"}
        self.trained["initial_sft_adapter"] = initial
        self.trained["identity"]["initial_sft_adapter"] = initial
        self.trained["run_identity"] = canonical_sha256(self.trained["identity"])
        with self.assertRaisesRegex(ValueError, "SFT adapter/reload"):
            _validate_dpo_lineage(self.trained)

    def test_launch_identity_and_inner_reference_must_match(self):
        self.run["identity"]["preference_bundle_sha256"] = "9" * 64
        self.run["run_identity"] = canonical_sha256(self.run["identity"])
        self.persist()
        with self.assertRaisesRegex(ValueError, "launch and trainer lineage"):
            _preflight(self.path, "cpu", "float32", training_kind="dpo")

    def test_saved_report_ledger_or_artifact_mutation_rejects_consumption(self):
        path = self.root / "reload.json"
        path.write_text(json.dumps(self.report()))
        identity, tracked = validate_dpo_reload_evidence(self.path, path)
        self.assertEqual(identity["runtime"], self.metadata["runtime"])
        self.assertIn(self.root / "consumed_pairs.jsonl", tracked)
        (self.root / "consumed_pairs.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "evidence bytes changed"):
            validate_dpo_reload_evidence(self.path, path)

    def test_other_training_kinds_and_fixture_evidence_cannot_be_relabelled(self):
        path = self.root / "reload.json"
        for field, value in (("kind", "sft_reload_verification"), ("kind", "grpo_reload_verification"),
                             ("evidence_level", "software_fixture"), ("numerical_match", False)):
            report = {**self.report(), field: value}
            path.write_text(json.dumps(report))
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_dpo_reload_evidence(self.path, path)

    def test_fixture_dpo_validator_requires_original_base_and_fixture_sft_lineage(self):
        base = self.root / "fixture_base"
        base.mkdir()
        (base / "model.safetensors").write_bytes(b"contract-only base; never loaded")
        files = artifact_inventory(base)
        self.trained.update(evidence_level="software_fixture", fixture_base={
            "path": str(base), "files": files, "sha256": canonical_sha256(files),
        })
        self.trained["model"]["injected_fixture"] = True
        self.metadata["evidence_level"] = "software_fixture"
        self.trained["initial_sft_adapter"]["source_kind"] = "sft_fixture_result"
        self.trained["identity"]["initial_sft_adapter"] = copy.deepcopy(self.trained["initial_sft_adapter"])
        self.trained["run_identity"] = canonical_sha256(self.trained["identity"])
        (self.model / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "base_model_name_or_path": str(base),
        }))
        self.trained["model_artifact_sha256"] = artifact_inventory(self.model)
        self.trained["model_artifact_identity"] = canonical_sha256(self.trained["model_artifact_sha256"])
        self.persist()
        trained_path = self.root / "dpo_result.json"
        report = self.report()
        report.update(evidence_level="software_fixture", training_report_sha256=file_sha256(trained_path))
        path = self.root / "reload.json"
        path.write_text(json.dumps(report))
        identity, tracked = validate_fixture_dpo_reload_evidence(
            trained_path, base, path, evidence_level="software_fixture",
        )
        self.assertEqual(identity["runtime"], self.metadata["runtime"])
        self.assertIn(base / "model.safetensors", tracked)
        with self.assertRaises(ValueError):
            validate_dpo_reload_evidence(trained_path, path)
        (base / "added.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory"):
            validate_fixture_dpo_reload_evidence(trained_path, base, path, evidence_level="software_fixture")

    def test_postflight_ledger_change_invalidates_numerically_matching_worker(self):
        def compare(*_):
            (self.root / "loss_forwards.jsonl").write_text("{}\n")
            return self.report()
        with patch("posttrainlab.cli.code_checkout", return_value=("b" * 40, False)), \
                patch("posttrainlab.reload._load_and_compare", side_effect=compare):
            report = _worker(self.path, self.root / "changed.json", "cpu", "float32", None, "dpo")
        self.assertFalse(report["ok"])
        self.assertEqual(report["status"], "invalidated")
        self.assertFalse(report["artifact_inputs_unchanged"])

    def test_dpo_wrapper_uses_fresh_interpreter_and_requires_fixture_label(self):
        output = self.root / "independent.json"
        def child(command, **kwargs):
            self.assertEqual(command[command.index("--training-kind") + 1], "dpo")
            self.assertEqual(command[1:4], ["-m", "posttrainlab.reload", "--worker"])
            self.assertEqual(kwargs["env"]["USE_HUB_KERNELS"], "NO")
            output.write_text(json.dumps({"ok": True}))
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        with patch("posttrainlab.reload.subprocess.run", side_effect=child):
            self.assertTrue(verify_dpo_reload(self.path, output, device="cpu", dtype="float32")["ok"])
        for function in (verify_fixture_dpo_reload, validate_fixture_dpo_reload_evidence):
            with self.subTest(function=function.__name__), self.assertRaisesRegex(ValueError, "explicit software_fixture"):
                function(self.path, self.root, self.root / "out.json", evidence_level="real_data_dpo")


if __name__ == "__main__":
    unittest.main()
