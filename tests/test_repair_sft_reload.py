"""Repair-SFT provenance contracts; numerical training belongs to CPU integration.

The existing SFT artifact fixture supplies deliberately non-model bytes. These
tests exercise validation before optional tensor imports, not numerical proof.
"""

from __future__ import annotations

import copy
import hashlib
import json
import unittest
from unittest.mock import patch

from posttrainlab.generation import _adapter_from_run, _generation_adapter, _sft_variant
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.reload import (
    _preflight, _protect_output, _verify_repair_probe_tokens, bind_reload_probe,
    validate_sft_reload_evidence,
)
from posttrainlab.repair_sft import prepare_repair_sft_rows

from tests import test_reload as legacy


VARIANT = "repair_final_assistant"


class Tokenizer:
    """Content-sensitive token fixture with a strict assistant prefix."""

    def get_chat_template(self):
        return "fixture: BOS (role content EOT)* assistant-header"

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        tokens = [1]
        for message in messages:
            tokens.append({"system": 3, "user": 4, "assistant": 5}[message["role"]])
            tokens.extend(16 + ord(character) for character in message["content"])
            tokens.append(2)
        if add_generation_prompt:
            tokens.append(5)
        return tokens


class RepairSFTReloadTests(unittest.TestCase):
    def setUp(self):
        legacy.ReloadEvidenceTests.setUp(self)
        self.tokenizer = Tokenizer()
        self.record = {
            "episode_id": "episode-train", "task_id": "mbpp:601", "split": "train",
            "fixture": False, "episode_weight": 1, "target_turn": 1,
            "source_episode_sha256": "9" * 64,
            "messages": [
                {"role": "system", "content": "Read the public context. " * 15},
                {"role": "user", "content": "Return the input incremented by one."},
                {"role": "assistant", "content": "def add_one(x): return x"},
                {"role": "user", "content": "Public test: failed."},
                {"role": "assistant", "content": "def add_one(x): return x + 1"},
            ],
        }
        self.config["sft_variant"] = VARIANT
        self.config["sft"]["max_length"] = 1024
        prepared, _ = prepare_repair_sft_rows([self.record], self.tokenizer, 1024)
        self.prepared = prepared[0]
        sequence = self.prepared["input_ids"]
        context = sequence[:min(len(sequence) - 1, 256)]
        target = sequence[len(context)]
        self.metadata["sft_variant"] = VARIANT
        self.metadata["chat_template_sha256"] = hashlib.sha256(self.tokenizer.get_chat_template().encode()).hexdigest()
        self.metadata["probes"] = [{
            "tensor_key": "probe_0", "sample_id": self.record["episode_id"], "split": "train",
            "episode_id": self.record["episode_id"], "task_id": self.record["task_id"],
            "source_episode_sha256": self.record["source_episode_sha256"],
            "source_sequence_sha256": canonical_sha256(sequence),
            "source_labels_sha256": canonical_sha256(self.prepared["labels"]),
            "input_ids": context, "attention_mask": [1] * len(context),
            "source_sequence_length": len(sequence), "target_token_id": target,
            "vocab_size": 512, "logit_token_ids": sorted({0, target, 511}),
        }]
        self.snapshot_file = self.root / "repair_inputs" / "contract.json"
        self.snapshot_file.parent.mkdir()
        self.snapshot_file.write_text("{}")
        self.trained.update(
            sft_variant=VARIANT, chat_template_sha256=self.metadata["chat_template_sha256"],
            repair_sft={"input_snapshot": {"repair_inputs/contract.json": file_sha256(self.snapshot_file)}},
            consumed_ids={"train": [self.record["episode_id"]], "dev": ["dev-used"]},
        )
        self.trained["trainable_parameters"]["after_sha256"] = dict(self.fingerprints)
        self.run["identity"].update(sft_variant=VARIANT, repair_sft=copy.deepcopy(self.trained["repair_sft"]))
        self.persist()

    def persist(self):
        self.trained["config_sha256"] = canonical_sha256(self.config)
        self.metadata["config_sha256"] = self.trained["config_sha256"]
        self.run["identity"]["config_sha256"] = self.trained["config_sha256"]
        self.run["run_identity"] = canonical_sha256(self.run["identity"])
        legacy.ReloadEvidenceTests.persist(self)
        if "sft_variant" in self.metadata:
            descriptor = dict(self.trained["reload_probe"])
            descriptor.pop("binding_sha256")
            descriptor["sft_variant"] = self.metadata["sft_variant"]
            self.trained["reload_probe"] = bind_reload_probe(descriptor, self.trained["model_artifact_identity"])
            self.write_reports()

    def write_reports(self):
        legacy.ReloadEvidenceTests.write_reports(self)

    def source_loader(self, records=None):
        return patch(
            "posttrainlab.repair_training.validate_repair_training_lineage",
            return_value=(records if records is not None else [self.record],
                          {self.snapshot_file: file_sha256(self.snapshot_file)}),
        )

    def report(self):
        report = legacy.ReloadEvidenceTests.report(self)
        probe = self.metadata["probes"][0]
        report.update(sft_variant=VARIANT, repair_token_reconstruction_verified=True)
        report["comparison"][0].update(
            sample_id=probe["sample_id"], input_tokens=len(probe["input_ids"]),
            selected_logits=len(probe["logit_token_ids"]),
        )
        return report

    def test_repair_preflight_revalidates_source_and_retains_tracked_snapshot(self):
        with self.source_loader() as source:
            plan = _preflight(self.path, "cpu", "float32")
        source.assert_called_once_with(self.root, self.trained, self.run["identity"])
        self.assertEqual(plan["sft_variant"], VARIANT)
        self.assertEqual(plan["repair_records"], [self.record])
        self.assertIn(self.snapshot_file, plan["tracked"])

    def test_all_variants_rebound_to_single_cannot_hide_repair_lineage(self):
        for value in (self.config, self.trained, self.metadata, self.run["identity"]):
            value["sft_variant"] = "admitted_single_turn"
        self.persist()  # Rebind config, probe files, descriptor and launch hashes.
        with self.source_loader() as source:
            with self.assertRaisesRegex(ValueError, "repair.*downgraded"):
                _preflight(self.path, "cpu", "float32")
            with self.assertRaisesRegex(ValueError, "repair.*downgraded"):
                _adapter_from_run(self.path, self.config["model"])
        source.assert_not_called()

    def test_deleted_lineage_cannot_hide_an_existing_repair_snapshot(self):
        for value in (self.config, self.trained, self.metadata, self.run["identity"]):
            value["sft_variant"] = "admitted_single_turn"
        self.trained.pop("repair_sft")
        self.run["identity"].pop("repair_sft")
        self.persist()
        with self.assertRaisesRegex(ValueError, "repair.*snapshot.*downgraded"):
            _preflight(self.path, "cpu", "float32")
        with self.assertRaisesRegex(ValueError, "repair.*snapshot.*downgraded"):
            _adapter_from_run(self.path, self.config["model"])

    def test_missing_or_unknown_variant_never_defaults_a_repair_artifact(self):
        for name in ("config", "result", "identity", "probe"):
            value = {"config": self.config, "result": self.trained,
                     "identity": self.run["identity"], "probe": self.metadata}[name]
            for variant in (None, "unrecognized"):
                with self.subTest(name=name, variant=variant):
                    value.pop("sft_variant", None)
                    if variant is not None:
                        value["sft_variant"] = variant
                    self.persist()
                    with self.assertRaisesRegex(ValueError, "variant|config"):
                        _preflight(self.path, "cpu", "float32")
                    value["sft_variant"] = VARIANT
                    self.persist()

    def test_descriptor_must_explicitly_bind_repair_variant(self):
        descriptor = dict(self.trained["reload_probe"])
        descriptor.pop("binding_sha256")
        descriptor.pop("sft_variant")
        self.trained["reload_probe"] = bind_reload_probe(descriptor, self.trained["model_artifact_identity"])
        self.write_reports()
        with self.assertRaisesRegex(ValueError, "probe variant"):
            _preflight(self.path, "cpu", "float32")

    def test_launch_lineage_must_equal_the_actual_trainer_lineage(self):
        self.run["identity"]["repair_sft"]["unexpected"] = True
        self.persist()
        with self.assertRaisesRegex(ValueError, "launch lineage"):
            _preflight(self.path, "cpu", "float32")

    def test_probe_source_episode_and_task_are_rechecked_after_source_validation(self):
        for field in ("episode_id", "task_id", "source_episode_sha256"):
            with self.subTest(field=field):
                altered = copy.deepcopy(self.record)
                altered[field] = "0" * 64
                with self.source_loader([altered]), self.assertRaisesRegex(ValueError, "source episode"):
                    _preflight(self.path, "cpu", "float32")

    def test_probe_parameters_must_equal_the_final_optimizer_fingerprints(self):
        self.trained["trainable_parameters"]["after_sha256"] = dict.fromkeys(self.fingerprints, "0" * 64)
        self.persist()
        with self.assertRaisesRegex(ValueError, "final optimizer"):
            _preflight(self.path, "cpu", "float32")

    def test_saved_tokenizer_rebuild_checks_the_full_sequence_beyond_probe_context(self):
        plan = {"trained": self.trained, "metadata": self.metadata, "repair_records": [self.record]}
        self.assertGreater(len(self.prepared["input_ids"]), 256)
        _verify_repair_probe_tokens(plan, self.tokenizer)
        altered = copy.deepcopy(self.record)
        altered["messages"][-1]["content"] += " # changed after bounded probe"
        altered_rows, _ = prepare_repair_sft_rows([altered], self.tokenizer, 1024)
        self.assertEqual(altered_rows[0]["input_ids"][:257], self.prepared["input_ids"][:257])
        plan["repair_records"] = [altered]
        with self.assertRaisesRegex(ValueError, "full tokens, labels or bounded prefix"):
            _verify_repair_probe_tokens(plan, self.tokenizer)

    def test_reconstruction_rejects_a_rebound_mask_or_probe_prefix(self):
        original = copy.deepcopy(self.metadata["probes"][0])
        plan = {"trained": self.trained, "metadata": self.metadata, "repair_records": [self.record]}
        labels = list(self.prepared["labels"])
        labels[1] = self.prepared["input_ids"][1]  # Falsely supervise context.
        for field, value in (("source_labels_sha256", canonical_sha256(labels)),
                             ("input_ids", [0] + original["input_ids"][1:]),
                             ("target_token_id", 0)):
            with self.subTest(field=field):
                self.metadata["probes"][0] = {**original, field: value}
                with self.assertRaisesRegex(ValueError, "full tokens, labels or bounded prefix"):
                    _verify_repair_probe_tokens(plan, self.tokenizer)

    def test_downstream_report_requires_matching_variant_and_token_reconstruction(self):
        path = self.root / "reload.json"
        for field, value in (("sft_variant", "admitted_single_turn"),
                             ("repair_token_reconstruction_verified", False)):
            with self.subTest(field=field):
                report = self.report()
                report[field] = value
                path.write_text(json.dumps(report))
                with self.source_loader(), self.assertRaisesRegex(ValueError, "variant|reconstruction"):
                    validate_sft_reload_evidence(self.path, path)
        path.write_text(json.dumps(self.report()))
        with self.source_loader():
            identity, tracked = validate_sft_reload_evidence(self.path, path)
        self.assertEqual(identity["sft_variant"], VARIANT)
        self.assertTrue(identity["repair_token_reconstruction_verified"])
        self.assertIn(self.snapshot_file, tracked)

    def test_generation_requires_reload_and_preserves_repair_variant(self):
        generation = {"model": self.config["model"], "runtime": {"device": "cpu", "dtype": "float32"},
                      "sft_run": str(self.path)}
        with self.assertRaisesRegex(ValueError, "repair SFT.*reload evidence"):
            _generation_adapter(generation, self.root / "generation.json")
        generation["sft_reload"] = str(self.root / "reload.json")
        reload_identity = {"runtime": generation["runtime"], "sft_variant": VARIANT}
        with patch("posttrainlab.reload.validate_sft_reload_evidence", return_value=(reload_identity, {})):
            _, metadata, _ = _generation_adapter(generation, self.root / "generation.json")
        self.assertEqual(metadata["sft_variant"], VARIANT)
        self.assertEqual(metadata["reload_verification"]["sft_variant"], VARIANT)
        reload_identity["sft_variant"] = "admitted_single_turn"
        with patch("posttrainlab.reload.validate_sft_reload_evidence", return_value=(reload_identity, {})):
            with self.assertRaisesRegex(ValueError, "variant"):
                _generation_adapter(generation, self.root / "generation.json")

    def test_legacy_missing_variant_is_compatible_only_without_repair_evidence(self):
        for value in (self.config, self.trained, self.metadata, self.run["identity"]):
            value.pop("sft_variant", None)
        self.trained.pop("repair_sft")
        self.run["identity"].pop("repair_sft")
        for field in ("episode_id", "task_id", "source_episode_sha256", "source_sequence_sha256", "source_labels_sha256"):
            self.metadata["probes"][0].pop(field)
        self.snapshot_file.unlink()
        self.snapshot_file.parent.rmdir()
        self.persist()
        with patch("posttrainlab.repair_training.validate_repair_training_lineage") as source:
            plan = _preflight(self.path, "cpu", "float32")
        source.assert_not_called()
        self.assertEqual(plan["sft_variant"], "admitted_single_turn")
        self.assertIsNone(plan["repair_records"])
        self.assertEqual(_sft_variant({}), "admitted_single_turn")

    def test_reload_report_must_not_write_into_its_repair_input_snapshot(self):
        with self.assertRaisesRegex(ValueError, "immutable input artifacts"):
            _protect_output(self.path, self.snapshot_file.parent / "reload.json", None)


if __name__ == "__main__":
    unittest.main()
