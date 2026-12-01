"""Adversarial config validation and reproducible run-plan identity tests."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab.provenance import build_run_manifest, validate_config


def valid_config() -> dict:
    return {
        "schema_version": 1,
        "model": {
            "id": "Qwen/Qwen3-1.7B",
            "revision": "a" * 40,
            "license": "Apache-2.0",
            "trust_remote_code": False,
        },
        "training": {"backend": "trl", "version": "1.19.0", "method": "grpo", "loss_type": "grpo"},
        "resources": {
            "gpu_count": 1,
            "max_sequence_tokens": 1024,
            "max_new_tokens": 256,
            "rollout_group_size": 4,
            "max_tool_calls": 4,
        },
        "seed": 42,
        "allowed_data_licenses": ["CC0-1.0"],
    }


def valid_protocol() -> dict:
    return {"schema_version": 1, "attempts_per_task": 1, "split": "test", "max_new_tokens": 256}


class ConfigValidationTests(unittest.TestCase):
    def test_valid_profile_accepted(self) -> None:
        self.assertEqual(validate_config(valid_config()), [])

    def test_nonobject_or_malformed_nested_sections_rejected_without_crash(self) -> None:
        for value in (None, [], "config", 1):
            with self.subTest(value=value):
                self.assertTrue(validate_config(value))
        for section in ("model", "training", "resources"):
            for value in (None, [], "object", True):
                with self.subTest(section=section, value=value):
                    config = valid_config()
                    config[section] = value
                    self.assertTrue(validate_config(config))

    def test_unhashable_enum_values_rejected_without_crash(self) -> None:
        for field in ("method", "loss_type"):
            for value in ([], {}):
                with self.subTest(field=field, value=value):
                    config = valid_config()
                    config["training"][field] = value
                    self.assertTrue(validate_config(config))

    def test_model_revision_must_be_immutable_commit(self) -> None:
        for value in ("main", "v1.0", "a" * 39, "g" * 40, None, []):
            with self.subTest(value=value):
                config = valid_config()
                config["model"]["revision"] = value
                self.assertTrue(validate_config(config))

    def test_model_identifier_requires_nonempty_owner_and_name(self) -> None:
        for value in ("/", "owner/", "/model", "owner/ ", "owner/model/extra"):
            with self.subTest(value=value):
                config = valid_config()
                config["model"]["id"] = value
                self.assertTrue(validate_config(config))

    def test_schema_and_resource_integers_do_not_accept_booleans_or_floats(self) -> None:
        for value in (True, 1.0, "1"):
            with self.subTest(schema=value):
                config = valid_config()
                config["schema_version"] = value
                self.assertTrue(validate_config(config))
        for field in valid_config()["resources"]:
            for value in (True, 1.0, "1", None, [], 0, -1):
                with self.subTest(field=field, value=value):
                    config = valid_config()
                    config["resources"][field] = value
                    self.assertTrue(validate_config(config))
        for value in (True, 0.0, -1, None):
            with self.subTest(seed=value):
                config = valid_config()
                config["seed"] = value
                self.assertTrue(validate_config(config))

    def test_async_requires_two_gpus_and_bad_gpu_types_never_crash(self) -> None:
        config = valid_config()
        config["training"]["method"] = "async_grpo"
        self.assertTrue(validate_config(config))
        config["resources"]["gpu_count"] = 2
        self.assertEqual(validate_config(config), [])
        for value in (None, [], {}, "2", True):
            with self.subTest(value=value):
                config["resources"]["gpu_count"] = value
                self.assertTrue(validate_config(config))

    def test_generation_budget_leaves_prompt_room(self) -> None:
        config = valid_config()
        config["resources"]["max_new_tokens"] = config["resources"]["max_sequence_tokens"]
        self.assertTrue(validate_config(config))


class RunManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = valid_config()
        self.protocol = valid_protocol()
        self.code_revision = "b" * 40

    def write_data(self, name: str = "data.jsonl", *, fixture: bool = False,
                   synthetic: bool = True, answer: str = "A") -> Path:
        records = [
            {
                "id": f"example-{split}", "task_family": "reasoning", "split": split,
                "prompt": f"Question unique to {split}", "answer": answer,
                "source": {"uri": "https://example.org/data", "revision": "v1", "license": "CC0-1.0"},
                "synthetic": synthetic, "fixture": fixture,
            }
            for split in ("train", "dev", "test")
        ]
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path

    def build(self, data: Path, **kwargs: object) -> dict:
        return build_run_manifest(self.config, [data], self.protocol, self.code_revision, **kwargs)

    def test_generated_training_data_is_admitted_without_fixture_override(self) -> None:
        report = self.build(self.write_data(synthetic=True, fixture=False))
        self.assertTrue(report["ok"], report.get("errors"))
        self.assertEqual(report["data_audit"]["synthetic_records"], 3)
        self.assertEqual(report["data_audit"]["fixture_records"], 0)
        self.assertEqual(report["evidence_level"], "admitted_inputs")
        self.assertEqual(report["status"], "planned")
        self.assertFalse(report["training_executed"])
        self.assertFalse(report["gpu_compatibility_verified"])

    def test_explicit_fixture_is_blocked_unless_overridden_regardless_of_synthetic(self) -> None:
        for synthetic in (False, True):
            with self.subTest(synthetic=synthetic):
                data = self.write_data(fixture=True, synthetic=synthetic)
                self.assertFalse(self.build(data)["ok"])
                report = self.build(data, allow_fixture=True)
                self.assertTrue(report["ok"], report.get("errors"))
                self.assertIn("fixture", report["evidence_level"])
                self.assertFalse(report["training_executed"])

    def test_dirty_code_and_mutable_or_wrong_type_revision_rejected(self) -> None:
        data = self.write_data(synthetic=False)
        self.assertFalse(self.build(data, dirty=True)["ok"])
        for revision in ("main", "abc", None, [], True):
            with self.subTest(revision=revision):
                report = build_run_manifest(self.config, [data], self.protocol, revision)
                self.assertFalse(report["ok"])

    def test_protocol_requires_integer_version_and_one_integer_attempt(self) -> None:
        data = self.write_data(synthetic=False)
        for field in ("schema_version", "attempts_per_task"):
            for value in (True, 1.0, "1", None, [], 2):
                with self.subTest(field=field, value=value):
                    protocol = valid_protocol()
                    protocol[field] = value
                    report = build_run_manifest(self.config, [data], protocol, self.code_revision)
                    self.assertFalse(report["ok"])

    def test_all_three_partitions_are_required(self) -> None:
        data = self.write_data(synthetic=False)
        lines = data.read_text(encoding="utf-8").splitlines()
        data.write_text(lines[0] + "\n", encoding="utf-8")
        report = self.build(data)
        self.assertFalse(report["ok"])
        self.assertTrue(any("dev" in error for error in report["errors"]))
        self.assertTrue(any("test" in error for error in report["errors"]))

    def test_manifest_identity_is_location_independent_and_changes_with_evidence(self) -> None:
        first_data = self.write_data("first.jsonl", synthetic=False)
        copied_data = self.root / "copied.jsonl"
        copied_data.write_bytes(first_data.read_bytes())
        first = self.build(first_data)
        repeated = self.build(first_data)
        copied = self.build(copied_data)
        self.assertTrue(first["ok"], first.get("errors"))
        self.assertEqual(first["manifest_id"], repeated["manifest_id"])
        self.assertEqual(first["manifest_id"], copied["manifest_id"])
        changed_data = self.write_data("changed.jsonl", synthetic=False, answer="B")
        self.assertNotEqual(first["manifest_id"], self.build(changed_data)["manifest_id"])
        changed_protocol = copy.deepcopy(self.protocol)
        changed_protocol["max_new_tokens"] = 128
        changed = build_run_manifest(self.config, [first_data], changed_protocol, self.code_revision)
        self.assertTrue(changed["ok"], changed.get("errors"))
        self.assertNotEqual(first["manifest_id"], changed["manifest_id"])


if __name__ == "__main__":
    unittest.main()
