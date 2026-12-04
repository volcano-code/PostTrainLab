"""TRAIN-only reward admission; no candidate Python is run in this test suite."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.ingestion import import_mbpp
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.rl_data import load_rl_bundle, preflight_rl_tasks, prepare_fixture_rl_tasks, prepare_rl_tasks, rl_bundle_files

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def protocol():
    return json.loads((ROOT / "configs/mbpp_code_eval_v1.json").read_text())


def rehash(path, field):
    value = json.loads(path.read_text())
    value.pop(field, None)
    value[field] = canonical_sha256(value)
    write_json(path, value)
    return value


class RLDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = json.loads((ROOT / "configs/datasets/mbpp_sanitized.json").read_text())
        rows = [{"task_id": i, "prompt": f"Return a value for task {i}.",
                 "code": f"def solve_{i}(x):\n    return x + {i}\n",
                 "test_list": [f"assert solve_{i}(1) == {i + 1}", f"assert solve_{i}(2) == {i + 2}"],
                 "test_imports": [], "source_file": "software-unit-source"}
                for i in (11, 511, 601, 602, 603)]
        # Actual candidate name deliberately shadows a host pure builtin.
        rows[3].update(code="def sum(a, b):\n    return a + b\n", test_list=["assert sum(2, 4) == 6"])
        raw = self.root / "raw.json"
        write_json(raw, rows)
        source.update(sha256=file_sha256(raw), expected_records=5,
                      expected_split_counts={"train": 3, "dev": 1, "test": 1, "prompt": 0})
        self.admitted = self.root / "admitted"
        result = import_mbpp(raw, self.admitted, source)
        self.assertTrue(result["ok"], result)
        self.admission = self.admitted / "admission_manifest.json"
        self.protocol = self.root / "protocol.json"
        write_json(self.protocol, protocol())
        self.output = self.root / "bundle"

    def prepare(self):
        result = prepare_rl_tasks(self.admission, self.protocol, self.output)
        self.assertTrue(result["ok"], result)
        return result

    def test_freezes_complete_train_without_opening_missing_heldout_contents(self):
        admission = json.loads(self.admission.read_text())
        for split in ("dev", "test"):
            (self.admitted / f"{split}.jsonl").unlink()
            (self.admitted / "verifiers" / f"{split}.jsonl").unlink()
        manifest = self.prepare()
        loaded, public, private = load_rl_bundle(self.output / "rl_manifest.json")
        self.assertEqual(loaded, manifest)
        self.assertEqual(manifest["task_count"], 3)
        self.assertEqual(manifest["task_ids"], ["mbpp:601", "mbpp:602", "mbpp:603"])
        self.assertTrue(manifest["train_only"])
        self.assertFalse(manifest["dev_content_consumed"])
        self.assertFalse(manifest["test_content_consumed"])
        self.assertFalse(manifest["model_quality_evaluated"])
        for split in ("dev", "test"):
            self.assertEqual(manifest["unconsumed_splits"][split]["sha256"], admission["output_files"][f"{split}.jsonl"]["sha256"])
            self.assertFalse(manifest["unconsumed_splits"][split]["content_consumed"])
        for task in public:
            self.assertEqual(set(task), {"task_id", "task_family", "split", "prompt", "task_sha256"})
            self.assertNotIn("return x +", task["prompt"])
            self.assertNotIn("assert solve_", task["prompt"])
        self.assertEqual(private[1]["candidate_names"], ["sum"])
        self.assertEqual(manifest["protocol"]["candidate_name_resolution"], "frozen-public-signatures-first-v1")

    def test_readonly_preflight_shares_full_validation_and_writes_no_files(self):
        for split in ("dev", "test"):
            (self.admitted / f"{split}.jsonl").unlink()
            (self.admitted / "verifiers" / f"{split}.jsonl").unlink()
        before = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        result = preflight_rl_tasks(self.admission, self.protocol)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["task_ids"], ["mbpp:601", "mbpp:602", "mbpp:603"])
        self.assertEqual(result["task_count"], 3)
        self.assertFalse(result["dev_content_consumed"])
        self.assertFalse(result["test_content_consumed"])
        self.assertEqual(set(result["tracked_sha256"]), {str(self.admission), str(self.protocol),
                         str(self.admitted / "train.jsonl"), str(self.admitted / "verifiers/train.jsonl")})
        self.assertNotIn("assert solve", json.dumps(result))
        self.assertEqual(before, {path.relative_to(self.root): path.read_bytes()
                                 for path in self.root.rglob("*") if path.is_file()})
        manifest = self.prepare()
        self.assertEqual(result["source_split_sha256"], manifest["source_split_sha256"])
        self.assertEqual(result["source_verifiers_sha256"], manifest["source_verifiers_sha256"])

    def test_readonly_preflight_rejects_changed_verifier_without_emission(self):
        path = self.admitted / "verifiers/train.jsonl"
        path.write_bytes(path.read_bytes() + b"{}\n")
        result = preflight_rl_tasks(self.admission, self.protocol)
        self.assertFalse(result["ok"])
        self.assertFalse(self.output.exists())

    def test_public_loader_never_opens_private_verifiers(self):
        self.prepare()
        (self.output / "verifiers.jsonl").unlink()
        manifest, public, private = load_rl_bundle(self.output / "rl_manifest.json", include_private=False)
        self.assertEqual(manifest["task_count"], len(public))
        self.assertIsNone(private)
        with self.assertRaises(OSError):
            load_rl_bundle(self.output / "rl_manifest.json")

    def test_existing_output_never_overwritten(self):
        self.prepare()
        before = (self.output / "rl_manifest.json").read_bytes()
        self.assertFalse(prepare_rl_tasks(self.admission, self.protocol, self.output)["ok"])
        self.assertEqual((self.output / "rl_manifest.json").read_bytes(), before)

    def test_changed_source_or_train_verifiers_fail_without_output(self):
        for name in ("train.jsonl", "verifiers/train.jsonl"):
            with self.subTest(name=name):
                path = self.admitted / name
                before = path.read_bytes()
                path.write_bytes(before + b"{}\n")
                result = prepare_rl_tasks(self.admission, self.protocol, self.output)
                self.assertFalse(result["ok"])
                self.assertIn("fingerprint", result["errors"][0])
                self.assertFalse(self.output.exists())
                path.write_bytes(before)

    def test_admission_selfhash_license_attribution_and_source_are_validated(self):
        original = json.loads(self.admission.read_text())
        mutations = [("selfhash", lambda m: m.update(manifest_id="0" * 64), False),
                     ("license", lambda m: m["source"].update(license="UNKNOWN"), True),
                     ("source", lambda m: m["source"].update(url="https://example.invalid/raw"), True),
                     ("attribution", lambda m: m.update(attribution={}), True)]
        for label, mutate, recompute in mutations:
            with self.subTest(label=label):
                value = copy.deepcopy(original)
                mutate(value)
                write_json(self.admission, value)
                if recompute:
                    rehash(self.admission, "manifest_id")
                self.assertFalse(prepare_rl_tasks(self.admission, self.protocol, self.output)["ok"])
        write_json(self.admission, original)

    def test_relabelled_test_id_never_enters_training_even_with_new_hashes(self):
        path = self.admitted / "train.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0].update(id="mbpp:11", upstream_task_id=11)
        write_jsonl(path, rows)
        private_path = self.admitted / "verifiers/train.jsonl"
        private = [json.loads(line) for line in private_path.read_text().splitlines()]
        private[0].update(id="mbpp:11", task_id=11)
        write_jsonl(private_path, private)
        admission = json.loads(self.admission.read_text())
        for relative in ("train.jsonl", "verifiers/train.jsonl"):
            admission["output_files"][relative]["sha256"] = file_sha256(self.admitted / relative)
        write_json(self.admission, admission)
        rehash(self.admission, "manifest_id")
        result = prepare_rl_tasks(self.admission, self.protocol, self.output)
        self.assertFalse(result["ok"])
        self.assertIn("TRAIN", result["errors"][0])

    def test_heldout_alias_to_consumed_train_file_is_rejected_without_opening(self):
        value = json.loads(self.admission.read_text())
        value["output_files"]["verifiers/dev.jsonl"] = {**value["output_files"]["train.jsonl"], "role": "verifier", "split": "dev"}
        write_json(self.admission, value)
        rehash(self.admission, "manifest_id")
        result = prepare_rl_tasks(self.admission, self.protocol, self.output)
        self.assertFalse(result["ok"])

    def test_missing_resolution_protocol_and_unsupported_verifier_fail(self):
        configuration = protocol()
        configuration.pop("candidate_name_resolution")
        write_json(self.protocol, configuration)
        result = prepare_rl_tasks(self.admission, self.protocol, self.output)
        self.assertFalse(result["ok"])
        self.assertIn("candidate name resolution", result["errors"][0])
        write_json(self.protocol, protocol())
        path = self.admitted / "verifiers/train.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["test_list"] = ["assert (lambda: solve_601(1))() == 602"]
        write_jsonl(path, rows)
        manifest = json.loads(self.admission.read_text())
        manifest["output_files"]["verifiers/train.jsonl"]["sha256"] = file_sha256(path)
        write_json(self.admission, manifest)
        rehash(self.admission, "manifest_id")
        result = prepare_rl_tasks(self.admission, self.protocol, self.output)
        self.assertFalse(result["ok"])

    def test_private_names_and_task_schema_remain_frozen_even_when_rehashed(self):
        self.prepare()
        path = self.output / "verifiers.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["candidate_names"] = ["sum"]
        write_jsonl(path, rows)
        manifest_path = self.output / "rl_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"]["verifiers.jsonl"]["sha256"] = file_sha256(path)
        write_json(manifest_path, manifest)
        rehash(manifest_path, "bundle_id")
        with self.assertRaisesRegex(ValueError, "candidate names"):
            load_rl_bundle(manifest_path)

    def test_bundle_and_consumed_inputs_are_tracked_without_heldout_paths(self):
        manifest = self.prepare()
        tracked = rl_bundle_files(self.output / "rl_manifest.json", manifest)
        self.assertEqual({path.name for path in tracked}, {"rl_manifest.json", "public_tasks.jsonl", "verifiers.jsonl"})
        for path, digest in tracked.items():
            self.assertEqual(file_sha256(path), digest)
        (self.output / "public_tasks.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            load_rl_bundle(self.output / "rl_manifest.json")

    def test_manifest_change_between_load_and_raw_hash_binding_is_rejected(self):
        original = self.prepare()
        path = self.output / "rl_manifest.json"
        changed = copy.deepcopy(original)
        changed["protocol"]["generation"]["seed"] += 1
        changed["protocol_sha256"] = canonical_sha256(changed["protocol"])
        write_json(path, changed)
        rehash(path, "bundle_id")
        # The replacement is itself a valid bundle with the same task files.
        current, _, _ = load_rl_bundle(path)
        self.assertNotEqual(current["bundle_id"], original["bundle_id"])
        with self.assertRaisesRegex(ValueError, "between validation and input binding"):
            rl_bundle_files(path, original)
        (self.output / "public_tasks.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "files changed"):
            rl_bundle_files(path, current)

    def test_signature_derivation_does_not_execute_reference_defaults(self):
        fixture = [{"task_id": "fixture:no-host", "description": "Return one.",
                    "reference": "@open('/bad', 'w')\ndef solve(x=__import__('os').system('false')) -> hidden:\n    raise RuntimeError('SECRET')\n",
                    "test_list": ["assert solve(2) == 1"], "test_imports": []}]
        manifest = prepare_fixture_rl_tasks(self.output, fixture, protocol=protocol())
        self.assertTrue(manifest["fixture"])
        with self.assertRaisesRegex(ValueError, "allow_fixture"):
            load_rl_bundle(self.output / "rl_manifest.json")
        _, public, private = load_rl_bundle(self.output / "rl_manifest.json", allow_fixture=True)
        self.assertIn("def solve(x=...):", public[0]["prompt"])
        for forbidden in ("SECRET", "__import__", "hidden", "@open"):
            self.assertNotIn(forbidden, public[0]["prompt"])
        self.assertEqual(private[0]["candidate_names"], ["solve"])

    def test_inputs_mutating_during_preparation_fail_before_emission(self):
        with patch("posttrainlab.rl_data._input_changes", return_value=["changed"]):
            result = prepare_rl_tasks(self.admission, self.protocol, self.output)
        self.assertFalse(result["ok"])
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
