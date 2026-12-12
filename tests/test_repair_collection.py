"""TRAIN collector bindings. No model loading or external data downloads."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab import repair_collection as collection
from posttrainlab.ingestion import import_mbpp
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.rl_data import prepare_rl_tasks

ROOT = Path(__file__).resolve().parents[1]


class RepairCollectionTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"mbpp:{n}" for n in range(601, 720)]
        self.pilot = json.loads((ROOT / "configs/qwen35_2b_sft_pilot.json").read_text())
        self.trainer = {
            "global_step": 16, "admitted_ids": {"train": self.ids},
            "consumed_ids": {"train": self.ids[:64]},
            "cost": {"example_exposures": {"train": dict.fromkeys(self.ids[:64], 1)},
                     "forwards": {"train": {"examples": 64, "batches": 64,
                                            "input_tokens": 200, "supervised_tokens": 111}}},
        }

    def test_only_examples_in_optimizer_forwards_count(self):
        exposed = collection._exposures(self.trainer, self.ids, self.pilot["sft"])
        self.assertEqual(len(exposed), 64)
        self.assertEqual(exposed["mbpp:664"], 1)
        self.assertNotIn("mbpp:665", exposed)
        self.assertEqual(len(set(self.ids) - exposed.keys()), 55)

    def test_inconsistent_or_out_of_scope_exposures_fail(self):
        for case in ("canary", "population", "duplicate", "foreign", "boolean", "partial", "zero_loss"):
            trainer = copy.deepcopy(self.trainer)
            counts = trainer["cost"]["example_exposures"]["train"]
            if case == "canary":
                trainer["global_step"] = 1
            elif case == "population":
                trainer["admitted_ids"]["train"].reverse()
            elif case == "duplicate":
                trainer["consumed_ids"]["train"].append("mbpp:601")
            elif case == "foreign":
                trainer["consumed_ids"]["train"][0] = "mbpp:974"
                counts["mbpp:974"] = counts.pop("mbpp:601")
            elif case == "boolean":
                counts["mbpp:601"] = True
            elif case == "partial":
                trainer["cost"]["forwards"]["train"]["examples"] = 63
            else:
                trainer["cost"]["forwards"]["train"]["supervised_tokens"] = 0
            with self.subTest(case=case), self.assertRaises(ValueError):
                collection._exposures(trainer, self.ids, self.pilot["sft"])

    def test_train_rebuild_needs_no_heldout_files_and_detects_resealed_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = json.loads((ROOT / "configs/datasets/mbpp_sanitized.json").read_text())
            raw = root / "input.json"
            raw.write_text(json.dumps([
                {"task_id": i, "prompt": f"Return {i} for task {i}.",
                 "code": f"def value_{i}():\n    return {i}\n",
                 "test_list": [f"assert value_{i}() == {i}"], "test_imports": [], "source_file": "software-unit-source"}
                for i in (11, 511, 601)]))
            source.update(sha256=file_sha256(raw), expected_records=3,
                          expected_split_counts={"train": 1, "dev": 1, "test": 1, "prompt": 0})
            admitted = root / "admitted"
            result = import_mbpp(raw, admitted, source)
            self.assertTrue(result["ok"], result)
            for split in ("dev", "test"):
                (admitted / f"{split}.jsonl").unlink()
                (admitted / "verifiers" / f"{split}.jsonl").unlink()
            admission = admitted / "admission_manifest.json"
            protocol = ROOT / "configs/mbpp_code_eval_v1.json"
            snapshot = root / "source/rl_manifest.json"
            manifest = prepare_rl_tasks(admission, protocol, snapshot.parent)
            self.assertTrue(manifest["ok"])
            result, tracked = collection._rebuild_source(admission, protocol, snapshot)
            self.assertEqual(result["task_ids"], ["mbpp:601"])
            self.assertIn(admitted / "train.jsonl", tracked)
            self.assertIn(admitted / "verifiers/train.jsonl", tracked)
            manifest.pop("bundle_id")
            manifest["files"]["public_tasks.jsonl"]["sha256"] = "a" * 64
            manifest["bundle_id"] = canonical_sha256(manifest)
            snapshot.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "TRAIN"):
                collection._rebuild_source(admission, protocol, snapshot)

    def test_rejects_substituted_admission_before_following_config(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            admission = root / "admission.json"
            admission.write_text("{}")
            with self.assertRaisesRegex(ValueError, "admission"):
                collection.validate_collector({}, root / "untrusted", admission, root / "run")

    def test_policy_must_match_entire_verified_adapter_and_configuration(self):
        config = json.loads((ROOT / "configs/qwen35_2b_repair_generation.json").read_text())
        adapter = {"training_method": "sft", "sft_variant": "admitted_single_turn",
                   "sha256": "a" * 64, "chat_template_sha256": "c" * 64,
                   "reload_verification": {"reload_report_sha256": "b" * 64}}
        policy = {"adapter": adapter, "training_stage": "sft", "config_sha256": "d" * 64,
                  "kind": "huggingface", "model_id": config["model"]["id"],
                  "model_revision": config["model"]["revision"],
                  "chat_template_sha256": "c" * 64, "runtime": config["runtime"],
                  "generation_config": config["generation"]}
        collection._check_policy(policy, config, "d" * 64, adapter)
        for changes in ({"adapter": {**adapter, "reload_verification": {}}},
                        {"chat_template_sha256": "a" * 64}, {"training_stage": "base"},
                        {"config_sha256": "e" * 64}, {"generation_config": {}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                collection._check_policy({**policy, **changes}, config, "d" * 64, adapter)
