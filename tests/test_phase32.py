"""Offline checks of the frozen Phase 3.2 study, never an accelerator test."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from posttrainlab.phase32 import STUDY_PATH, build_plan
from posttrainlab.provenance import canonical_sha256, file_sha256


ROOT = Path(__file__).resolve().parents[1]


class Phase32PlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.study = json.loads((ROOT / STUDY_PATH).read_text())
        # No downloaded data, test task files, model weights or training dependencies.
        for relative in [STUDY_PATH, *self.study["inputs_sha256"]]:
            dest = self.root / relative
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes((ROOT / relative).read_bytes())

    def test_package_and_build_metadata_agree(self):
        import tomllib
        import posttrainlab
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(posttrainlab.__version__, metadata["project"]["version"])

    def test_plan_requires_metadata_only_and_never_claims_results(self):
        plan = build_plan(self.root)
        self.assertEqual(plan.pop("plan_id"), canonical_sha256(plan))
        self.assertEqual(plan["status"], "planned")
        self.assertTrue(plan["ok"])
        for field in ("test_contents_opened", "gpu_compatibility_verified",
                      "training_executed", "model_quality_evaluated"):
            self.assertIs(plan[field], False)
        self.assertEqual(plan["canary"]["max_steps"], 1)
        self.assertFalse(plan["canary"]["reuse_adapter"])
        self.assertEqual(plan["split_counts"], {"train": 119, "dev": 42, "test": 257})
        for relative, sha in self.study["inputs_sha256"].items():
            self.assertEqual(plan["inputs_sha256"][relative], file_sha256(self.root / relative))
            self.assertEqual(sha, plan["inputs_sha256"][relative])

    def test_single_device_budget_and_shared_first_generation(self):
        plan = build_plan(self.root)
        budget = plan["generation_upper_bounds"]
        self.assertEqual({name: row["sequences"] for name, row in budget.items()}, {
            "base_sft_dev": 84, "base_sft_test": 514, "four_policy_dev": 168,
            "preference_collection": 476, "grpo_sampling": 128, "four_policy_pilot": 772,
            "repair_train": 357, "paired_dev": 210, "paired_test": 1285,
        })
        for row in budget.values():
            self.assertEqual(row["output_tokens"], 512 * row["sequences"])
        self.assertEqual(plan["grpo_groups"], 16)
        self.assertEqual(plan["max_preference_pairs"], 119)
        self.assertEqual(plan["primary"]["protocol"], "paired_feedback_v1")
        self.assertEqual(plan["primary"]["metric"], "terminal_success_rate_B_minus_A")

    def test_config_drift_rejected_including_coordinated_repin(self):
        name = "configs/qwen35_2b_grpo_train.json"
        path = self.root / name
        config = json.loads(path.read_text())
        config["grpo"]["max_steps"] *= 2
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "grpo_train"):
            build_plan(self.root)
        self.study["inputs_sha256"][name] = file_sha256(path)
        (self.root / STUDY_PATH).write_text(json.dumps(self.study))
        with self.assertRaisesRegex(ValueError, "study"):
            build_plan(self.root)

    def test_protocol_and_admission_changes_fail_closed(self):
        for name in ("configs/mbpp_repair_v1.json", "configs/mbpp_code_eval_v1.json",
                     "configs/qwen35_2b_posttrain_experiment.json",
                     "evidence/mbpp-admission-2026-12-03.json", "requirements/train-cu128.lock"):
            path = self.root / name
            before = path.read_bytes()
            with self.subTest(name=name):
                path.write_bytes(before + b" ")
                with self.assertRaisesRegex(ValueError, name):
                    build_plan(self.root)
                path.write_bytes(before)

    def test_no_untrusted_paths_or_changed_primary_metric(self):
        self.study["primary"]["metric"] = "best_of_three"
        self.study["inputs_sha256"]["datasets/test.jsonl"] = "a" * 64
        (self.root / STUDY_PATH).write_text(json.dumps(self.study))
        with self.assertRaisesRegex(ValueError, "study"):
            build_plan(self.root)

    def test_reject_symlink_before_opening_input(self):
        path = self.root / "configs/mbpp_repair_v1.json"
        path.unlink()
        path.symlink_to(self.root / "test.jsonl")
        with self.assertRaisesRegex(ValueError, "mbpp_repair_v1"):
            build_plan(self.root)

    def test_standalone_script_outside_repository(self):
        output = self.root / "reports/study.json"
        command = [sys.executable, "-I", "-S", str(ROOT / "scripts/check_phase32.py"),
                   "--output", str(output)]
        subprocess.run(command, cwd=self.root, capture_output=True, check=True, timeout=15)
        result = json.loads(output.read_text())
        self.assertEqual(result["status"], "planned")
        self.assertEqual(result["study_id"], canonical_sha256(self.study))
        self.assertFalse(result["test_contents_opened"])
        output.write_text("previous evidence")
        duplicate = subprocess.run(command, cwd=self.root, capture_output=True, timeout=15)
        self.assertEqual(duplicate.returncode, 2)
        self.assertEqual(output.read_text(), "previous evidence")


if __name__ == "__main__":
    unittest.main()
