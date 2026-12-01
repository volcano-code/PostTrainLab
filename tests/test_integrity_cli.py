"""Regression checks for degenerate groups, malformed evidence, and code identity."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab import cli
from posttrainlab.provenance import inspect_upstream_snapshot, validate_config


_ROOT = Path(__file__).resolve().parents[1]


def pilot_config() -> dict:
    return json.loads((_ROOT / "configs/qwen35_2b_grpo_pilot.json").read_text(encoding="utf-8"))


def evidence_snapshot() -> dict:
    return {
        "schema_version": 1,
        "observed_at": "2026-12-01T00:00:00+00:00",
        "repositories": [
            {
                "repository": "example/upstream",
                "stars": 1000,
                "default_branch_head": {"sha": "a" * 40},
                "evidence_urls": ["https://github.com/example/upstream"],
                "license_spdx": "Apache-2.0",
                "latest_release": {"commit_sha": "b" * 40},
            }
        ],
    }


@contextlib.contextmanager
def working_directory(path: Path):
    original = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


class GroupAndEvidenceRegressionTests(unittest.TestCase):
    def test_group_relative_methods_reject_singleton_rollouts(self):
        for method in ("grpo", "async_grpo"):
            for group_size in (0, 1):
                with self.subTest(method=method, group_size=group_size):
                    config = pilot_config()
                    config["training"]["method"] = method
                    config["resources"]["gpu_count"] = 2
                    config["resources"]["rollout_group_size"] = group_size
                    errors = validate_config(config)
                    self.assertTrue(any("rollout_group_size" in error for error in errors), errors)
            config["resources"]["rollout_group_size"] = 2
            self.assertEqual(validate_config(config), [])

    def audit(self, snapshot):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "evidence.json"
            path.write_text(json.dumps(snapshot), encoding="utf-8")
            return inspect_upstream_snapshot(path, "2026-12-01")

    def test_valid_evidence_control(self):
        self.assertTrue(self.audit(evidence_snapshot())["ok"])

    def test_missing_or_invalid_observation_timestamp_returns_errors(self):
        for value in (None, 42, [], {}, "bad-date", "2026-12-01T00:00:00"):
            with self.subTest(value=value):
                snapshot = evidence_snapshot()
                snapshot["observed_at"] = value
                result = self.audit(snapshot)
                self.assertFalse(result["ok"])
                self.assertTrue(result["errors"])
        snapshot = evidence_snapshot()
        del snapshot["observed_at"]
        self.assertFalse(self.audit(snapshot)["ok"])

    def test_malformed_repository_containers_return_errors_not_attribute_errors(self):
        for repositories in (None, {}, [], [None], [[]], ["repository"]):
            with self.subTest(repositories=repositories):
                snapshot = evidence_snapshot()
                snapshot["repositories"] = repositories
                self.assertFalse(self.audit(snapshot)["ok"])

    def test_malformed_nested_repository_values_return_errors(self):
        mutations = [
            ("repository", []),
            ("default_branch_head", None),
            ("default_branch_head", []),
            ("default_branch_head", {"sha": []}),
            ("latest_release", []),
            ("latest_release", "v1.0"),
            ("latest_release", {"commit_sha": None}),
        ]
        for field, value in mutations:
            with self.subTest(field=field, value=value):
                snapshot = evidence_snapshot()
                snapshot["repositories"][0][field] = value
                result = self.audit(snapshot)
                self.assertFalse(result["ok"])
                self.assertTrue(result["errors"])

    def test_evidence_cli_returns_machine_readable_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.json"
            snapshot = evidence_snapshot()
            snapshot["repositories"] = [None]
            path.write_text(json.dumps(snapshot), encoding="utf-8")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                status = cli.main(["check-evidence", str(path), "--as-of", "2026-12-01"])
            self.assertEqual(status, 2)
            report = json.loads(stdout.getvalue() or stderr.getvalue())
            self.assertFalse(report["ok"])
            self.assertTrue(report["errors"])


class CodeCheckoutRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.target, self.target_head = self.make_repo("target")
        self.other, self.other_head = self.make_repo("unrelated")
        self.fake_cli = self.target / "src" / "posttrainlab" / "cli.py"

    def git(self, path, *arguments):
        return subprocess.check_output(
            ["git", "-C", str(path), *arguments], text=True, stderr=subprocess.PIPE
        ).strip()

    def make_repo(self, name):
        path = self.root / name
        source = path / "src" / "posttrainlab"
        source.mkdir(parents=True)
        (path / "pyproject.toml").write_text(f'[project]\nname = "{name}"\n', encoding="utf-8")
        (source / "cli.py").write_text("# fixture package location\n", encoding="utf-8")
        self.git(path, "init", "-q")
        self.git(path, "add", ".")
        self.git(
            path, "-c", "user.name=PostTrainLab Test", "-c",
            "user.email=posttrainlab-test@example.invalid", "-c", "commit.gpgsign=false",
            "commit", "-qm", "fixture",
        )
        return path, self.git(path, "rev-parse", "HEAD")

    def test_identity_uses_loaded_package_even_from_an_unrelated_dirty_checkout(self):
        self.assertNotEqual(self.target_head, self.other_head)
        (self.other / "untracked.txt").write_text("unrelated change", encoding="utf-8")
        with patch.object(cli, "__file__", str(self.fake_cli)), working_directory(self.other):
            head, dirty = cli.code_checkout()
        self.assertEqual(head, self.target_head)
        self.assertFalse(dirty)

    def test_loaded_package_changes_are_detected_from_an_unrelated_clean_checkout(self):
        self.fake_cli.write_text("# changed source\n", encoding="utf-8")
        with patch.object(cli, "__file__", str(self.fake_cli)), working_directory(self.other):
            head, dirty = cli.code_checkout()
        self.assertEqual(head, self.target_head)
        self.assertTrue(dirty)

    def test_nested_project_cannot_claim_its_parent_repository_as_its_own(self):
        nested = self.target / "nested"
        nested_cli = nested / "src" / "posttrainlab" / "cli.py"
        nested_cli.parent.mkdir(parents=True)
        nested_cli.write_text("# nested fixture\n", encoding="utf-8")
        (nested / "pyproject.toml").write_text('[project]\nname="nested"\n', encoding="utf-8")
        with patch.object(cli, "__file__", str(nested_cli)), working_directory(self.other):
            with self.assertRaises(ValueError):
                cli.code_checkout()

    def test_plan_cli_records_package_revision_and_not_callers_repository(self):
        inputs = self.root / "inputs"
        inputs.mkdir()
        config = inputs / "config.json"
        protocol = inputs / "protocol.json"
        dataset = inputs / "data.jsonl"
        config.write_text(json.dumps(pilot_config()), encoding="utf-8")
        protocol.write_text(
            json.dumps({"schema_version": 1, "attempts_per_task": 1, "split": "test"}),
            encoding="utf-8",
        )
        records = [
            {
                "id": f"example-{split}", "task_family": "reasoning", "split": split,
                "prompt": f"Distinct {split} question", "answer": "answer",
                "source": {"uri": "https://example.invalid/data", "revision": "v1", "license": "Apache-2.0"},
                "synthetic": True,
            }
            for split in ("train", "dev", "test")
        ]
        dataset.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        stdout = io.StringIO()
        with patch.object(cli, "__file__", str(self.fake_cli)), working_directory(self.other):
            with contextlib.redirect_stdout(stdout):
                status = cli.main([
                    "plan", "--config", str(config), "--protocol", str(protocol),
                    "--data", str(dataset),
                ])
        self.assertEqual(status, 0, stdout.getvalue())
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["identity"]["code_revision"], self.target_head)
        self.assertNotEqual(report["identity"]["code_revision"], self.other_head)
        self.assertFalse(report["training_executed"])


if __name__ == "__main__":
    unittest.main()
