"""Dataset and orchestration invariants; mocks never count as code-execution evidence."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.code_eval import evaluate_candidates, extract_code, load_eval_bundle, prepare_eval_bundle, public_signatures
from posttrainlab.ingestion import import_mbpp
from posttrainlab.provenance import canonical_sha256, file_sha256


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path, values):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in values), encoding="utf-8")


def protocol():
    return {
        "schema_version": 1, "name": "mbpp-sanitized-signatures-v1", "attempts_per_task": 1,
        "candidate_name_resolution": "frozen-public-signatures-first-v1",
        "generation": {"do_sample": False, "enable_thinking": False, "max_new_tokens": 512, "max_prompt_tokens": 2048, "seed": 17},
        "sandbox": {"image": "python@sha256:" + "a" * 64, "wall_time_seconds": 5, "memory_mb": 256, "cpus": 1, "pids_limit": 32, "output_bytes": 65536},
    }


class FakeSandbox:
    def __init__(self, outcomes=None, preflight=True, on_run=None):
        self.calls = []
        self.preflight_calls = 0
        self.candidate_names = []
        self.outcomes = outcomes or []
        self.ready = preflight
        self.on_run = on_run

    def preflight(self):
        self.preflight_calls += 1
        return {"ok": self.ready, "evidence_level": "unit_test_mock", "image_id": "sha256:" + "2" * 64,
                "implementation_sha256": "3" * 64}

    def run(self, code, tests, imports, *, candidate_names=None):
        self.calls.append((code, tests, imports))
        self.candidate_names.append(candidate_names)
        if self.on_run:
            self.on_run()
        if self.outcomes:
            return self.outcomes.pop(0)
        return {"ok": True, "success": True, "status": "passed", "wall_seconds": 0.125}


class CodeEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = json.loads((ROOT / "configs/datasets/mbpp_sanitized.json").read_text())
        raw = []
        for task_id in (11, 12, 511, 601):
            raw.append({"task_id": task_id, "prompt": f"Task {task_id} needs a callable.",
                        "code": f"def solve_{task_id}(x):\n    return x + {task_id}\n",
                        "test_list": [f"assert solve_{task_id}(1) == {task_id + 1}"],
                        "test_imports": [], "source_file": "unit-fixture.jsonl"})
        raw_path = self.root / "raw.json"
        write_json(raw_path, raw)
        source.update(sha256=file_sha256(raw_path), expected_records=4,
                      expected_split_counts={"train": 1, "dev": 1, "test": 2, "prompt": 0})
        self.source = source
        self.admission_dir = self.root / "admitted"
        result = import_mbpp(raw_path, self.admission_dir, source)
        self.assertTrue(result["ok"], result)
        self.admission = self.admission_dir / "admission_manifest.json"
        self.protocol = self.root / "protocol.json"
        write_json(self.protocol, protocol())
        self.bundle_dir = self.root / "bundle"
        result = prepare_eval_bundle(self.admission, self.protocol, self.bundle_dir)
        self.assertTrue(result["ok"], result)
        self.bundle = self.bundle_dir / "bundle_manifest.json"
        self.manifest, self.tasks, _ = load_eval_bundle(self.bundle)
        self.output = self.root / "evaluation"
        self.predictions = self.root / "predictions.jsonl"
        self.generation = self.root / "generation_manifest.json"
        self.make_generation()

    def make_generation(self, candidates=None, *, fixture=True, scope="software_fixture"):
        policy = {"base_model_id": "posttrainlab/unit-test", "base_model_revision": "b" * 40,
                  "tokenizer_revision": "c" * 40, "chat_template_sha256": "d" * 64,
                  "adapter_sha256": None}
        self.policy_hash = canonical_sha256(policy)
        if candidates is None:
            candidates = [{"task_id": task["task_id"], "completion": "def solve(x):\n    return x\n",
                           "completion_tokens": 12, "prompt_tokens": 30,
                           "policy_sha256": self.policy_hash, "protocol_sha256": self.manifest["protocol_sha256"],
                           "public_tasks_sha256": self.manifest["files"]["public_tasks.jsonl"]["sha256"],
                           "task_sha256": task["task_sha256"]} for task in self.tasks]
        write_jsonl(self.predictions, candidates)
        execution = {"device": "cpu", "dtype": "float32", "backend": "fixture"}
        resolved = {"do_sample": False, "max_new_tokens": 512, "num_beams": 1,
                    "num_return_sequences": 1, "eos_token_id": [7, 8]}
        report = {"schema_version": 1, "kind": "code_generation", "ok": True, "status": "completed",
                  "code_revision": "e" * 40,
                  "fixture": fixture, "evidence_level": scope, "model_execution_verified": True,
                  "policy": policy, "policy_sha256": self.policy_hash,
                  "protocol_sha256": self.manifest["protocol_sha256"], "bundle_id": self.manifest["bundle_id"],
                  "public_tasks_sha256": self.manifest["files"]["public_tasks.jsonl"]["sha256"],
                  "generation_config_sha256": self.manifest["generation_config_sha256"],
                  "execution_config": execution, "execution_config_sha256": canonical_sha256(execution),
                  "costs": {"resolved_generation_config": resolved,
                            "resolved_generation_config_sha256": canonical_sha256(resolved)},
                  "predictions": {"sha256": file_sha256(self.predictions), "records": len(candidates)}}
        report["manifest_id"] = canonical_sha256(report)
        write_json(self.generation, report)
        return candidates

    def evaluate(self, backend=None, **kwargs):
        with patch("posttrainlab.cli.code_checkout", return_value=("e" * 40, False)):
            return evaluate_candidates(self.bundle, self.predictions, self.generation, self.output,
                                       sandbox=backend or FakeSandbox(), allow_fixture=kwargs.get("allow_fixture", True))

    def test_full_public_bundle_has_no_answers_tests_or_helper_implementation(self):
        self.assertEqual(self.manifest["task_count"], 2)
        for row in self.tasks:
            self.assertEqual(set(row), {"task_id", "task_family", "split", "prompt", "task_sha256"})
            self.assertIn("def solve_", row["prompt"])
            self.assertNotIn("return x +", row["prompt"])
            self.assertNotIn("assert solve_", row["prompt"])
        self.assertEqual(self.manifest["split"], "test")

    def test_signature_drops_decorators_annotations_defaults_bodies_and_helpers(self):
        code = "@secret_decorator()\ndef solve(x: secret_type = secret_default()):\n    return SECRET_ANSWER\n\ndef helper(z):\n    return z\n"
        result = public_signatures(code, ["assert solve(1) == 2"])
        self.assertIn("def solve(x=...):", result)
        for secret in ("secret", "SECRET", "helper", "return"):
            self.assertNotIn(secret, result)

    def test_builtin_spelled_candidate_is_frozen_without_shadowing_real_builtin_calls(self):
        raw = json.loads((self.root / "raw.json").read_text())
        raw[0].update(code="def sum(a, b):\n    return a + b\n",
                      test_list=["assert sum(1, 2) == 3"])
        raw[1].update(code="def value():\n    return 1\n",
                      test_list=["assert sum([value(), 2]) == 3"])
        raw_path = self.root / "shadow-raw.json"
        write_json(raw_path, raw)
        source = {**self.source, "sha256": file_sha256(raw_path)}
        admitted = self.root / "shadow-admitted"
        self.assertTrue(import_mbpp(raw_path, admitted, source)["ok"])
        bundle = self.root / "shadow-bundle"
        prepared = prepare_eval_bundle(admitted / "admission_manifest.json", self.protocol, bundle)
        self.assertTrue(prepared["ok"], prepared)
        _, public, private = load_eval_bundle(bundle / "bundle_manifest.json", include_private=True)
        self.assertEqual([row["candidate_names"] for row in private], [["sum"], ["value"]])
        self.assertIn("def sum(a, b):", public[0]["prompt"])
        self.assertNotIn("def sum", public[1]["prompt"])

    def test_private_candidate_names_must_match_public_signatures_even_if_files_are_rehashed(self):
        path = self.bundle_dir / "verifiers.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["candidate_names"] = ["sum"]
        write_jsonl(path, rows)
        manifest = json.loads(self.bundle.read_text())
        manifest["files"]["verifiers.jsonl"]["sha256"] = file_sha256(path)
        manifest.pop("bundle_id")
        manifest["bundle_id"] = canonical_sha256(manifest)
        write_json(self.bundle, manifest)
        with self.assertRaisesRegex(ValueError, "candidate names"):
            load_eval_bundle(self.bundle, include_private=True)

    def test_legacy_protocol_without_explicit_candidate_resolution_is_rejected(self):
        legacy = protocol()
        legacy.pop("candidate_name_resolution")
        write_json(self.protocol, legacy)
        result = prepare_eval_bundle(self.admission, self.protocol, self.root / "legacy")
        self.assertFalse(result["ok"])
        self.assertIn("candidate name resolution", result["errors"][0])

    def test_generation_loader_does_not_require_or_read_private_file(self):
        (self.bundle_dir / "verifiers.jsonl").unlink()
        manifest, public, private = load_eval_bundle(self.bundle, include_private=False)
        self.assertEqual(len(public), 2)
        self.assertIsNone(private)
        self.assertEqual(manifest["task_count"], 2)
        with self.assertRaises(OSError):
            load_eval_bundle(self.bundle, include_private=True)

    def test_dev_is_explicitly_labeled_and_all_tasks_preserved(self):
        result = prepare_eval_bundle(self.admission, self.protocol, self.root / "devbundle", split="dev")
        self.assertTrue(result["ok"])
        self.assertEqual(result["split"], "dev")
        self.assertEqual(result["task_count"], 1)
        self.assertEqual(result["task_ids"], ["mbpp:511"])

    def test_changed_source_or_verifier_fingerprints_block_bundle(self):
        with (self.admission_dir / "verifiers/test.jsonl").open("a") as handle:
            handle.write("{}\n")
        result = prepare_eval_bundle(self.admission, self.protocol, self.root / "bad")
        self.assertFalse(result["ok"])
        self.assertFalse((self.root / "bad").exists())

    def test_existing_bundle_is_not_overwritten_and_bad_protocol_rejected(self):
        before = self.bundle.read_bytes()
        self.assertFalse(prepare_eval_bundle(self.admission, self.protocol, self.bundle_dir)["ok"])
        self.assertEqual(self.bundle.read_bytes(), before)
        bad = protocol()
        bad["attempts_per_task"] = 2
        write_json(self.protocol, bad)
        self.assertFalse(prepare_eval_bundle(self.admission, self.protocol, self.root / "bad")["ok"])

    def test_public_byte_or_self_hash_mutation_rejected(self):
        with (self.bundle_dir / "public_tasks.jsonl").open("a") as handle:
            handle.write("{}\n")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            load_eval_bundle(self.bundle)
        manifest = copy.deepcopy(self.manifest)
        manifest["task_count"] = 1
        write_json(self.bundle, manifest)
        with self.assertRaisesRegex(ValueError, "self-hash"):
            load_eval_bundle(self.bundle)

    def test_exactly_one_attempt_full_denominator_and_scope(self):
        backend = FakeSandbox(outcomes=[
            {"ok": True, "success": True, "status": "passed", "wall_seconds": .1},
            {"ok": True, "success": False, "status": "timeout", "wall_seconds": 5},
        ])
        result = self.evaluate(backend)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["metrics"]["task_count"], 2)
        self.assertEqual(result["metrics"]["correct"], 1)
        self.assertEqual(result["metrics"]["pass_at_1"], .5)
        self.assertFalse(result["model_quality_evaluated"])
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(backend.candidate_names, [["solve_11"], ["solve_12"]])
        self.assertTrue((self.output / "evaluation_manifest.json").is_file())
        self.assertNotIn("def solve", (self.output / "results.jsonl").read_text())

    def test_missing_duplicate_or_extra_candidates_rejected_before_execution(self):
        original = [json.loads(x) for x in self.predictions.read_text().splitlines()]
        for rows in (original[:1], original + [original[0]], original + [{**original[0], "task_id": "extra"}]):
            self.make_generation(rows)
            backend = FakeSandbox()
            result = self.evaluate(backend)
            self.assertFalse(result["ok"])
            self.assertIsNone(result["metrics"])
            self.assertEqual(backend.preflight_calls, 0)

    def test_budget_and_per_task_hash_mismatch_block_execution(self):
        original = [json.loads(x) for x in self.predictions.read_text().splitlines()]
        for field, value in (("completion_tokens", 513), ("prompt_tokens", True), ("task_sha256", "0" * 64), ("attempt", 2)):
            rows = copy.deepcopy(original)
            rows[0][field] = value
            self.make_generation(rows)
            backend = FakeSandbox()
            self.assertFalse(self.evaluate(backend)["ok"])
            self.assertEqual(backend.preflight_calls, 0)

    def test_fixture_needs_explicit_opt_in_and_injection_cannot_claim_real_model(self):
        self.assertFalse(self.evaluate(allow_fixture=False)["ok"])
        self.make_generation(fixture=False, scope="model_generation")
        result = self.evaluate()
        self.assertFalse(result["ok"])
        self.assertIn("injection", result["errors"][0])

    def test_real_generation_needs_source_revision_and_measured_token_ids(self):
        self.make_generation(fixture=False, scope="model_generation")
        with patch("posttrainlab.sandbox.DockerSandbox") as backend:
            result = evaluate_candidates(self.bundle, self.predictions, self.generation, self.output)
            self.assertFalse(result["ok"])
            self.assertIn("token IDs", result["errors"][0])
            backend.assert_not_called()
        report = json.loads(self.generation.read_text())
        report.pop("code_revision")
        report.pop("manifest_id")
        report["manifest_id"] = canonical_sha256(report)
        write_json(self.generation, report)
        with patch("posttrainlab.sandbox.DockerSandbox") as backend:
            result = evaluate_candidates(self.bundle, self.predictions, self.generation, self.output)
            self.assertFalse(result["ok"])
            self.assertIn("source revision", result["errors"][0])
            backend.assert_not_called()

    def test_backend_without_image_and_implementation_identity_cannot_pass(self):
        backend = FakeSandbox()
        backend.preflight = lambda: {"ok": True}
        result = self.evaluate(backend)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["metrics"])
        self.assertEqual(backend.calls, [])

    def test_resolved_checkpoint_defaults_are_required_and_bound_before_execution(self):
        report = json.loads(self.generation.read_text())
        report["costs"]["resolved_generation_config"]["eos_token_id"] = [9]
        report.pop("manifest_id")
        report["manifest_id"] = canonical_sha256(report)
        write_json(self.generation, report)
        backend = FakeSandbox()
        result = self.evaluate(backend)
        self.assertFalse(result["ok"])
        self.assertIn("resolved generation", result["errors"][0])
        self.assertEqual(backend.preflight_calls, 0)
        self.make_generation()
        report = json.loads(self.generation.read_text())
        report.pop("costs")
        report.pop("manifest_id")
        report["manifest_id"] = canonical_sha256(report)
        write_json(self.generation, report)
        self.assertFalse(self.evaluate()["ok"])

    def test_reference_fixture_has_no_resolved_sampling_or_model_token_cost(self):
        rows = [json.loads(line) for line in self.predictions.read_text().splitlines()]
        for row in rows:
            row.update(prompt_tokens=0, completion_tokens=0)
        self.make_generation(rows, scope="reference_code")
        report = json.loads(self.generation.read_text())
        report["model_execution_verified"] = False
        report.pop("costs")
        report.pop("manifest_id")
        report["manifest_id"] = canonical_sha256(report)
        write_json(self.generation, report)
        result = self.evaluate()
        self.assertTrue(result["ok"], result)
        self.assertIsNone(result["resolved_generation_config_sha256"])
        self.assertIsNone(result["metrics"]["mean_completion_tokens"])
        self.assertFalse(result["model_quality_evaluated"])

    def test_verifier_or_infrastructure_failure_suppresses_all_metrics(self):
        backend = FakeSandbox(outcomes=[{"ok": True, "success": True, "status": "passed", "wall_seconds": .1},
                                        {"ok": False, "success": False, "status": "infrastructure_error", "wall_seconds": .2}])
        result = self.evaluate(backend)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["metrics"])
        self.assertEqual(result["results"]["records"], 1)
        self.assertFalse(result["model_quality_evaluated"])

    def test_missing_docker_fails_without_host_fallback(self):
        backend = FakeSandbox(preflight=False)
        result = self.evaluate(backend)
        self.assertFalse(result["ok"])
        self.assertFalse(result["execution_attempted"])
        self.assertEqual(backend.calls, [])

    def test_changed_inputs_and_changed_code_invalidate_run(self):
        backend = FakeSandbox(on_run=lambda: self.predictions.write_text("changed\n"))
        result = self.evaluate(backend)
        self.assertEqual(result["status"], "invalidated")
        self.assertIsNone(result["metrics"])
        self.assertFalse(result["model_quality_evaluated"])

    def test_dirty_source_blocks_before_backend_and_existing_output_preserved(self):
        with patch("posttrainlab.cli.code_checkout", return_value=("e" * 40, True)):
            backend = FakeSandbox()
            result = evaluate_candidates(self.bundle, self.predictions, self.generation, self.output, sandbox=backend, allow_fixture=True)
            self.assertFalse(result["ok"])
            self.assertEqual(backend.preflight_calls, 0)
        self.output.mkdir()
        sentinel = self.output / "sentinel"
        sentinel.write_text("keep")
        self.assertFalse(self.evaluate()["ok"])
        self.assertEqual(sentinel.read_text(), "keep")

    def test_strict_code_extraction_and_syntax_failures_count_in_denominator(self):
        self.assertEqual(extract_code("```python\ndef f():\n    return 1\n```"), "def f():\n    return 1")
        for completion in ("Here is code:\n```python\ndef f(): pass\n```", "```python\npass\n```\n```python\npass\n```", ""):
            with self.assertRaises((ValueError, SyntaxError)):
                extract_code(completion)
        rows = [json.loads(x) for x in self.predictions.read_text().splitlines()]
        rows[0]["completion"] = "not valid python !"
        self.make_generation(rows)
        backend = FakeSandbox()
        result = self.evaluate(backend)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["metrics"]["pass_at_1"], .5)
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(result["metrics"]["status_counts"]["syntax_error"], 1)


if __name__ == "__main__":
    unittest.main()
