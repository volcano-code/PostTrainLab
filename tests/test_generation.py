"""Generation provenance and budget tests; actual torch inference is a separate smoke."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.generation import (
    _adapter_from_run,
    _dpo_adapter_from_run,
    _eos_token_ids,
    _generation_adapter,
    _grpo_adapter_from_run,
    generate_candidates,
    generate_fixture_artifact_candidates,
    prepare_prompt_ids,
    validate_generated_tokens,
    validate_generation_config,
)
from posttrainlab.provenance import canonical_sha256, file_sha256


def config():
    return {
        "schema_version": 1,
        "model": {"id": "Qwen/Qwen3.5-2B", "revision": "a" * 40, "trust_remote_code": False},
        "generation": {"do_sample": False, "max_new_tokens": 8, "max_prompt_tokens": 64,
                       "enable_thinking": False, "seed": 17},
        "runtime": {"device": "cpu", "dtype": "float32"},
    }


def task(identifier="task-1"):
    row = {"task_id": identifier, "task_family": "python", "split": "test", "prompt": "Public prompt"}
    row["task_sha256"] = canonical_sha256(row)
    return row


class Tokenizer:
    def __init__(self, ids=None):
        self.ids = [1, 2, 3] if ids is None else ids
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.ids

    def get_chat_template(self):
        return "immutable-template"


def bundle(root, *, fixture=True):
    root.mkdir()
    public = root / "public_tasks.jsonl"
    public.write_text(json.dumps(task()) + "\n")
    generation = config()["generation"]
    protocol = {
        "schema_version": 1, "name": "mbpp-sanitized-signatures-v1", "attempts_per_task": 1,
        "candidate_name_resolution": "frozen-public-signatures-first-v1",
        "generation": generation,
        "sandbox": {"image": "sha256:" + "f" * 64, "memory_mb": 256, "pids_limit": 32,
                    "output_bytes": 65536, "wall_time_seconds": 5, "cpus": 1},
    }
    manifest = {
        "schema_version": 1, "kind": "frozen_code_eval_bundle", "ok": True,
        "fixture": fixture, "split": "test", "task_count": 1, "task_ids": ["task-1"],
        "protocol": protocol, "protocol_sha256": canonical_sha256(protocol),
        "generation_config_sha256": canonical_sha256(generation),
        "source": {"sha256": "1" * 64}, "admission_id": "2" * 64,
        "admission_sha256": "3" * 64, "source_split_sha256": "4" * 64,
        "source_verifiers_sha256": "5" * 64,
        "files": {
            "public_tasks.jsonl": {"sha256": file_sha256(public), "records": 1, "role": "public_tasks"},
            # Intentionally absent: generation must not read this file.
            "verifiers.jsonl": {"sha256": "6" * 64, "records": 1, "role": "verifiers"},
        },
    }
    manifest["bundle_id"] = canonical_sha256(manifest)
    path = root / "bundle_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


class PreparationTests(unittest.TestCase):
    def test_strict_config_rejects_sampling_mutable_revision_and_extra_knobs(self):
        self.assertEqual(validate_generation_config(config()), [])
        for section, field, value in (
            ("generation", "do_sample", True), ("generation", "max_new_tokens", True),
            ("generation", "max_new_tokens", 0), ("generation", "seed", -1),
            ("generation", "temperature", 0.5), ("generation", "max_prompt_tokens", 10**1000),
            ("model", "revision", "main"), ("model", "trust_remote_code", True),
            ("runtime", "dtype", "bfloat16"), ("runtime", "device", "auto"),
        ):
            with self.subTest(field=field):
                value_config = config()
                value_config[section][field] = value
                self.assertTrue(validate_generation_config(value_config))
        for value in ([], None, "config"):
            self.assertTrue(validate_generation_config(value))

    def test_prompt_uses_exact_public_content_and_explicit_new_api_options(self):
        tokenizer = Tokenizer()
        self.assertEqual(prepare_prompt_ids(task(), tokenizer, 8), [1, 2, 3])
        messages, arguments = tokenizer.calls[0]
        self.assertEqual(messages, [{"role": "user", "content": "Public prompt"}])
        self.assertIs(arguments["return_dict"], False)
        self.assertIs(arguments["truncation"], False)
        self.assertIs(arguments["enable_thinking"], False)
        self.assertIs(arguments["add_generation_prompt"], True)

    def test_adapter_selectors_require_unambiguous_reload_binding(self):
        for additions in (
            {"grpo_run": "training_run.json"}, {"grpo_reload": "reload.json"},
            {"sft_reload": "reload.json"},
            {"grpo_run": "run.json", "grpo_reload": "reload.json", "sft_run": "sft.json"},
            {"grpo_run": "run.json", "grpo_reload": ""},
            {"sft_run": "run.json", "sft_reload": 2},
            {"dpo_run": "run.json"}, {"dpo_reload": "reload.json"},
            {"dpo_run": "run.json", "dpo_reload": ""},
            {"dpo_run": "run.json", "dpo_reload": "reload.json", "sft_run": "sft.json"},
            {"dpo_run": "run.json", "dpo_reload": "reload.json", "grpo_reload": "grpo.json"},
        ):
            with self.subTest(additions=additions):
                self.assertTrue(validate_generation_config({**config(), **additions}))
        for additions in ({"sft_run": "run.json"},
                          {"sft_run": "run.json", "sft_reload": "reload.json"},
                          {"grpo_run": "run.json", "grpo_reload": "reload.json"},
                          {"dpo_run": "run.json", "dpo_reload": "reload.json"}):
            self.assertEqual(validate_generation_config({**config(), **additions}), [])

    def test_saved_local_fixture_cannot_be_promoted_to_production(self):
        with self.assertRaisesRegex(ValueError, "explicit software_fixture"):
            generate_fixture_artifact_candidates(Path("config"), Path("bundle"), Path("output"),
                                                 fixture_base_path=Path("base"), evidence_level="model_generation")

    def test_fixture_trained_selectors_cannot_be_combined(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            generate_fixture_artifact_candidates(
                Path("config"), Path("bundle"), Path("output"), fixture_base_path=Path("base"),
                sft_result_path=Path("sft"), dpo_result_path=Path("dpo"),
                reload_report_path=Path("reload"), evidence_level="software_fixture",
            )

    def test_public_record_with_answer_or_changed_prompt_is_rejected(self):
        for changes in ({"answer": "SECRET"}, {"prompt": "changed"}, {"split": "train"}):
            changed = {**task(), **changes}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                prepare_prompt_ids(changed, Tokenizer(), 8)

    def test_overlength_and_malformed_token_ids_never_truncate(self):
        for ids in ([1, 2, 3, 4], [], [True], [1, -1], {"input_ids": [1]}, "ids"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                prepare_prompt_ids(task(), Tokenizer(ids), 3)

    def test_cost_counts_eos_and_length_stop_without_extra_attempts(self):
        self.assertEqual(validate_generated_tokens([1, 2, 7, 9], [1, 2], 8, {9}), ([7, 9], "eos"))
        self.assertEqual(validate_generated_tokens([1, 2, 9], [1, 2], 8, {9}), ([9], "eos"))
        self.assertEqual(validate_generated_tokens([1, 2, 7, 8], [1, 2], 2, {9}), ([7, 8], "length"))
        for full in ([1, 3, 9], [1, 2], [1, 2, 7], [1, 2, 9, 8], [1, 2, 7, 8, 9], [1, 2, True]):
            with self.subTest(full=full), self.assertRaises(ValueError):
                validate_generated_tokens(full, [1, 2], 2, {9})

    def test_chat_turn_eos_and_model_document_eos_both_stop_generation(self):
        self.assertEqual(_eos_token_ids(248044, 248046), {248044, 248046})
        self.assertEqual(_eos_token_ids([248044, 248046], 248046), {248044, 248046})
        self.assertEqual(_eos_token_ids(None, 2), {2})
        self.assertEqual(_eos_token_ids(3, None), {3})
        for source, tokenizer in ((None, None), ([1, True], 2), ("2", 2), (1, -1)):
            with self.subTest(source=source), self.assertRaises(ValueError):
                _eos_token_ids(source, tokenizer)


class GenerationIntegrityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps(config()))
        self.bundle = bundle(self.root / "bundle")
        self.output = self.root / "output"

    def invoke(self, **kwargs):
        return generate_candidates(self.config, self.bundle, self.output, **kwargs)

    def fake_inference(self, config_value, tasks, model, tokenizer, identity, output):
        row = {**identity, "task_id": tasks[0]["task_id"], "completion": "pass", "completion_tokens": 1}
        output.write_text(json.dumps(row) + "\n")
        return len(tasks), {"generated_tokens_including_eos": 1}

    def mocked_fixture(self, inference=None):
        from contextlib import ExitStack
        stack = ExitStack()
        stack.enter_context(patch("posttrainlab.cli.code_checkout", return_value=("c" * 40, False)))
        stack.enter_context(patch("posttrainlab.generation._load_runtime", return_value=(object(), Tokenizer(), 0.01)))
        stack.enter_context(patch("posttrainlab.generation._fixture_fingerprint", return_value="d" * 64))
        stack.enter_context(patch("posttrainlab.generation.importlib.metadata.version", return_value="test-version"))
        stack.enter_context(patch("posttrainlab.generation._inference_rows", side_effect=inference or self.fake_inference))
        return stack

    def test_injection_cannot_be_promoted_to_model_generation(self):
        for arguments in ({"model": object(), "tokenizer": Tokenizer()},
                          {"model": object(), "evidence_level": "software_fixture"},
                          {"evidence_level": "software_fixture"},
                          {"evidence_level": "unknown"}):
            with self.subTest(arguments=arguments):
                result = self.invoke(**arguments)
                self.assertFalse(result["ok"])
                self.assertFalse(self.output.exists())

    def test_real_generation_refuses_fixture_bundle_before_loading(self):
        with patch("posttrainlab.generation._load_runtime") as loader:
            result = self.invoke()
        self.assertFalse(result["ok"])
        loader.assert_not_called()

    def test_generation_budget_must_equal_frozen_protocol(self):
        changed = config()
        changed["generation"]["max_new_tokens"] = 16
        self.config.write_text(json.dumps(changed))
        result = self.invoke(model=object(), tokenizer=Tokenizer(), evidence_level="software_fixture")
        self.assertFalse(result["ok"])
        self.assertIn("frozen evaluation protocol", " ".join(result["errors"]))

    def test_production_requires_clean_source_before_optional_imports(self):
        self.bundle = bundle(self.root / "production_bundle", fixture=False)
        with patch("posttrainlab.cli.code_checkout", return_value=("c" * 40, True)), \
                patch("posttrainlab.generation._load_runtime") as loader:
            result = self.invoke()
        self.assertFalse(result["ok"])
        loader.assert_not_called()

    def test_public_only_read_and_successful_report_binding(self):
        self.assertFalse((self.bundle.parent / "verifiers.jsonl").exists())
        with self.mocked_fixture():
            result = self.invoke(model=object(), tokenizer=Tokenizer(), evidence_level="software_fixture")
        self.assertTrue(result["ok"], result["errors"])
        self.assertTrue(result["model_execution_verified"])
        self.assertTrue(result["fixture"])
        self.assertFalse(result["model_quality_evaluated"])
        self.assertFalse(result["private_verifiers_opened"])
        self.assertEqual(result["policy"]["fixture_model_sha256"], "d" * 64)
        self.assertEqual(result["predictions"]["sha256"], file_sha256(self.output / "predictions.jsonl"))
        stored = json.loads((self.output / "generation_manifest.json").read_text())
        identifier = stored.pop("manifest_id")
        self.assertEqual(identifier, canonical_sha256(stored))

    def test_changed_input_invalidates_run_and_never_publishes_complete_predictions(self):
        def mutated(*arguments):
            result = self.fake_inference(*arguments)
            public = self.bundle.parent / "public_tasks.jsonl"
            public.write_text(public.read_text() + "\n")
            return result
        with self.mocked_fixture(mutated):
            result = self.invoke(model=object(), tokenizer=Tokenizer(), evidence_level="software_fixture")
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "invalidated")
        self.assertFalse((self.output / "predictions.jsonl").exists())
        self.assertTrue((self.output / "predictions.partial.jsonl").exists())

    def test_runtime_failure_is_saved_and_existing_output_preserved(self):
        def failed(*arguments):
            self.fake_inference(*arguments)
            raise RuntimeError("inference failed")
        with self.mocked_fixture(failed):
            result = self.invoke(model=object(), tokenizer=Tokenizer(), evidence_level="software_fixture")
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "failed")
        original = (self.output / "generation_manifest.json").read_bytes()
        self.assertFalse((self.output / "predictions.jsonl").exists())
        self.assertFalse(self.invoke()["ok"])
        self.assertEqual(original, (self.output / "generation_manifest.json").read_bytes())


class AdapterEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "base_model_name_or_path": config()["model"]["id"],
            "revision": config()["model"]["revision"],
        }))
        (self.model / "adapter_model.safetensors").write_bytes(b"fingerprinted fixture bytes; not loaded")
        self.run = self.root / "training_run.json"
        self.report = {
            "kind": "sft_launch", "ok": True, "status": "completed",
            "training_executed": True, "check_only": False,
            "trainer_result": {
                "status": "completed", "training_executed": True, "global_step": 2,
                "evidence_level": "real_data_sft",
                "model": {**config()["model"], "injected_fixture": False},
                "model_artifact_sha256": {p.name: file_sha256(p) for p in self.model.iterdir()},
                "chat_template_sha256": "e" * 64,
            },
        }
        self.write()

    def write(self):
        self.run.write_text(json.dumps(self.report))

    def test_adapter_binding_checks_complete_directory_inventory(self):
        path, identity, tracked = _adapter_from_run(self.run, config()["model"])
        self.assertEqual(path, self.model)
        self.assertEqual(identity["sha256"], canonical_sha256(self.report["trainer_result"]["model_artifact_sha256"]))
        self.assertEqual(len(tracked), 3)
        (self.model / "unexpected.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory"):
            _adapter_from_run(self.run, config()["model"])

    def test_mutated_weights_fixture_or_different_base_cannot_load_as_sft(self):
        original = copy.deepcopy(self.report)
        for field, value in (("evidence_level", "software_fixture"), ("global_step", 0)):
            self.report = copy.deepcopy(original)
            self.report["trainer_result"][field] = value
            self.write()
            with self.subTest(field=field), self.assertRaises(ValueError):
                _adapter_from_run(self.run, config()["model"])
        self.report = copy.deepcopy(original)
        self.report["trainer_result"]["model"]["revision"] = "b" * 40
        self.write()
        with self.assertRaisesRegex(ValueError, "same immutable"):
            _adapter_from_run(self.run, config()["model"])
        self.report = original
        self.write()
        (self.model / "adapter_model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            _adapter_from_run(self.run, config()["model"])

    def test_symlink_artifacts_are_rejected(self):
        payload = self.model / "adapter_model.safetensors"
        external = self.root / "weights.safetensors"
        payload.rename(external)
        payload.symlink_to(external)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            _adapter_from_run(self.run, config()["model"])

    def use_grpo(self):
        self.report["kind"] = "grpo_launch"
        trained = self.report["trainer_result"]
        trained["evidence_level"] = "real_data_grpo"
        trained["model_artifact_identity"] = canonical_sha256(trained["model_artifact_sha256"])
        trained["initial_sft_adapter"] = {"sha256": "7" * 64, "sft_run_sha256": "8" * 64}
        self.write()

    def use_dpo(self):
        self.report["kind"] = "dpo_launch"
        trained = self.report["trainer_result"]
        trained["evidence_level"] = "real_data_dpo"
        trained["model_artifact_identity"] = canonical_sha256(trained["model_artifact_sha256"])
        trained["initial_sft_adapter"] = {"sha256": "7" * 64, "sft_run_sha256": "8" * 64}
        trained["reference_identity"] = {"kind": "frozen_initial_sft", "initial_sft_adapter_sha256": "7" * 64}
        self.write()

    def test_dpo_inventory_keeps_initial_sft_and_reference_lineage(self):
        with self.assertRaisesRegex(ValueError, "actual DPO"):
            _dpo_adapter_from_run(self.run, config()["model"])
        self.use_dpo()
        path, metadata, _ = _dpo_adapter_from_run(self.run, config()["model"])
        self.assertEqual(path, self.model)
        self.assertEqual(metadata["training_method"], "dpo")
        self.assertEqual(metadata["dpo_run_sha256"], file_sha256(self.run))
        self.assertEqual(metadata["reference_identity"]["initial_sft_adapter_sha256"],
                         metadata["initial_sft_adapter"]["sha256"])
        (self.model / "unexpected_reference_weights.safetensors").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "inventory"):
            _dpo_adapter_from_run(self.run, config()["model"])

    def test_dpo_requires_real_optimizer_and_complete_model_identity(self):
        self.use_dpo()
        original = copy.deepcopy(self.report)
        for field, value in (("evidence_level", "software_fixture"), ("global_step", 0),
                             ("model_artifact_identity", "f" * 64)):
            self.report = copy.deepcopy(original)
            self.report["trainer_result"][field] = value
            self.write()
            with self.subTest(field=field), self.assertRaises(ValueError):
                _dpo_adapter_from_run(self.run, config()["model"])

    def test_dpo_reload_failure_and_runtime_mismatch_reject_before_loading(self):
        self.use_dpo()
        configured = {**config(), "dpo_run": "training_run.json"}
        with self.assertRaisesRegex(ValueError, "independent reload"):
            _generation_adapter(configured, self.root / "config.json")
        configured["dpo_reload"] = "reload.json"
        with patch("posttrainlab.reload.validate_dpo_reload_evidence", side_effect=ValueError("bad DPO probe")):
            with self.assertRaisesRegex(ValueError, "bad DPO probe"):
                _generation_adapter(configured, self.root / "config.json")
        for runtime in ({"device": "cuda", "dtype": "bfloat16"}, {}):
            with self.subTest(runtime=runtime), patch("posttrainlab.reload.validate_dpo_reload_evidence",
                                                    return_value=({"runtime": runtime}, {})):
                with self.assertRaisesRegex(ValueError, "device/dtype"):
                    _generation_adapter(configured, self.root / "config.json")
        verification = {"runtime": {"device": "cpu", "dtype": "float32"}, "reload_report_sha256": "a" * 64}
        files = {self.root / "reload.json": "a" * 64}
        with patch("posttrainlab.reload.validate_dpo_reload_evidence", return_value=(verification, files)) as verify:
            _, metadata, tracked = _generation_adapter(configured, self.root / "config.json")
        verify.assert_called_once_with(self.run, self.root / "reload.json")
        self.assertEqual(metadata["reload_verification"], verification)
        self.assertEqual(tracked[self.root / "reload.json"], "a" * 64)

    def test_dpo_lineage_mutation_after_inference_invalidates_predictions(self):
        import hashlib

        self.use_dpo()
        self.report["trainer_result"]["chat_template_sha256"] = hashlib.sha256(b"immutable-template").hexdigest()
        self.write()
        configuration = self.root / "generation_config.json"
        configuration.write_text(json.dumps({**config(), "dpo_run": "training_run.json", "dpo_reload": "reload.json"}))
        frozen = bundle(self.root / "bundle", fixture=False)
        output = self.root / "generated"
        def inference(configured, tasks, model, tokenizer, identity, partial):
            partial.write_text(json.dumps({"task_id": tasks[0]["task_id"]}) + "\n")
            self.report["trainer_result"]["initial_sft_adapter"]["sha256"] = "9" * 64
            self.write()
            return len(tasks), {}
        with patch("posttrainlab.cli.code_checkout", return_value=("c" * 40, False)), \
                patch("posttrainlab.generation._load_runtime", return_value=(object(), Tokenizer(), 0.01)), \
                patch("posttrainlab.generation.importlib.metadata.version", return_value="contract-test"), \
                patch("posttrainlab.reload.validate_dpo_reload_evidence", return_value=({"runtime": config()["runtime"]}, {})), \
                patch("posttrainlab.generation._inference_rows", side_effect=inference):
            result = generate_candidates(configuration, frozen, output)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "invalidated")
        self.assertFalse((output / "predictions.jsonl").exists())
        self.assertTrue((output / "predictions.partial.jsonl").exists())

    def test_grpo_cannot_substitute_sft_or_fixture_evidence(self):
        with self.assertRaisesRegex(ValueError, "actual GRPO"):
            _grpo_adapter_from_run(self.run, config()["model"])
        self.use_grpo()
        path, identity, _ = _grpo_adapter_from_run(self.run, config()["model"])
        self.assertEqual(path, self.model)
        self.assertEqual(identity["training_method"], "grpo")
        self.assertEqual(identity["initial_sft_adapter"]["sha256"], "7" * 64)
        self.assertEqual(identity["grpo_run_sha256"], file_sha256(self.run))
        self.report["trainer_result"]["evidence_level"] = "software_fixture"
        self.write()
        with self.assertRaisesRegex(ValueError, "real-data optimizer"):
            _grpo_adapter_from_run(self.run, config()["model"])

    def test_grpo_requires_full_model_identity_and_inventory(self):
        self.use_grpo()
        self.report["trainer_result"]["model_artifact_identity"] = "0" * 64
        self.write()
        with self.assertRaisesRegex(ValueError, "identity"):
            _grpo_adapter_from_run(self.run, config()["model"])
        self.use_grpo()
        (self.model / "unrecorded_tokenizer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory"):
            _grpo_adapter_from_run(self.run, config()["model"])

    def test_grpo_resolver_mandates_successful_independent_reload(self):
        self.use_grpo()
        configured = {**config(), "grpo_run": "training_run.json"}
        with self.assertRaisesRegex(ValueError, "independent reload"):
            _generation_adapter(configured, self.root / "config.json")
        configured["grpo_reload"] = "reload.json"
        with patch("posttrainlab.reload.validate_grpo_reload_evidence", side_effect=ValueError("numerical mismatch")) as verify:
            with self.assertRaisesRegex(ValueError, "numerical mismatch"):
                _generation_adapter(configured, self.root / "config.json")
        verify.assert_called_once_with(self.run, self.root / "reload.json")
        verification = {"reload_report_sha256": "a" * 64, "probe_binding_sha256": "b" * 64,
                        "runtime": {"device": "cpu", "dtype": "float32"}}
        files = {self.root / "reload.json": "a" * 64}
        with patch("posttrainlab.reload.validate_grpo_reload_evidence", return_value=(verification, files)):
            _, metadata, tracked = _generation_adapter(configured, self.root / "config.json")
        self.assertEqual(metadata["reload_verification"], verification)
        self.assertEqual(tracked[self.root / "reload.json"], "a" * 64)

    def test_verified_adapter_cannot_silently_change_inference_precision(self):
        self.use_grpo()
        configured = {**config(), "grpo_run": "training_run.json", "grpo_reload": "reload.json"}
        for runtime in ({"device": "cuda", "dtype": "bfloat16"}, {"device": "cpu", "dtype": "bfloat16"}, {}):
            with self.subTest(runtime=runtime), patch("posttrainlab.reload.validate_grpo_reload_evidence",
                                                    return_value=({"runtime": runtime}, {})):
                with self.assertRaisesRegex(ValueError, "generation device/dtype"):
                    _generation_adapter(configured, self.root / "config.json")

    def test_sft_explicit_reload_is_checked_without_breaking_legacy_sft(self):
        configured = {**config(), "sft_run": "training_run.json"}
        with patch("posttrainlab.reload.validate_sft_reload_evidence") as verify:
            _generation_adapter(configured, self.root / "config.json")
        verify.assert_not_called()
        configured["sft_reload"] = "reload.json"
        with patch("posttrainlab.reload.validate_sft_reload_evidence", side_effect=ValueError("stale evidence")):
            with self.assertRaisesRegex(ValueError, "stale evidence"):
                _generation_adapter(configured, self.root / "config.json")

    def test_extra_artifact_after_inference_invalidates_complete_predictions(self):
        import hashlib

        self.report["trainer_result"]["chat_template_sha256"] = hashlib.sha256(b"immutable-template").hexdigest()
        self.write()
        configuration = self.root / "config.json"
        configuration.write_text(json.dumps({**config(), "sft_run": "training_run.json"}))
        frozen = bundle(self.root / "bundle", fixture=False)
        output = self.root / "generated"

        def inference(configured, tasks, model, tokenizer, identity, partial):
            partial.write_text(json.dumps({"task_id": tasks[0]["task_id"]}) + "\n")
            (self.model / "injected_file.json").write_text("{}")
            return len(tasks), {}

        with patch("posttrainlab.cli.code_checkout", return_value=("c" * 40, False)), \
                patch("posttrainlab.generation._load_runtime", return_value=(object(), Tokenizer(), 0.01)), \
                patch("posttrainlab.generation.importlib.metadata.version", return_value="test"), \
                patch("posttrainlab.generation._inference_rows", side_effect=inference):
            result = generate_candidates(configuration, frozen, output)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "invalidated")
        self.assertIn("inventory", " ".join(result["errors"]))
        self.assertFalse((output / "predictions.jsonl").exists())
        self.assertTrue((output / "predictions.partial.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
