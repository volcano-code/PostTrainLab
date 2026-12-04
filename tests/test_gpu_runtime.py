"""Fail-closed CUDA prerequisites and bounded-canary result contracts, no ML imports."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab.gpu_canary import canary_config, validate_canary_results
from posttrainlab.gpu_runtime import CUDA_LOCK, normalized_name, read_cuda_lock, validate_cuda_snapshot


ROOT = Path(__file__).resolve().parents[1]


class CudaLockTests(unittest.TestCase):
    def test_generated_lock_has_complete_known_runtime(self):
        pins = read_cuda_lock()
        self.assertEqual(pins["torch"], "2.9.1+cu128")
        self.assertEqual(pins["triton"], "3.5.1")
        self.assertEqual(pins["transformers"], "5.25.1")
        self.assertGreater(len(pins), 60)
        self.assertEqual(normalized_name("CaUsAl_Conv1d"), "causal-conv1d")

    def test_reject_cpu_lock_and_unhashed_duplicate_or_executable_inputs(self):
        original = CUDA_LOCK.read_text()
        variants = [
            original.replace("torch==2.9.1+cu128", "torch==2.9.1+cpu"),
            original + "\nposttrainlab==0.7.0\n",
            original + "\ntrl==1.19.0 \\\n    --hash=sha256:" + "0" * 64 + "\n",
            original + "\n-e git+https://example.invalid/repo\n",
            original.replace("https://download.pytorch.org/whl/cu128", "https://example.invalid/whl"),
        ]
        for value in variants:
            with self.subTest(value=value[-90:]), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "invalid.lock"
                path.write_text(value)
                with self.assertRaises(ValueError):
                    read_cuda_lock(path)

    def snapshot(self):
        return {
            "python_major_minor": [3, 12], "platform": "Linux", "machine": "x86_64", "glibc": [2, 28],
            "packages": read_cuda_lock(), "optional_native_backends": [], "hub_kernels": "NO",
            "cuda_available": True, "torch_cuda_version": "12.8", "native_bfloat16_supported": True,
            "trl_api_imports": True, "selected_device": {"free_memory_bytes": 1024},
        }

    def test_valid_snapshot_is_environment_only_and_does_not_estimate_model_fit(self):
        # One KiB is not a model-fit estimate; the actual canary must allocate/train.
        self.assertEqual(validate_cuda_snapshot(self.snapshot(), read_cuda_lock()), [])

    def test_missing_locked_dependency_or_wrong_wheel_rejected(self):
        for package in ("torch", "triton", "transformers", "nvidia-cublas-cu12"):
            snapshot = self.snapshot()
            snapshot["packages"].pop(package)
            errors = validate_cuda_snapshot(snapshot, read_cuda_lock())
            self.assertTrue(any(package in error for error in errors), errors)
        snapshot = self.snapshot()
        snapshot["packages"]["torch"] = "2.9.1+cpu"
        self.assertTrue(validate_cuda_snapshot(snapshot, read_cuda_lock()))

    def test_device_backend_and_platform_failures_block(self):
        mutations = [
            ("cuda_available", False), ("torch_cuda_version", "13.0"),
            ("native_bfloat16_supported", False), ("trl_api_imports", False),
            ("optional_native_backends", ["fla"]), ("optional_native_backends", ["causal_conv1d"]),
            ("hub_kernels", None), ("hub_kernels", "YES"),
            ("python_major_minor", [3, 11]), ("platform", "Windows"), ("machine", "aarch64"),
            ("glibc", [2, 27]), ("glibc", []), ("selected_device", {"free_memory_bytes": 0}),
        ]
        for key, value in mutations:
            with self.subTest(key=key, value=value):
                snapshot = self.snapshot()
                snapshot[key] = value
                self.assertTrue(validate_cuda_snapshot(snapshot, read_cuda_lock()))


class CanaryTests(unittest.TestCase):
    def config(self):
        return json.loads((ROOT / "configs/qwen35_2b_sft_pilot.json").read_text())

    def test_canary_changes_only_step_budget_and_name(self):
        source = self.config()
        original = copy.deepcopy(source)
        result = canary_config(source)
        self.assertEqual(source, original)
        self.assertEqual(result["sft"]["max_steps"], 1)
        result["sft"]["max_steps"] = original["sft"]["max_steps"]
        result["name"] = original["name"]
        self.assertEqual(result, original)

    def test_canary_rejects_fixture_model_precision_and_other_lora_designs(self):
        for mutation in ("model", "revision", "cpu", "dtype", "lora"):
            with self.subTest(mutation=mutation):
                config = self.config()
                if mutation == "model":
                    config["model"]["id"] = "posttrainlab/random-fixture"
                elif mutation == "revision":
                    config["model"]["revision"] = "0" * 40
                elif mutation == "cpu":
                    config["sft"].update(device="cpu", dtype="float32")
                elif mutation == "dtype":
                    config["sft"]["dtype"] = "float32"
                else:
                    config["sft"]["lora"]["target_modules"] = ["in_proj_qkv"]
                with self.assertRaises(ValueError):
                    canary_config(config)

    def reports(self):
        return [
            {"kind": "cuda_environment_check", "ok": True},
            {"kind": "trl_chunked_logprob_numerical_probe", "ok": True,
             "device": "cuda", "dtype": "bfloat16", "triton_selected": True},
            {"kind": "sft_launch", "ok": True, "training_executed": True, "check_only": False,
             "trainer_result": {"global_step": 1, "evidence_level": "real_data_sft",
                                "model": {"injected_fixture": False},
                                "validation": {"finite_nonzero_gradient_observed": True},
                                "cost": {"gpu_memory": {"measured": True}}}},
            {"ok": True, "independent_process": True, "numerical_match": True,
             "trainable_parameter_bytes_match": True, "runtime": {"device": "cuda", "dtype": "bfloat16"}},
            {"kind": "qwen35_gpu_cache_probe", "ok": True, "device": "cuda", "dtype": "bfloat16",
             "cached_logits_match": True, "artifact_inputs_unchanged": True},
        ]

    def test_only_complete_measured_stages_satisfy_bounded_gate(self):
        self.assertEqual(validate_canary_results(*self.reports()), [])
        for index in range(5):
            with self.subTest(index=index):
                reports = self.reports()
                reports[index] = {"ok": True}
                self.assertTrue(validate_canary_results(*reports))

    def test_cpu_kernel_and_same_process_reload_never_satisfy_gpu_canary(self):
        for index, key, value in [(1, "device", "cpu"), (1, "triton_selected", False),
                                  (3, "independent_process", False), (3, "numerical_match", False),
                                  (4, "cached_logits_match", False), (4, "artifact_inputs_unchanged", False)]:
            with self.subTest(index=index, key=key):
                reports = self.reports()
                reports[index][key] = value
                self.assertTrue(validate_canary_results(*reports))

    def test_fixture_or_unmeasured_training_cannot_satisfy_model_gate(self):
        for key, value in [("global_step", 0), ("global_step", 2), ("evidence_level", "software_fixture"),
                           ("model", {"injected_fixture": True}),
                           ("cost", {"gpu_memory": {"measured": False}}),
                           ("validation", {"finite_nonzero_gradient_observed": False})]:
            reports = self.reports()
            reports[2]["trainer_result"][key] = value
            self.assertTrue(validate_canary_results(*reports))


if __name__ == "__main__":
    unittest.main()
