#!/usr/bin/env python3
"""CPU acceptance of the CUDA gate: refusal, lock identity and numerical diagnostic.

This deliberately expects a CPU-only Torch build. It never downloads a model,
installs CUDA, executes candidate code or claims that a GPU kernel passed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from posttrainlab.gpu_runtime import CUDA_LOCK, ROOT, gpu_doctor, probe_logprob_kernel, read_cuda_lock
from posttrainlab.provenance import file_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ["USE_HUB_KERNELS"] = "NO"
    environment = gpu_doctor()
    kernel = probe_logprob_kernel(device="cpu", precision="float32")
    metadata = json.loads((ROOT / "requirements/train-cu128.metadata.json").read_text())
    identities = {
        "lock": file_sha256(CUDA_LOCK) == metadata["lock"]["sha256"],
        "input": file_sha256(ROOT / metadata["input"]["path"]) == metadata["input"]["sha256"],
        "cpu_lock": file_sha256(ROOT / metadata["source_cpu_lock"]["path"]) == metadata["source_cpu_lock"]["sha256"],
    }
    expected_refusal = (environment["ok"] is False and environment["environment"]["cuda_available"] is False
                        and any("torch expected 2.9.1+cu128" in error for error in environment["errors"]))
    report = {
        "schema_version": 1, "kind": "gpu_gate_cpu_acceptance", "evidence_level": "software_fixture",
        "ok": expected_refusal and kernel["ok"] and kernel["triton_selected"] is False and all(identities.values()),
        "cpu_environment_refused_as_expected": expected_refusal, "lock_metadata_hashes_match": identities,
        "locked_package_count": len(read_cuda_lock()), "cpu_kernel_diagnostic_passed": kernel["ok"],
        "cuda_executed": False, "gpu_compatibility_verified": False,
        "pretrained_qwen35_validated": False, "model_quality_evaluated": False,
    }
    for name, value in (("environment_refusal.json", environment), ("cpu_kernel.json", kernel),
                        ("acceptance.json", report)):
        (args.output_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
