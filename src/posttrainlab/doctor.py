"""Read-only capability checks; CPU success never implies GPU training success."""

from __future__ import annotations

import importlib
import platform
import sys

from .provenance import package_versions


def doctor(*, training: bool = False, require_gpu: bool = False) -> dict:
    versions = package_versions()
    errors = []
    report = {
        "python": platform.python_version(), "platform": platform.system(),
        "packages": versions, "training_checked": training,
        "gpu": {"checked": require_gpu}, "training_executed": False,
    }
    if sys.version_info < (3, 11):
        errors.append("Python >=3.11 is required")
    if training:
        if versions["trl"] != "1.19.0":
            errors.append("training profile requires trl==1.19.0")
        for dependency in ("torch", "transformers", "peft", "accelerate", "datasets"):
            if versions[dependency] is None:
                errors.append(f"missing training dependency: {dependency}")
        if not errors:
            try:
                trl = importlib.import_module("trl")
                for api in ("SFTConfig", "SFTTrainer", "GRPOConfig", "GRPOTrainer", "DPOConfig", "DPOTrainer"):
                    getattr(trl, api)
                report["trl_api_imports"] = "passed"
                report["trl_api_scope"] = "sft_dpo_and_synchronous_grpo; asynchronous backends are separate checks"
            except Exception as exc:
                errors.append(f"training API import failed: {type(exc).__name__}: {exc}")
    if require_gpu:
        try:
            torch = importlib.import_module("torch")
            available = torch.cuda.is_available()
            report["gpu"] = {"checked": True, "cuda_available": available, "devices": []}
            if not available:
                errors.append("CUDA GPU unavailable")
            else:
                for index in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(index)
                    report["gpu"]["devices"].append({
                        "index": index, "name": props.name,
                        "total_memory_bytes": props.total_memory,
                        "compute_capability": [props.major, props.minor],
                    })
                report["gpu"]["torch_cuda_version"] = torch.version.cuda
        except Exception as exc:
            errors.append(f"GPU inspection failed: {type(exc).__name__}: {exc}")
    report.update(ok=not errors, errors=errors)
    report["scope"] = "imports and device visibility only; no model load, gradient update, or memory-fit test"
    return report

