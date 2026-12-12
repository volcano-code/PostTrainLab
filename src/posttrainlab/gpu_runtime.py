"""A pinned CUDA environment gate; passing it is not a model training result.

Optional ML imports remain inside the executable checks.  The pure validators
also run in the dependency-free CI jobs.  Wheel hashes protect installation;
installed distribution versions alone do not attest to installed file bytes.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from .provenance import file_sha256


ROOT = Path(__file__).resolve().parents[2]
CUDA_LOCK = ROOT / "requirements" / "train-cu128.lock"
_OPTIONAL_BACKENDS = {"fla": "flash-linear-attention", "causal_conv1d": "causal-conv1d"}


def normalized_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_cuda_lock(path: Path = CUDA_LOCK) -> dict[str, str]:
    """Accept the generated, platform-specific hash lock, not arbitrary pip input."""
    pins: dict[str, str] = {}
    current = None
    hashes = 0
    options = {
        "--index-url https://pypi.org/simple",
        "--extra-index-url https://download.pytorch.org/whl/cu128",
        "--only-binary :all:",
    }
    seen_options = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip().removesuffix("\\").strip()
        if not line or line.startswith("#"):
            continue
        if line in options:
            seen_options.add(line)
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9.+_-]+)", line)
        if match:
            if current is not None and not hashes:
                raise ValueError(f"CUDA lock has no SHA256 for {current}")
            current, version = normalized_name(match[1]), match[2]
            if current in pins:
                raise ValueError(f"duplicate CUDA lock package: {current}")
            pins[current], hashes = version, 0
        elif re.fullmatch(r"--hash=sha256:[0-9a-f]{64}", line) and current is not None:
            hashes += 1
        else:
            raise ValueError("unsupported line in the platform-specific CUDA hash lock")
    if not pins or not hashes or seen_options != options:
        raise ValueError("CUDA lock must have package hashes and the exact official wheel indexes")
    expected = {"torch": "2.9.1+cu128", "trl": "1.19.0", "transformers": "5.25.1",
                "peft": "0.22.0", "triton": "3.5.1"}
    if any(pins.get(name) != version for name, version in expected.items()):
        raise ValueError("CUDA lock differs from the supported training API baseline")
    return pins


def validate_cuda_snapshot(snapshot: dict, pins: dict[str, str]) -> list[str]:
    """Judge measured facts without importing ML dependencies or claiming execution."""
    errors = []
    if snapshot.get("python_major_minor") != [3, 12]:
        errors.append("CUDA profile requires Python 3.12")
    if snapshot.get("platform") != "Linux" or snapshot.get("machine") != "x86_64":
        errors.append("CUDA profile requires Linux x86_64")
    libc = snapshot.get("glibc", [])
    if not isinstance(libc, list) or len(libc) != 2 or any(type(n) is not int for n in libc) or tuple(libc) < (2, 28):
        errors.append("CUDA wheels require glibc >=2.28")
    packages = snapshot.get("packages", {})
    for name, version in pins.items():
        if packages.get(name) != version:
            errors.append(f"CUDA lock mismatch: {name} expected {version}, found {packages.get(name)!r}")
    if snapshot.get("optional_native_backends"):
        errors.append("baseline forbids optional fla/causal_conv1d packages; use a clean locked environment")
    if snapshot.get("hub_kernels") != "NO":
        errors.append("USE_HUB_KERNELS must be NO before importing Transformers")
    if snapshot.get("cuda_available") is not True:
        errors.append("CUDA GPU unavailable")
    if snapshot.get("torch_cuda_version") != "12.8":
        errors.append("Torch must be built for CUDA 12.8")
    if snapshot.get("native_bfloat16_supported") is not True:
        errors.append("selected CUDA device must support native bfloat16")
    if snapshot.get("trl_api_imports") is not True:
        errors.append("SFT/DPO/GRPO training APIs did not import successfully")
    memory = snapshot.get("selected_device", {}).get("free_memory_bytes")
    if type(memory) is not int or memory <= 0:
        errors.append("selected CUDA device has no measured free memory")
    return errors


def gpu_doctor() -> dict:
    """Inspect the selected device and every locked version without loading a model."""
    report = {
        "schema_version": 1, "kind": "cuda_environment_check", "ok": False, "errors": [],
        "training_executed": False, "model_loaded": False,
        "gpu_compatibility_verified": False, "full_experiment_memory_fit_verified": False,
        "model_quality_evaluated": False,
        "scope": "installed versions, native-backend policy, API imports and CUDA device properties only",
        "installed_package_bytes_verified": False,
    }
    snapshot = {
        "python": platform.python_version(), "python_major_minor": list(sys.version_info[:2]),
        "platform": platform.system(), "machine": platform.machine(),
        "hub_kernels": os.environ.get("USE_HUB_KERNELS"), "packages": {},
        "optional_native_backends": [], "cuda_available": False, "selected_device": {},
        "trl_api_imports": False, "native_bfloat16_supported": False,
    }
    report["environment"] = snapshot
    try:
        pins = read_cuda_lock()
        report["lock"] = {"path": str(CUDA_LOCK), "sha256": file_sha256(CUDA_LOCK), "packages": len(pins)}
        libc_name, libc_version = platform.libc_ver()
        snapshot["libc"] = {"name": libc_name, "version": libc_version}
        snapshot["glibc"] = [int(x) for x in libc_version.split(".")[:2]] if libc_name == "glibc" else []
        snapshot["packages"] = {
            normalized_name(dist.metadata["Name"]): dist.version
            for dist in importlib.metadata.distributions() if dist.metadata.get("Name")
        }
        for module, distribution in _OPTIONAL_BACKENDS.items():
            if distribution in snapshot["packages"] or importlib.util.find_spec(module) is not None:
                snapshot["optional_native_backends"].append(module)
        try:
            import torch
            snapshot["torch_cuda_version"] = torch.version.cuda
            snapshot["cuda_available"] = torch.cuda.is_available()
            if snapshot["cuda_available"]:
                selected = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(selected)
                free, total = torch.cuda.mem_get_info(selected)
                snapshot["native_bfloat16_supported"] = torch.cuda.is_bf16_supported(including_emulation=False)
                snapshot["visible_device_count"] = torch.cuda.device_count()
                snapshot["compiled_cuda_architectures"] = torch.cuda.get_arch_list()
                snapshot["selected_device"] = {
                    "index": selected, "name": props.name, "compute_capability": [props.major, props.minor],
                    "total_memory_bytes": total, "free_memory_bytes": free,
                }
                try:
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
                        capture_output=True, text=True, timeout=10, check=True,
                    )
                    snapshot["nvidia_smi"] = result.stdout.strip().splitlines()
                except (OSError, subprocess.SubprocessError):
                    snapshot["nvidia_smi"] = None  # Diagnostic only; actual kernel execution is the gate.
        except Exception as exc:
            report["errors"].append(f"CUDA inspection failed: {type(exc).__name__}: {exc}")
        # Avoid importing an unsupported training stack just to report its missing versions.
        if all(snapshot["packages"].get(name) == pins[name]
               for name in ("torch", "transformers", "trl", "peft")):
            try:
                import trl
                for name in ("SFTConfig", "SFTTrainer", "DPOConfig", "DPOTrainer", "GRPOConfig", "GRPOTrainer"):
                    getattr(trl, name)
                snapshot["trl_api_imports"] = True
            except Exception as exc:
                report["errors"].append(f"training imports failed: {type(exc).__name__}: {exc}")
        report["errors"].extend(validate_cuda_snapshot(snapshot, pins))
        report["ok"] = not report["errors"]
    except Exception as exc:
        report["errors"].append(f"environment inspection failed: {type(exc).__name__}: {exc}")
    return report


def probe_logprob_kernel(*, device: str = "cuda", precision: str = "bfloat16") -> dict:
    """Actual chunked forward/backward against dense FP32, on the stated device.

    CPU float32 is available solely to verify this diagnostic in CI.  Its result
    explicitly does not satisfy the CUDA canary's Triton/bfloat16 requirement.
    """
    import torch
    from trl.kernels.chunked_logprob import ChunkedLogProbFunction, _use_triton

    if (device, precision) not in {("cuda", "bfloat16"), ("cuda", "float32"), ("cpu", "float32")}:
        raise ValueError("kernel probe supports CUDA bfloat16, CUDA float32 or diagnostic CPU float32")
    torch.manual_seed(20261204)
    if device == "cuda":
        torch.cuda.manual_seed_all(20261204)
    dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
    hidden = (torch.randn(6, 32, device=device, dtype=dtype) * .1).requires_grad_()
    weight = (torch.randn(2051, 32, device=device, dtype=dtype) * .1).requires_grad_()
    targets = torch.tensor([0, 1, 1023, 1024, 2048, 2050], device=device, dtype=torch.long)
    dense_hidden = hidden.detach().float().requires_grad_()
    dense_weight = weight.detach().float().requires_grad_()
    logps = ChunkedLogProbFunction.apply(hidden, weight, None, targets, 1.0, 1024, None, 1.0, (), None, None)[0]
    dense = (dense_hidden @ dense_weight.T).log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
    (-logps.mean()).backward()
    (-dense.mean()).backward()
    comparisons = {}
    atol, rtol = ((2e-4, .02) if precision == "bfloat16" else (2e-6, 2e-5))
    for name, actual, expected in (("log_probs", logps, dense),
                                   ("hidden_grad", hidden.grad, dense_hidden.grad),
                                   ("weight_grad", weight.grad, dense_weight.grad)):
        expected = expected.to(dtype=actual.dtype).float()
        actual = actual.float()
        comparisons[name] = {
            "finite": bool(torch.isfinite(actual).all().item()),
            "max_absolute_error": float((actual - expected).abs().max().item()),
            "matches": bool(torch.allclose(actual, expected, atol=atol, rtol=rtol)),
        }
    if device == "cuda":
        torch.cuda.synchronize()
    return {
        "schema_version": 1, "kind": "trl_chunked_logprob_numerical_probe",
        "ok": all(x["finite"] and x["matches"] for x in comparisons.values()),
        "device": device, "dtype": precision, "triton_selected": _use_triton(torch.device(device)),
        "tokens": 6, "hidden_size": 32, "vocabulary": 2051, "chunk_size": 1024,
        "seed": 20261204, "seed_search_performed": False, "comparisons": comparisons,
        "tolerances": {"atol": atol, "rtol": rtol}, "training_executed": False,
        "model_quality_evaluated": False, "pretrained_qwen35_validated": False,
        "scope": "standalone kernel forward and both gradients; no model, optimizer or production-size memory claim",
    }
