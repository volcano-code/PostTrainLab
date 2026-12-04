"""Run a provenance-bound base/SFT comparison in isolated Python processes.

Each model stage exits before the next loads weights. Candidate code is still
executed exclusively by the Docker backend, never by this process runner.
The development profile uses dev; test evaluation is an explicit config choice.
"""

from __future__ import annotations

import copy
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .provenance import canonical_sha256, file_sha256
from .training_run import _admitted_splits, _input_changes, _read_hashed

_PATHS = ("admission", "eval_protocol", "sft_config", "generation_config")


def validate_experiment_config(config: Any) -> list[str]:
    if not isinstance(config, dict):
        return ["experiment config must be an object"]
    errors = []
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        errors.append("schema_version must be 1")
    if not isinstance(config.get("name"), str) or not config["name"].strip():
        errors.append("name must be nonempty")
    for key in _PATHS:
        if not isinstance(config.get(key), str) or not config[key].strip():
            errors.append(f"{key} must be a nonempty file path")
    if config.get("split") not in ("dev", "test"):
        errors.append("split must be explicitly dev or test")
    if type(config.get("stage_timeout_seconds")) is not int or not 60 <= config["stage_timeout_seconds"] <= 21600:
        errors.append("stage_timeout_seconds must be an integer in 60..21600")
    if set(config) - {"schema_version", "name", "split", "stage_timeout_seconds", *_PATHS}:
        errors.append("unknown experiment configuration field")
    return errors


def _write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _save_report(path: Path, report: dict) -> None:
    report.pop("manifest_id", None)
    report["manifest_id"] = canonical_sha256(report)
    temporary = path.with_suffix(".tmp")
    _write_new(temporary, report)
    os.replace(temporary, path)


def _unchanged(tracked: dict[Path, str], head: str) -> None:
    from .cli import code_checkout
    changes = _input_changes(tracked)
    current, dirty = code_checkout()
    if current != head or dirty:
        changes.append("experiment source checkout changed")
    if changes:
        raise ValueError("; ".join(changes))


def _stop_process(process: subprocess.Popen) -> bool:
    """Give the managed CLI time for Docker finally blocks; return forced-kill flag."""
    if process.poll() is not None:
        return False
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    try:
        # Docker inspect + attach cleanup + force-rm can each consume their
        # bounded control-command timeout. Do not kill that cleanup prematurely.
        process.wait(timeout=45)
        return False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
        return True


def _run_stage(root: Path, name: str, arguments: list[str], timeout: int) -> tuple[dict, dict]:
    """No shell, report parsing from a dedicated file, and bounded process life."""
    report_path = root / "stages" / f"{name}.json"
    log_path = root / "logs" / f"{name}.log"
    command = [sys.executable, "-m", "posttrainlab", "--output", str(report_path), *arguments]
    source_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.update(HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="NO",
               POSTTRAINLAB_MANAGED_STAGE="1")
    started = time.perf_counter()
    timed_out = False
    forced_kill = False
    with log_path.open("xb") as log:
        process = subprocess.Popen(command, cwd=source_root, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            forced_kill = _stop_process(process)
            returncode = process.returncode
        except BaseException:
            _stop_process(process)
            raise
    result: dict = {}
    parse_error = None
    if report_path.is_file() and not report_path.is_symlink():
        try:
            result, _ = _read_hashed(report_path)
        except (OSError, ValueError) as exc:
            parse_error = f"{type(exc).__name__}: {exc}"
    else:
        parse_error = "stage did not persist a report"
    record = {
        "name": name, "arguments": arguments, "process_id": process.pid,
        "returncode": returncode, "timed_out": timed_out,
        "forced_kill": forced_kill,
        "container_cleanup_verified": False if timed_out else None,
        "wall_seconds": time.perf_counter() - started,
        "log": {"path": str(log_path.relative_to(root)), "sha256": file_sha256(log_path)},
        "report": {"path": str(report_path.relative_to(root)), "sha256": file_sha256(report_path)}
                  if report_path.is_file() and not report_path.is_symlink() else None,
        "ok": returncode == 0 and not timed_out and parse_error is None and result.get("ok") is True,
        "errors": ([parse_error] if parse_error else []) + result.get("errors", []),
    }
    return record, result


def _prepare(config_path: Path, output: Path) -> tuple[dict, dict, dict[Path, str], str, dict]:
    from .cli import code_checkout
    from .code_eval import validate_eval_protocol
    from .generation import validate_generation_config
    from .sft import validate_sft_config
    from .training_run import launch_sft

    config, digest = _read_hashed(config_path)
    errors = validate_experiment_config(config)
    if errors:
        raise ValueError("; ".join(errors))
    paths = {key: (config_path.parent / config[key]).resolve() for key in _PATHS}
    tracked = {config_path: digest}
    values = {}
    for key, path in paths.items():
        values[key], tracked[path] = _read_hashed(path)
    for key, validate in (("sft_config", validate_sft_config),
                          ("generation_config", validate_generation_config),
                          ("eval_protocol", validate_eval_protocol)):
        errors = validate(values[key])
        if errors:
            raise ValueError(f"invalid {key}: " + "; ".join(errors))
    generation, sft, protocol = (values[key] for key in ("generation_config", "sft_config", "eval_protocol"))
    if generation.get("sft_run") is not None:
        raise ValueError("baseline generation config cannot contain an adapter")
    for key in ("id", "revision", "trust_remote_code"):
        if generation["model"][key] != sft["model"][key]:
            raise ValueError("base generation and SFT must use the same immutable model")
    if generation["generation"] != protocol["generation"]:
        raise ValueError("generation budget must match the evaluation protocol")
    if any(generation["runtime"][key] != sft["sft"][key] for key in ("device", "dtype")):
        raise ValueError("training, reload and evaluation must use the same device and dtype")
    selected = _admitted_splits(values["admission"], paths["admission"].parent)
    preflight = launch_sft(paths["sft_config"], paths["admission"], output / "sft", check_only=True)
    if preflight.get("ok") is not True:
        raise ValueError("SFT input preflight failed: " + "; ".join(preflight.get("errors", [])))
    # Recheck all data used by SFT; a dev experiment does not open test contents.
    for split in ("train", "dev"):
        tracked[selected[split]["path"]] = selected[split]["sha256"]
    head, dirty = code_checkout()
    if dirty or not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("experiment requires a clean committed PostTrainLab checkout")
    _unchanged(tracked, head)
    return config, paths, tracked, head, values


def _bind_stage_files(root: Path, name: str, tracked: dict[Path, str]) -> None:
    directories = {
        "freeze_tasks": "bundle", "base_generation": "base_generation",
        "base_evaluation": "base_evaluation", "sft": "sft", "reload": "sft",
        "sft_generation": "sft_generation", "sft_evaluation": "sft_evaluation",
    }
    if name not in directories:
        return
    directory = root / directories[name]
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"stage {name} did not create its artifact directory")
    files = sorted(directory.rglob("*"))
    if not any(path.is_file() for path in files):
        raise ValueError(f"stage {name} produced no artifacts")
    for path in files:
        if path.is_symlink():
            raise ValueError("experiment artifacts cannot contain symlinks")
        if path.is_file():
            actual = file_sha256(path)
            if path in tracked and actual != tracked[path]:
                raise ValueError(f"a prior stage artifact changed: {path.name}")
            tracked[path] = actual


def run_experiment(config_path: Path, output_dir: Path, *, check_only: bool = False) -> dict:
    """Fresh run only; a failed or partial experiment is never a model comparison."""
    started = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "base_sft_experiment", "ok": False,
        "status": "validation_failed", "check_only": check_only, "fixture": False,
        "experiment_executed": False, "model_quality_comparison": False,
        "gpu_execution_verified": False, "hardware_preflight_executed": False,
        "optimizer_resume_verified": False, "stages": [], "errors": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output = Path(output_dir)
    owned = False
    tracked: dict[Path, str] = {}
    head = None
    try:
        if output.exists() or output.is_symlink():
            raise ValueError("output directory already exists; use a fresh experiment directory")
        if os.name != "posix":
            raise ValueError("experiment execution requires POSIX process groups and a local Linux Docker backend")
        output = output.resolve()
        config_path = Path(config_path).resolve()
        config, paths, tracked, head, values = _prepare(config_path, output)
        report.update(config=copy.deepcopy(config), code_revision=head, code_dirty=False,
                      inputs={str(path): digest for path, digest in tracked.items()},
                      admission_id=values["admission"]["manifest_id"], split=config["split"],
                      model=values["generation_config"]["model"])
        if check_only:
            report.update(ok=True, status="inputs_validated")
            return report
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
        owned = True
        for directory in ("stages", "logs", "configs"):
            (output / directory).mkdir(mode=0o700)
        # Immutable snapshots supply child stages; original inputs remain tracked.
        for key in ("eval_protocol", "sft_config", "generation_config"):
            snapshot = output / "configs" / f"{key}.json"
            _write_new(snapshot, values[key])
            tracked[snapshot] = file_sha256(snapshot)
            paths[key] = snapshot
        sft_generation = copy.deepcopy(values["generation_config"])
        sft_generation["sft_run"] = str(output / "sft" / "training_run.json")
        adapted_config = output / "configs" / "sft_generation.json"
        _write_new(adapted_config, sft_generation)
        tracked[adapted_config] = file_sha256(adapted_config)
        bundle = output / "bundle" / "bundle_manifest.json"
        runtime = values["generation_config"]["runtime"]
        stages = [
            ("doctor", ["doctor", "--training"] + (["--require-gpu"] if runtime["device"] == "cuda" else [])),
            ("sandbox", ["sandbox-doctor", "--protocol", str(paths["eval_protocol"])]),
            ("freeze_tasks", ["prepare-code-eval", "--admission", str(paths["admission"]),
                               "--protocol", str(paths["eval_protocol"]), "--split", config["split"],
                               "--output-dir", str(output / "bundle")]),
            ("base_generation", ["generate-code", "--config", str(paths["generation_config"]),
                                  "--bundle", str(bundle), "--run-dir", str(output / "base_generation")]),
            ("base_evaluation", ["evaluate-code", "--bundle", str(bundle),
                                  "--predictions", str(output / "base_generation" / "predictions.jsonl"),
                                  "--generation-manifest", str(output / "base_generation" / "generation_manifest.json"),
                                  "--output-dir", str(output / "base_evaluation")]),
            ("sft", ["sft", "--config", str(paths["sft_config"]), "--admission", str(paths["admission"]),
                      "--run-dir", str(output / "sft")]),
            ("reload", ["verify-sft-reload", "--training-run", str(output / "sft" / "training_run.json"),
                         "--report", str(output / "sft" / "reload_verification.json"),
                         "--device", runtime["device"], "--dtype", runtime["dtype"]]),
            ("sft_generation", ["generate-code", "--config", str(adapted_config), "--bundle", str(bundle),
                                 "--run-dir", str(output / "sft_generation")]),
            ("sft_evaluation", ["evaluate-code", "--bundle", str(bundle),
                                 "--predictions", str(output / "sft_generation" / "predictions.jsonl"),
                                 "--generation-manifest", str(output / "sft_generation" / "generation_manifest.json"),
                                 "--output-dir", str(output / "sft_evaluation")]),
            ("comparison", ["compare-code-eval", str(output / "base_evaluation" / "evaluation_manifest.json"),
                             str(output / "sft_evaluation" / "evaluation_manifest.json")]),
        ]
        report.update(status="running", experiment_executed=True,
                      stage_order=[name for name, _ in stages])
        _save_report(output / "experiment_manifest.json", report)
        for name, arguments in stages:
            _unchanged(tracked, head)
            stage, result = _run_stage(output, name, arguments, config["stage_timeout_seconds"])
            report["stages"].append(stage)
            _save_report(output / "experiment_manifest.json", report)
            if not stage["ok"]:
                raise RuntimeError(f"stage {name} failed; inspect {stage['log']['path']}")
            if stage["report"]:
                tracked[output / stage["report"]["path"]] = stage["report"]["sha256"]
            _bind_stage_files(output, name, tracked)
            if name == "doctor":
                report["hardware_preflight_executed"] = True
            if name == "reload" and (result.get("evidence_level") != "real_data_sft"
                                     or result.get("independent_process") is not True):
                raise RuntimeError("reload did not verify real SFT in an independent process")
            if name == "comparison":
                if result.get("fixture") is not False or result.get("model_quality_comparison") is not True:
                    raise RuntimeError("the experiment requires real model evaluations")
                report["comparison"] = result
            _unchanged(tracked, head)
        report.update(ok=True, status="completed", model_quality_comparison=True,
                      gpu_execution_verified=runtime["device"] == "cuda")
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report.update(ok=False, status="failed" if owned else "validation_failed",
                      model_quality_comparison=False, gpu_execution_verified=False)
    finally:
        report["total_wall_seconds"] = time.perf_counter() - started
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        if owned:
            report["tracked_sha256"] = {str(path): digest for path, digest in tracked.items()}
            _save_report(output / "experiment_manifest.json", report)
    return report
