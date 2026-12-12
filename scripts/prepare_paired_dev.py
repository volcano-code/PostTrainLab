#!/usr/bin/env python3
"""Freeze paired DEV inputs from an intact, completed 2B base/SFT experiment.

No model loading, training, execution of candidates or reading held-out tasks.
The original experiment directory must remain available at its original path.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from posttrainlab.code_eval import _self_hash, _validate_generation, _write_json, load_eval_bundle
from posttrainlab.comparison import compare_evaluations
from posttrainlab.experiment import _bind_stage_files
from posttrainlab.generation import _generation_adapter, validate_generation_config
from posttrainlab.phase32 import build_plan
from posttrainlab.provenance import REVISION, canonical_sha256, file_sha256
from posttrainlab.repair_data import prepare_repair_bundle
from posttrainlab.training_run import _input_changes, _read_hashed

ROOT = Path(__file__).resolve().parents[1]
_ADMISSION = "evidence/mbpp-admission-2026-12-03.json"
_STAGES = ["doctor", "sandbox", "freeze_tasks", "base_generation", "base_evaluation",
           "sft", "reload", "sft_generation", "sft_evaluation", "comparison"]


_STAGE_RESULTS = {
    "freeze_tasks": "bundle/bundle_manifest.json", "sft": "sft/training_run.json",
    "reload": "sft/reload_verification.json",
    **{f"{arm}_{step}": f"{arm}_{step}/{step}_manifest.json"
       for arm in ("base", "sft") for step in ("generation", "evaluation")},
}


def _config(root: Path) -> dict:
    config, _ = _read_hashed(ROOT / "configs/qwen35_2b_repair_generation.json")
    config.update(sft_run=str(root / "sft/training_run.json"),
                  sft_reload=str(root / "sft/reload_verification.json"))
    errors = validate_generation_config(config)
    if errors:
        raise ValueError("; ".join(errors))
    return config


def _check_dev_bundle(bundle: dict, plan: dict) -> None:
    admission, digest = _read_hashed(ROOT / _ADMISSION)
    files = admission["output_files"]
    if (digest != plan["inputs_sha256"][_ADMISSION] or bundle["fixture"] is not False
            or bundle["split"] != "dev" or bundle["task_count"] != plan["split_counts"]["dev"]
            or bundle["admission_id"] != plan["admission_id"] or bundle["admission_sha256"] != digest
            or bundle["source"] != admission["source"]
            or bundle["source_split_sha256"] != files["dev.jsonl"]["sha256"]
            or bundle["source_verifiers_sha256"] != files["verifiers/dev.jsonl"]["sha256"]):
        raise ValueError("expected the full admitted Phase 3.2 DEV split and verifiers")


def _check_adapter(adapter: dict | None, revision: str) -> None:
    if (not adapter or adapter.get("training_method") != "sft"
            or adapter.get("sft_variant") != "admitted_single_turn"
            or adapter.get("reload_verification", {}).get("verification_code_revision") != revision):
        raise ValueError("a verified single-turn SFT adapter from the same experiment is required")


def _check_experiment(report: dict, config: dict, plan: dict) -> None:
    _self_hash(report, "manifest_id")
    expected, _ = _read_hashed(ROOT / "configs/qwen35_2b_sft_experiment.json")
    if (report.get("kind") != "base_sft_experiment" or report.get("schema_version") != 1
            or report.get("status") != "completed" or report.get("split") != "dev"
            or report.get("errors") != [] or report.get("policies") != ["base", "sft"]
            or any(report.get(k) is not True for k in ("ok", "experiment_executed",
                   "gpu_execution_verified", "hardware_preflight_executed", "model_quality_comparison"))
            or any(report.get(k) is not False for k in ("check_only", "fixture", "code_dirty"))
            or not REVISION.fullmatch(report.get("code_revision", ""))
            or report.get("admission_id") != plan["admission_id"] or report.get("config") != expected
            or report.get("model") != config["model"] or report.get("stage_order") != _STAGES
            or [s["name"] for s in report["stages"]] != _STAGES):
        raise ValueError("requires a completed, real two-policy Phase 3.2 DEV experiment")


def _check_inputs(inputs: dict, tracked: dict, plan: dict) -> None:
    """Check external input identities without following experiment-supplied paths."""
    pins = plan["inputs_sha256"]
    files = _read_hashed(ROOT / _ADMISSION)[0]["output_files"]
    expected = {name: pins["configs/" + name] for name in (
        "qwen35_2b_sft_experiment.json", "qwen35_2b_sft_pilot.json",
        "qwen35_2b_generation.json", "mbpp_code_eval_v1.json")}
    expected["admission_manifest.json"] = pins[_ADMISSION]
    for split in ("train.jsonl", "dev.jsonl"):
        expected[split] = files[split]["sha256"]
    if (len(inputs) != len(expected) or {Path(k).name: h for k, h in inputs.items()} != expected
            or any(tracked.get(k) != h for k, h in inputs.items())):
        raise ValueError("experiment input fingerprints differ from the frozen study")


def _evidence(root: Path, report: dict) -> dict[Path, str]:
    """Only inspect known local artifacts. Never follow paths supplied by a manifest."""
    tracked = {}
    for stage in report["stages"]:
        name = stage["name"]
        if (stage["ok"] is not True or stage["returncode"] != 0
                or stage["timed_out"] is not False or stage["forced_kill"] is not False):
            raise ValueError(f"unsuccessful experiment stage: {name}")
        for field, relative in (("report", f"stages/{name}.json"), ("log", f"logs/{name}.log")):
            path = root / relative
            if (not path.is_file() or path.resolve() != path or stage[field]["path"] != relative
                    or file_sha256(path) != stage[field]["sha256"]):
                raise ValueError(f"invalid stage evidence: {relative}")
            tracked[path] = stage[field]["sha256"]
        _bind_stage_files(root, name, tracked)
        result = _read_hashed(root / "stages" / f"{name}.json")[0]
        if result.get("ok") is not True:
            raise ValueError(f"unsuccessful stage report: {name}")
        if name in _STAGE_RESULTS and result != _read_hashed(root / _STAGE_RESULTS[name])[0]:
            raise ValueError(f"stage report differs from its artifact: {name}")
        if name == "comparison" and result != report["comparison"]:
            raise ValueError("comparison stage differs from experiment summary")
    for key in ("sft_config", "eval_protocol", "generation_config", "sft_generation"):
        path = root / "configs" / f"{key}.json"
        if path.resolve() != path or not path.is_file():
            raise ValueError("missing experiment configuration snapshot")
        tracked[path] = file_sha256(path)
    # Logs are fingerprinted by each stage, not in experiment.tracked_sha256.
    declared = {k: v for k, v in report["tracked_sha256"].items() if k not in report["inputs"]}
    if declared != {str(p): h for p, h in tracked.items() if p.parent != root / "logs"}:
        raise ValueError("experiment artifact inventory or fingerprint mismatch")
    return tracked


def _validate_sources(root: Path, report: dict, config: dict, plan: dict, tracked: dict) -> dict:
    bundle_path = root / "bundle/bundle_manifest.json"
    bundle, _, _ = load_eval_bundle(bundle_path, include_private=True)
    _check_dev_bundle(bundle, plan)
    if bundle["protocol"] != _read_hashed(ROOT / "configs/mbpp_code_eval_v1.json")[0]:
        raise ValueError("experiment used a different single-turn evaluation protocol")

    _, adapter, inputs = _generation_adapter(config, root / "configs/sft_generation.json")
    _check_adapter(adapter, report["code_revision"])
    if any(tracked.get(path) != digest for path, digest in inputs.items()):
        raise ValueError("untracked training or reload evidence")
    sft, _ = _read_hashed(Path(config["sft_run"]))
    if (sft["identity"]["admission_id"] != bundle["admission_id"]
            or sft["identity"]["admission_sha256"] != bundle["admission_sha256"]
            or sft["identity"]["code_revision"] != report["code_revision"]
            or sft["identity"]["config_sha256"] != tracked[root / "configs/sft_config.json"]
            or sft["trainer_result"]["config"] != _read_hashed(ROOT / "configs/qwen35_2b_sft_pilot.json")[0]
            or sft["trainer_result"]["global_step"] != plan["training_steps"]["sft"]):
        raise ValueError("SFT launch differs from the pinned study")
    generation = _read_hashed(ROOT / "configs/qwen35_2b_generation.json")[0]
    for arm in ("base", "sft"):
        snapshot = root / "configs" / ("generation_config.json" if arm == "base" else "sft_generation.json")
        expected = dict(generation)
        if arm == "sft":
            expected.update(sft_run=config["sft_run"], sft_reload=config["sft_reload"])
        folder = root / f"{arm}_generation"
        gen, digest = _read_hashed(folder / "generation_manifest.json")
        _validate_generation(gen, bundle, tracked[folder / "predictions.jsonl"], bundle["task_count"], False)
        evaluation, _ = _read_hashed(root / f"{arm}_evaluation/evaluation_manifest.json")
        if (gen["task_ids"] != bundle["task_ids"] or gen["code_revision"] != report["code_revision"]
                or gen["config"] != expected or gen["config_sha256"] != tracked[snapshot]
                or gen["bundle_manifest_sha256"] != tracked[bundle_path] or gen["code_dirty"] is not False
                or gen["policy"]["base_model_revision"] != config["model"]["revision"]
                or gen["policy"]["base_model_id"] != config["model"]["id"]
                or gen["adapter"] != (adapter if arm == "sft" else None)
                or gen["policy"]["adapter_sha256"] != (adapter["sha256"] if arm == "sft" else None)
                or evaluation["generation_manifest_sha256"] != digest
                or evaluation["generation_manifest_id"] != gen["manifest_id"]
                or evaluation["code_revision"] != report["code_revision"]
                or evaluation["task_ids"] != bundle["task_ids"] or evaluation["policy"] != gen["policy"]):
            raise ValueError(f"{arm} generation/evaluation linkage differs")
    comparison = compare_evaluations(root / "base_evaluation/evaluation_manifest.json",
                                     root / "sft_evaluation/evaluation_manifest.json")
    if (not comparison["ok"] or comparison["model_quality_comparison"] is not True
            or comparison["split"] != "dev" or comparison["task_count"] != bundle["task_count"]
            or comparison["bundle_id"] != bundle["bundle_id"]
            or report["comparison"] != comparison or report["comparisons"] != {"base_vs_sft": comparison}):
        raise ValueError("source comparison does not reproduce from the intact experiment")
    return adapter


def _command(output: Path) -> str:
    return shlex.join([sys.executable, "-m", "posttrainlab", "repair-paired",
                       "--config", str(output / "generation.json"),
                       "--bundle", str(output / "bundle/repair_manifest.json"),
                       "--run-dir", str(output.with_name(output.name + "-run"))])


def validate_experiment(experiment: Path) -> tuple[dict, dict, dict, dict, dict[Path, str]]:
    """Return the pinned plan, experiment, repair config, verified adapter and local file hashes."""
    if experiment.is_symlink() or experiment.name != "experiment_manifest.json":
        raise ValueError("use the original experiment_manifest.json")
    source = experiment.resolve()
    root = source.parent
    plan = build_plan(ROOT)
    report, digest = _read_hashed(source)
    config = _config(root)
    _check_experiment(report, config, plan)
    _check_inputs(report["inputs"], report["tracked_sha256"], plan)
    bundle = root / "bundle/bundle_manifest.json"
    if bundle.resolve() != bundle:
        raise ValueError("source bundle symlinks are forbidden")
    _check_dev_bundle(_read_hashed(bundle)[0], plan)
    tracked = _evidence(root, report)
    tracked[source] = digest
    adapter = _validate_sources(root, report, config, plan, tracked)
    return plan, report, config, adapter, tracked


def prepare(experiment: Path, output_dir: Path) -> dict:
    source = experiment.resolve()
    root, output = source.parent, output_dir.resolve()
    if output_dir.is_symlink() or output.exists() or output.is_relative_to(root):
        raise ValueError("output must be a fresh directory outside the experiment")
    plan, report, config, adapter, tracked = validate_experiment(experiment)
    protocol = ROOT / "configs/mbpp_repair_v1.json"
    tracked[protocol] = plan["inputs_sha256"]["configs/mbpp_repair_v1.json"]
    tracked[ROOT / "configs/qwen35_2b_repair_generation.json"] = plan["inputs_sha256"][
        "configs/qwen35_2b_repair_generation.json"]
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        bundle = prepare_repair_bundle(root / "bundle/bundle_manifest.json", protocol, output / "bundle")
        _write_json(output / "generation.json", config)
        if _input_changes(tracked):
            raise ValueError("original inputs changed during preparation")
        manifest = {
            "schema_version": 1, "kind": "paired_dev_inputs", "ok": True, "split": "dev",
            "study_id": plan["study_id"], "experiment_id": report["manifest_id"],
            "experiment_sha256": tracked[source], "source_code_revision": report["code_revision"],
            "source_sha256": {str(path): sha for path, sha in tracked.items()},
            "adapter_sha256": adapter["sha256"], "task_count": bundle["task_count"],
            "bundle_id": bundle["bundle_id"], "bundle_sha256": file_sha256(output / "bundle/repair_manifest.json"),
            "generation_config_sha256": file_sha256(output / "generation.json"),
            "training_executed": False, "paired_evaluation_executed": False,
            "model_weights_loaded": False, "test_contents_opened": False,
        }
        manifest["manifest_id"] = canonical_sha256(manifest)
        _write_json(output / "paired_inputs.json", manifest)
        return manifest
    except BaseException:
        shutil.rmtree(output)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = prepare(args.experiment, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError) as exc:
        print(f"Paired DEV preparation failed: {exc}", file=sys.stderr)
        return 2
    output = args.output_dir.resolve()
    print(f"Frozen {report['task_count']} DEV tasks: {output / 'paired_inputs.json'}")
    print(_command(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
