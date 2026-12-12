#!/usr/bin/env python3
"""Summarize a completed ten-stage base/SFT DEV pilot without rerunning the model or sandbox."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.code_eval import _digest, _integer, _jsonl, _number, _write_json
from posttrainlab.comparison import _load_run
from posttrainlab.generation import _eos_token_ids, validate_generated_tokens
from posttrainlab.provenance import canonical_sha256
from posttrainlab.training_run import _input_changes, _read_hashed
from scripts.prepare_paired_dev import validate_experiment


def _measure(value):
    if value is not None and not _number(value):
        raise ValueError("cost must be finite and nonnegative or missing")
    return value


def _policy(generation: dict, predictions: list, evaluation: dict, grades: list) -> dict:
    """Grading status is exclusive. Length termination can overlap any status."""
    by_id = {p["task_id"]: p for p in predictions}
    if (not grades or len(by_id) != len(predictions) or len(grades) != len(predictions)
            or set(by_id) != {g["task_id"] for g in grades}):
        raise ValueError("prediction coverage differs from the graded task set")
    costs = generation["costs"]
    config = evaluation["generation_config"]
    resolved = costs["resolved_generation_config"]
    if resolved != evaluation["resolved_generation_config"]:
        raise ValueError("resolved generation settings differ")
    eos = _eos_token_ids(resolved["eos_token_id"], None)
    maximum = config["max_new_tokens"]
    linked = ("task_sha256", "policy_sha256", "prompt_tokens", "completion_tokens")
    truncated = truncated_failures = 0
    for grade in grades:
        p = by_id[grade["task_id"]]
        # The stored sequence contains only the generated suffix, including any EOS.
        ids, stop = validate_generated_tokens(p["completion_token_ids"], [], maximum, eos)
        if (any(p[key] != grade[key] for key in linked)
                or not _integer(p["prompt_tokens"], 1) or p["prompt_tokens"] > config["max_prompt_tokens"]
                or not _integer(p["completion_tokens"], 1) or len(ids) != p["completion_tokens"]
                or p["termination"] != stop or p["eos_emitted"] is not (stop == "eos")
                or p["token_budget_reached"] is not (len(ids) == maximum)
                or not _number(p["wall_seconds"]) or not _number(grade["generation_wall_seconds"])
                or p["wall_seconds"] != grade["generation_wall_seconds"]
                or not _number(grade["execution_wall_seconds"])):
            raise ValueError("prediction, termination or measured cost differs from grading")
        if stop == "length":
            truncated += 1
            truncated_failures += not grade["success"]
    generated = sum(row["completion_tokens"] for row in grades)
    seconds = math.fsum(row["generation_wall_seconds"] for row in grades)
    execution = math.fsum(row["execution_wall_seconds"] for row in grades)
    if (generated != costs["generated_tokens_including_eos"] or not _number(costs["generation_seconds"])
            or not math.isclose(seconds, costs["generation_seconds"], rel_tol=1e-12)):
        raise ValueError("aggregate generation cost differs from the per-task records")
    n = len(grades)
    passed = sum(g["success"] for g in grades)
    return {
        "passed": passed, "pass_at_1": passed / n,
        "status_counts": dict(Counter(g["status"] for g in grades)),
        "length_terminated": truncated, "length_terminated_failures": truncated_failures,
        "prompt_tokens": sum(g["prompt_tokens"] for g in grades),
        "completion_tokens_including_eos": generated, "mean_completion_tokens": generated / n,
        "generation_seconds": seconds, "mean_generation_seconds": seconds / n,
        "prefill_seconds": None, "decode_seconds": None,
        "execution_seconds": execution, "mean_execution_seconds": execution / n,
        "model_loading_seconds": _measure(generation.get("model_loading_seconds")),
        "gpu_peak_allocated_bytes": _measure(costs.get("gpu_peak_allocated_bytes")),
        "gpu_peak_reserved_bytes": _measure(costs.get("gpu_peak_reserved_bytes")),
    }


def _training(trainer: dict) -> dict:
    cost = trainer["cost"]
    counts = cost["forwards"]["train"]
    exposures = cost["example_exposures"]["train"]
    if (not exposures or set(exposures) != set(trainer["consumed_ids"]["train"])
            or not all(_integer(n, 1) for n in exposures.values())
            or sum(exposures.values()) != counts["examples"]
            or not all(_integer(counts[k], 1) for k in ("examples", "input_tokens", "supervised_tokens"))
            or counts["supervised_tokens"] > counts["input_tokens"]):
        raise ValueError("invalid SFT forward or exposure counts")
    memory = cost.get("gpu_memory", {})
    if memory.get("measured") is not True:
        memory = {}
    times = ("model_and_tokenizer_loading", "optimizer_training", "dev_evaluation",
             "reload_probe_capture", "total")
    return {
        "optimizer_steps": trainer["global_step"], "unique_examples": len(exposures),
        "examples": counts["examples"], "input_tokens": counts["input_tokens"],
        "supervised_tokens": counts["supervised_tokens"],
        "wall_seconds": {k: _measure(cost["wall_seconds"].get(k)) for k in times},
        "gpu_peak_allocated_bytes": _measure(memory.get("peak_allocated_bytes")),
        "gpu_peak_reserved_bytes": _measure(memory.get("peak_reserved_bytes")),
    }


def _paired(comparison: dict) -> dict:
    wins, losses = comparison["right_wins"], comparison["right_losses"]
    return {
        "sft_only": wins, "base_only": losses, "sft_net_wins": wins - losses,
        "both_pass": comparison["both_pass"], "both_fail": comparison["both_fail"],
        "sft_minus_base_pass_at_1": comparison["pass_at_1_difference"],
        "paired_bootstrap_ci95": comparison["paired_bootstrap_ci95"],
        "mcnemar_exact_two_sided_p": comparison["mcnemar_exact_two_sided_p"],
    }


def analyze(experiment: Path, output: Path) -> dict:
    source = experiment.resolve()
    root = source.parent
    if output.is_symlink() or output.exists() or output.resolve().is_relative_to(root):
        raise ValueError("output must be a fresh file outside the experiment")
    # Verifies all ten stages and the adapter, then reproduces compare_evaluations.
    plan, report, _, _, tracked = validate_experiment(experiment)
    policies, prompts = {}, {}
    for name in ("base", "sft"):
        folder = root / f"{name}_generation"
        generation, _ = _read_hashed(folder / "generation_manifest.json")
        path = folder / "predictions.jsonl"
        predictions, _ = _jsonl(path, tracked[path])
        evaluation, grades = _load_run(root / f"{name}_evaluation/evaluation_manifest.json")
        policies[name] = _policy(generation, predictions, evaluation, grades)
        prompts[name] = {p["task_id"]: (p["prompt_tokens"], p["prompt_token_sha256"])
                         for p in predictions}
    if (prompts["base"] != prompts["sft"]
            or not all(_digest(digest) for _, digest in prompts["base"].values())):
        raise ValueError("invalid or mismatched base and SFT prompt token fingerprints")
    training, _ = _read_hashed(root / "sft/training_run.json")
    summary = {
        "schema_version": 1, "kind": "single_turn_dev_analysis", "ok": True, "split": "dev",
        "study_id": plan["study_id"], "experiment_id": report["manifest_id"],
        "experiment_sha256": tracked[source], "source_code_revision": report["code_revision"],
        "task_count": report["comparison"]["task_count"], "policies": policies,
        "paired": _paired(report["comparison"]), "sft_training": _training(training["trainer_result"]),
        "experiment_wall_seconds": _measure(report["total_wall_seconds"]),
        "stage_wall_seconds": {s["name"]: _measure(s["wall_seconds"]) for s in report["stages"]},
        "scope": [
            "One DEV pilot. Paired task uncertainty excludes training-seed variation.",
            "Statuses are observed outcomes. Assertion and runtime failures do not identify logic or "
            "interface causes. Length stops overlap statuses. Infrastructure failures invalidate a run.",
            "Generation includes prefill and decoding. Stage times include setup and overlap component "
            "times. Null means unmeasured. GPU peaks are per process.",
        ],
    }
    if _input_changes(tracked):
        raise ValueError("experiment artifacts changed during analysis")
    summary["manifest_id"] = canonical_sha256(summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = analyze(args.experiment, args.output)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError, OverflowError) as exc:
        print(f"DEV analysis failed: {exc}", file=sys.stderr)
        return 2
    print(f"Analyzed {report['task_count']} paired DEV tasks: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
