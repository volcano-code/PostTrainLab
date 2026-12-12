#!/usr/bin/env python3
"""Recompute both Phase 3.2 DEV contrasts from movable grading and controller evidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.code_eval import _digest, _jsonl, _write_json, load_eval_bundle
from posttrainlab.comparison import _controller_identity, _load_run, compare_evaluations
from posttrainlab.phase32 import build_plan
from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair import compare_repair_run
from posttrainlab.training_run import _input_changes, _read_hashed
from scripts.prepare_paired_dev import ROOT, _check_adapter, _check_dev_bundle


def _diagnostics(rows: list[dict], per_task: list[dict]) -> dict:
    """Count adjacent equal programs and entire unchanged trajectories separately."""
    passed = [t for t in per_task if t["first_public_status"] == "passed"]
    result = {"first_public_passes": len(passed),
              "first_public_pass_final_fail": sum(not t["left_success"] for t in passed)}
    for arm in ("A", "B"):
        comparable = unchanged = tasks = repeated = 0
        for row in rows:
            codes = [t["code_sha256"] for t in row[arm]["turns"]]
            if len(codes) < 2:
                continue
            for before, after in zip(codes, codes[1:]):
                if _digest(before) and _digest(after):
                    comparable += 1
                    unchanged += before == after
            if all(_digest(code) for code in codes):
                tasks += 1
                repeated += len(set(codes)) == 1
        result[arm] = {"comparable_retries": comparable, "unchanged_retries": unchanged,
                       "comparable_retried_tasks": tasks, "unchanged_tasks": repeated,
                       "unchanged_task_rate": repeated / tasks if tasks else None}
    return result


def _bind(base: dict, sft: dict, paired: dict, source: dict, config: dict) -> str:
    """Join by the pre-partition source bundle, retaining two distinct prompt protocols."""
    identity = paired["policy_identity"]
    adapter = identity["adapter"]
    _check_adapter(adapter, sft["generation_code_revision"])
    check = adapter["reload_verification"]
    sha = sft["policy"]["adapter_sha256"]
    model = config["model"]
    if (base["policy"]["training_stage"] != "base" or base["policy"]["adapter_sha256"] is not None
            or sft["policy"]["training_stage"] != "sft" or identity["training_stage"] != "sft"
            or not _digest(sha) or sha != adapter["sha256"] or sha != canonical_sha256(adapter["files"])
            or sha != check["model_artifact_identity"] or check["training_report_sha256"] != adapter["sft_run_sha256"]
            or adapter["chat_template_sha256"] != identity["chat_template_sha256"]
            or identity["model_id"] != model["id"] or identity["model_revision"] != model["revision"]
            or identity["generation_config"] != config["generation"] or identity["runtime"] != config["runtime"]
            or paired["task_ids"] != source["task_ids"]):
        raise ValueError("paired DEV policy, independent SFT reload or source order differs")
    sandbox = paired["sandbox_preflight"]
    for run in (base, sft):
        policy, env = run["policy"], run["sandbox_preflight"]
        if (run["task_ids"] != source["task_ids"] or run["bundle_id"] != source["bundle_id"]
                or run["protocol_sha256"] != source["protocol_sha256"]
                or run["generation_config"] != source["protocol"]["generation"]
                or run["resolved_generation_config"] != identity["resolved_generation_config"]
                or run["public_tasks_sha256"] != source["files"]["public_tasks.jsonl"]["sha256"]
                or run["source_sha256"] != source["source"]["sha256"]
                or policy["base_model_id"] != model["id"] or policy["base_model_revision"] != model["revision"]
                or policy["tokenizer_revision"] != model["revision"]
                or policy["chat_template_sha256"] != identity["chat_template_sha256"]
                or any(run["execution_config"][k] != v or check["runtime"][k] != v
                       for k, v in config["runtime"].items())
                or any(run["execution_config"][k] != identity[k] for k in ("attention_implementation", "hub_kernels"))
                or any(env[k] != sandbox[k] for k in ("image_id", "implementation_sha256"))
                or _controller_identity(env) != _controller_identity(sandbox)):
            raise ValueError("single-turn evaluation differs from the paired DEV source, checkpoint or runtime")
    return sha


def _check_start(base: dict, sft: dict, expected_hash: str) -> None:
    """The optional starting policy may differ in adapter and related hashes only."""
    a, b = base["policy_identity"], sft["policy_identity"]
    omitted = {"training_stage", "policy_sha256", "adapter", "config_sha256"}
    sa, sb = base["sandbox_preflight"], sft["sandbox_preflight"]
    if (a["adapter"] is not None or a["training_stage"] != "base" or a["config_sha256"] != expected_hash
            or any(base[k] != sft[k] for k in ("task_ids", "bundle_id", "protocol_sha256", "code_revision"))
            or {k: v for k, v in a.items() if k not in omitted} != {k: v for k, v in b.items() if k not in omitted}
            or any(sa[k] != sb[k] for k in ("image_id", "implementation_sha256"))
            or _controller_identity(sa) != _controller_identity(sb)):
        raise ValueError("starting checkpoint diagnostic differs from the SFT repair settings")


def _common_failures(base: list[dict], sft: list[dict]) -> dict:
    by_id = [{row["task_id"]: row for row in run if row["first_public_failed"]} for run in (base, sft)]
    common = set(by_id[0]) & set(by_id[1])
    result = {"tasks": len(common)}
    for name, rows in zip(("base", "sft"), by_id, strict=True):
        result[f"{name}_recovered"] = {"A": sum(rows[k]["left_success"] for k in common),
                                       "B": sum(rows[k]["right_success"] for k in common)}
    return result


def _read_pairs(run: dict, path: Path) -> list[dict]:
    rows, _ = _jsonl(path.parent / "pairs.jsonl", run["files"]["pairs.jsonl"]["sha256"],
                     max_bytes=128 * 1024 * 1024)
    return rows


def replay(pilot: Path, paired_path: Path, starting_path: Path | None = None) -> dict:
    paths = [pilot / f"{arm}_evaluation/evaluation_manifest.json" for arm in ("base", "sft")]
    tracked = {}
    for path in [*paths, paired_path, *([starting_path] if starting_path else [])]:
        manifest, tracked[path] = _read_hashed(path)
        if manifest.get("split") != "dev" or manifest.get("fixture") is not False:
            raise ValueError("only real DEV evidence is eligible")
    single = compare_evaluations(*paths)
    if not single["ok"] or not single["model_quality_comparison"]:
        raise ValueError(f"single-turn audit failed: {single['errors']}")
    paired = compare_repair_run(paired_path)
    plan = build_plan(ROOT)
    source, tasks, _ = load_eval_bundle(paired_path.parent / "bundle/source/bundle_manifest.json")
    _check_dev_bundle(source, plan)
    if (source["protocol"] != _read_hashed(ROOT / "configs/mbpp_code_eval_v1.json")[0]
            or paired["protocol"] != _read_hashed(ROOT / "configs/mbpp_repair_v1.json")[0]
            or paired["model_quality_evaluated"] is not True):
        raise ValueError("DEV protocols or evidence scope differ from the study")
    config = _read_hashed(ROOT / "configs/qwen35_2b_repair_generation.json")[0]
    runs = []
    for path in paths:
        evaluation, grades = _load_run(path)
        if any(any(g[k] != t[k] for k in ("task_id", "task_sha256", "task_family"))
               for g, t in zip(grades, tasks, strict=True)):
            raise ValueError("graded task fingerprints differ from the pre-partition DEV bundle")
        runs.append(evaluation)
    sha = _bind(*runs, paired, source, config)
    rows = _read_pairs(paired, paired_path)
    summary = paired["summary"]
    stats = ("both_pass", "both_fail", "right_wins", "right_losses", "paired_bootstrap_ci95",
             "mcnemar_exact_two_sided_p")
    result = {
        "schema_version": 1, "kind": "phase32_dev_replay", "ok": True, "split": "dev",
        "study_id": plan["study_id"], "source_bundle_id": source["bundle_id"], "task_count": source["task_count"],
        "model": config["model"], "sft_adapter_sha256": sha, "paired_run_id": paired["run_id"],
        "single_turn": {k: single[k] for k in (*stats, "left_manifest_id", "right_manifest_id",
                        "left_pass_at_1", "right_pass_at_1", "pass_at_1_difference", "cost_comparison")},
        "paired_repair": {k: summary[k] for k in (*stats, "left", "right", "success_rate_difference",
                          "first_public_failures", "first_public_status_counts", "physical_cost")},
        "diagnostics": _diagnostics(rows, summary["per_task"]),
        "scope": ["Single-turn is SFT minus base. Paired repair is B minus A on the same SFT.",
                  "Prompts and scoring differ across protocols. Do not subtract their success rates.",
                  "Unchanged-task rates require a retry and parseable code at every turn.",
                  "Verifies recorded outcomes and identities. No model loading, execution or retraining."],
    }
    if starting_path is not None:
        base_run = compare_repair_run(starting_path)
        _check_start(base_run, paired, plan["inputs_sha256"]["configs/qwen35_2b_repair_generation.json"])
        start = base_run["summary"]
        result["exploratory_starting_checkpoint"] = {
            "run_id": base_run["run_id"], "post_hoc": True,
            "comparison": {k: start[k] for k in result["paired_repair"]},
            "diagnostics": _diagnostics(_read_pairs(base_run, starting_path), start["per_task"]),
            "common_first_failures": _common_failures(start["per_task"], summary["per_task"]),
            "scope": "Exploratory only. Initial answers can differ across policies. No causal training effect.",
        }
    if _input_changes(tracked):
        raise ValueError("DEV manifests changed during replay")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--starting-paired", type=Path, help="Optional post-hoc paired_run.json on the starting policy")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = replay(args.pilot, args.paired, args.starting_paired)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.output, result)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RuntimeError) as exc:
        print(f"DEV replay failed: {exc}", file=sys.stderr)
        return 2
    print(f"Replayed {result['task_count']} DEV tasks: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
