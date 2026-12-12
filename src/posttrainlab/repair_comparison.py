"""Compare audited paired repairs. A is failure-only, B receives public status.

The caller validates individual episodes against their frozen bundle and the
feedback modes against their arm. This module validates the pairing itself.
"""

from __future__ import annotations

import random
from collections import Counter

from .code_eval import _integer, _number, _self_hash, _text
from .comparison import _mcnemar_exact, _percentile
from .provenance import canonical_sha256

_BOOTSTRAP_SAMPLES = 10000
_SEED = 20261212
_IDENTITY = ("bundle_id", "split", "protocol_sha256", "policy_identity", "fixture")
_COUNTS = ("generation_turns", "model_generate_calls", "tool_call_requests",
           "public_tool_calls", "final_grader_calls", "public_candidate_rpc_calls",
           "final_candidate_rpc_calls")
_TOKENS = ("prompt_tokens", "generated_tokens")
_TIMES = ("generation_seconds", "public_execution_seconds", "final_grading_seconds",
          "interaction_seconds", "episode_seconds_including_final_grade")


def _check_episode(row: dict, baseline: dict) -> None:
    _self_hash(row, "episode_sha256")
    if any(row[key] != baseline[key] for key in _IDENTITY):
        raise ValueError("mixed repair bundles, splits, protocols, policies or evidence levels")
    if (row["budget"]["limits"] != baseline["budget"]["limits"]
            or canonical_sha256(row["budget"]["limits"]) != row["protocol_sha256"]):
        raise ValueError("paired repair budgets must match the frozen protocol")
    if (row.get("ok") is not True or row.get("stop_reason") == "execution_error"
            or any(t["public_result"] is not None and t["public_result"]["ok"] is not True
                   for t in row["turns"])):
        raise ValueError("execution failure is not a scored repair")
    last = row["turns"][-1]["public_result"] if row["turns"] else None
    passed = last is not None and last["success"] is True
    final = row["final_result"]
    success = passed and final is not None and final.get("success") is True
    if (bool(row["turns"]) != (final is not None)
            or (final is not None and final.get("ok") is not True)
            or row["terminated"] is not passed or row["truncated"] is not (not passed)
            or (row["stop_reason"] == "public_passed") != passed
            or row["success"] is not success):
        raise ValueError("inconsistent public or terminal repair outcome")
    used = row["budget"]["used"]
    measured = row["policy_identity"]["token_accounting"] == "model_token_ids"
    if (not all(_integer(used[k]) for k in _COUNTS)
            or not all(_number(used[k]) for k in _TIMES)
            or not all(_integer(used[k]) if measured else used[k] is None for k in _TOKENS)):
        raise ValueError("invalid repair cost accounting")


def _first_failure(a: dict, b: dict) -> bool:
    """Only a failed public check (including invalid source) permits branching."""
    if any(a[k] != b[k] for k in ("task_id", "task_sha256", "initial_messages")):
        raise ValueError("paired public tasks and prompts must match")
    if bool(a["turns"]) != bool(b["turns"]):
        raise ValueError("only one side has a first answer")
    if a["turns"]:
        x, y = a["turns"][0], b["turns"][0]
        for key in ("input_messages_sha256", "action", "code_sha256", "public_result",
                    "public_execution_attempted"):
            if x[key] != y[key]:
                raise ValueError(f"first turn differs in {key}")
        if x["public_result"] is not None and x["public_result"]["success"] is False:
            return True
    if a != b:
        raise ValueError("an unbranched pair must share its complete terminal record")
    return False


def _shared_cost(a: dict, b: dict, branched: bool) -> dict:
    if not branched:
        return a["budget"]["used"]
    first = a["turns"][0]
    action, result = first["action"], first["public_result"]
    seconds = a.get("shared_prefix_seconds")
    if (not _number(seconds) or not _number(b.get("shared_prefix_seconds"))
            or b["shared_prefix_seconds"] != seconds
            or any(row["budget"]["used"]["interaction_seconds"] < seconds for row in (a, b))):
        raise ValueError("invalid shared prefix timing")
    return {
        "generation_turns": 1, "model_generate_calls": action["model_generate_calls"],
        "prompt_tokens": action["prompt_tokens"], "generated_tokens": action["completion_tokens"],
        "tool_call_requests": 1, "public_tool_calls": int(first["public_execution_attempted"]),
        "public_candidate_rpc_calls": result["candidate_calls"],
        "final_grader_calls": 0, "final_candidate_rpc_calls": 0,
        "generation_seconds": action["generation_seconds"],
        "public_execution_seconds": result["wall_seconds"], "final_grading_seconds": 0.0,
        "interaction_seconds": seconds, "episode_seconds_including_final_grade": seconds,
    }


def _total(costs: list[dict]) -> dict:
    return {k: None if costs[0][k] is None else sum(c[k] for c in costs)
            for k in _COUNTS + _TOKENS + _TIMES}


def _arm(rows: list[dict], failures: list[bool]) -> dict:
    successes = sum(row["success"] for row in rows)
    recovered = sum(row["success"] and failed for row, failed in zip(rows, failures, strict=True))
    denominator = sum(failures)
    return {
        "successful_episodes": successes, "success_rate": successes / len(rows),
        "recovered": recovered, "recovery_rate": recovered / denominator if denominator else None,
        "feedback_consuming_episodes": sum(len(r["turns"]) > 1 for r in rows),
        "public_passed_episodes": sum(r["terminated"] for r in rows),
        "public_pass_final_fail": sum(r["terminated"] and not r["success"] for r in rows),
        "truncated_episodes": sum(r["truncated"] for r in rows),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in rows)),
        "logical_cost": _total([r["budget"]["used"] for r in rows]),
    }


def compare_repair_episodes(pairs: list[tuple[dict, dict]], *, expected_task_ids: list[str]) -> dict:
    """Return B minus A over every frozen task, rejecting invalid or partial input."""
    if (not isinstance(expected_task_ids, list) or not expected_task_ids
            or not all(_text(key) for key in expected_task_ids)
            or len(set(expected_task_ids)) != len(expected_task_ids)
            or len(pairs) != len(expected_task_ids)):
        raise ValueError("expected a complete nonempty set of distinct tasks")
    by_id = {a["task_id"]: (a, b) for a, b in pairs}
    if set(by_id) != set(expected_task_ids):
        raise ValueError("paired task coverage differs from the frozen task set")
    ordered = [by_id[key] for key in expected_task_ids]
    baseline = ordered[0][0]
    failures, differences, shared, per_task = [], [], [], []
    for a, b in ordered:
        _check_episode(a, baseline)
        _check_episode(b, baseline)
        failed = _first_failure(a, b)
        failures.append(failed)
        differences.append(int(b["success"]) - int(a["success"]))
        shared.append(_shared_cost(a, b, failed))
        first = a["turns"][0]["public_result"] if a["turns"] else None
        per_task.append({
            "task_id": a["task_id"], "first_public_status": first["status"] if first else None,
            "first_public_failed": failed, "left_success": a["success"], "right_success": b["success"],
            "left_stop_reason": a["stop_reason"], "right_stop_reason": b["stop_reason"],
            "difference": differences[-1],
        })
    left = _arm([a for a, _ in ordered], failures)
    right = _arm([b for _, b in ordered], failures)
    # Deduct one shared head per branch pair, or the entire duplicate if never branched.
    deducted = _total(shared)
    physical = {k: None if v is None else left["logical_cost"][k] + right["logical_cost"][k] - v
                for k, v in deducted.items()}
    count = len(ordered)
    wins, losses = differences.count(1), differences.count(-1)
    rng = random.Random(_SEED)
    resamples = sorted(sum(rng.choices(differences, k=count)) / count
                       for _ in range(_BOOTSTRAP_SAMPLES))
    return {
        "schema_version": 1, "kind": "paired_repair_comparison", "ok": True,
        "direction": "right_minus_left", "task_count": count, "split": baseline["split"],
        "fixture": baseline["fixture"], "bundle_id": baseline["bundle_id"],
        "protocol_sha256": baseline["protocol_sha256"],
        "policy_sha256": baseline["policy_identity"]["policy_sha256"],
        "model_quality_comparison": not baseline["fixture"] and baseline["split"] in ("dev", "test"),
        "first_public_failures": sum(failures),
        "first_public_status_counts": dict(Counter(
            r["first_public_status"] or "unscored" for r in per_task)),
        "left": left, "right": right,
        "both_pass": sum(a["success"] and b["success"] for a, b in ordered),
        "both_fail": sum(not a["success"] and not b["success"] for a, b in ordered),
        "right_wins": wins, "right_losses": losses, "success_rate_difference": (wins - losses) / count,
        "paired_bootstrap_ci95": [_percentile(resamples, 0.025), _percentile(resamples, 0.975)],
        "bootstrap": {"samples": _BOOTSTRAP_SAMPLES, "seed": _SEED, "unit": "paired_task",
                      "method": "percentile"},
        "mcnemar_exact_two_sided_p": _mcnemar_exact(wins, losses),
        "physical_cost": physical, "per_task": per_task,
        "warnings": [
            "Task-level intervals do not capture related tasks or training-seed variation.",
            "Physical episode durations exclude shared work once. They are not process wall time.",
        ],
    }
