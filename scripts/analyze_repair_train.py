#!/usr/bin/env python3
"""Audit real TRAIN repairs, verify model I/O and prepare matched H0/H1 targets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.correction_history import build_history_pairs, classify_episode
from posttrainlab.repair import (
    _validate_execution_environment, _validate_pair_decode, load_repair_run,
)
from posttrainlab.repair_collection import validate_collector
from posttrainlab.repair_history import history_identity
from posttrainlab.repair_policy import prepare_repair_prompt
from posttrainlab.training_run import _input_changes, _read_hashed


def verify_tokens(run, episodes, tokenizer):
    """Re-render every consumed history, including failed and truncated attempts."""
    limits = run["protocol"]
    checked = 0
    for episode in episodes:
        history = list(episode["initial_messages"])
        remaining = limits["max_generated_tokens"]
        for turn in episode["turns"]:
            action = turn["action"]
            maximum = min(remaining, limits["max_new_tokens_per_turn"])
            _validate_pair_decode(action, run["policy_identity"], maximum)
            expected = prepare_repair_prompt(history, tokenizer, limits["max_prompt_tokens"])
            if expected != action["prompt_token_ids"]:
                raise ValueError("recorded prompt differs from public history")
            decoded = tokenizer.decode(action["completion_token_ids"], skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
            if decoded != action["completion"]:
                raise ValueError("completion differs from decoded tokens")
            if turn["feedback_consumed"]:
                history.extend([{"role": "assistant", "content": decoded},
                                {"role": "user", "content": turn["feedback_message"]}])
            remaining -= action["completion_tokens"]
            checked += 1
    return checked


def task_row(episode, exposures):
    turns = episode["turns"]
    hashes = [t["code_sha256"] for t in turns]
    same = [a == b for a, b in zip(hashes, hashes[1:]) if a and b]
    whole = len(hashes) > 1 and all(hashes)
    first = (turns[0]["public_result"] if turns else None) or {}
    return dict(task_id=episode["task_id"], sft_exposures=exposures.get(episode["task_id"], 0),
                first_public=first.get("status", "unscored"), outcome=classify_episode(episode),
                stop_reason=episode["stop_reason"], retries=max(0, len(turns)-1),
                comparable_retries=len(same), unchanged_retries=sum(same),
                unchanged_task=(len(set(hashes)) == 1) if whole else None,
                length_stops=sum(t["action"]["finish_reason"] == "length" for t in turns),
                **episode["budget"]["used"])


def metrics(rows):
    outcomes = Counter(r["outcome"] for r in rows)
    first = Counter(r["first_public"] for r in rows)
    failures = len(rows) - first["passed"] - first["unscored"]
    cost = Counter()
    totals = ("retries", "comparable_retries", "unchanged_retries", "length_stops")
    for row in rows:
        cost.update({k: v for k, v in row.items() if k not in (*totals, "sft_exposures")
                     and type(v) in (int, float)})
    return dict(
        task_count=len(rows), initial_success=outcomes["initial_success"],
        recovered=outcomes["recovered"], public_pass_final_fail=outcomes["final_failed"],
        truncated=outcomes["truncated"], unscored=outcomes["unscored"],
        first_public_passes=first["passed"], first_public_unscored=first["unscored"],
        first_public_failures=failures, first_public_status_counts=dict(first),
        stop_reasons=dict(Counter(r["stop_reason"] for r in rows)),
        successful_episodes=outcomes["initial_success"] + outcomes["recovered"],
        public_passed_episodes=sum(r["stop_reason"] == "public_passed" for r in rows),
        recovery_rate=outcomes["recovered"] / failures if failures else None,
        retried_tasks=sum(r["retries"] > 0 for r in rows),
        comparable_retried_tasks=sum(r["unchanged_task"] is not None for r in rows),
        unchanged_tasks=sum(r["unchanged_task"] is True for r in rows),
        **{k: sum(r[k] for r in rows) for k in totals}, cost=dict(cost),
    )


def _tokenizer(policy):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(policy["model_id"], revision=policy["model_revision"],
                                             trust_remote_code=False, local_files_only=True)
    template = tokenizer.get_chat_template()
    expected = {"chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                **history_identity(template)}
    if any(policy[k] != v for k, v in expected.items()):
        raise ValueError("local tokenizer template differs from collector")
    return tokenizer


def analyze(run_path, config, admission, output_dir):
    run_path = run_path.resolve()
    saved, digest = _read_hashed(run_path)
    run, episodes = load_repair_run(run_path)
    if (saved != run or run["policy_postflight"].get("ok") is not True
            or run["sandbox_preflight"].get("ok") is not True):
        raise ValueError("unstable or unverified collection")
    exposures, tracked = validate_collector(run, config, admission, run_path)
    tracked[run_path] = digest
    tracked.update({run_path.parent / name: f["sha256"] for name, f in run["files"].items()})
    bundle_path = run_path.parent / run["bundle_manifest"]
    bundle, _ = _read_hashed(bundle_path)
    tracked[bundle_path] = run["bundle_manifest_sha256"]
    _validate_execution_environment(run, bundle, episodes)
    policy = run["policy_identity"]
    tokenizer = _tokenizer(policy)
    verified = verify_tokens(run, episodes, tokenizer)
    pilot = Path(__file__).resolve().parents[1] / "configs/qwen35_2b_repair_sft_pilot.json"
    recipe, tracked[pilot] = _read_hashed(pilot)
    sft = recipe["sft"]
    pairs, selection = build_history_pairs(run, episodes, tokenizer, sft["max_length"])
    rows = [task_row(e, exposures) for e in episodes]
    summary = metrics(rows)
    if (summary["successful_episodes"] != run["summary"]["successful_episodes"]
            or summary["unscored"] or summary["cost"]["model_generate_calls"] != verified):
        raise ValueError("incomplete outcome or inconsistent turn counts")
    if _input_changes(tracked):
        raise ValueError("analysis inputs changed during verification")
    report = {
        "schema_version": 1, "kind": "repair_train_audit", "split": "train",
        "run_id": run["run_id"], "collector_revision": run["code_revision"],
        "protocol_sha256": run["protocol_sha256"], "adapter_sha256": policy["adapter"]["sha256"],
        "model": policy["model_id"], "revision": policy["model_revision"],
        "verified_generations": verified, "overall": summary,
        "sft_exposed": metrics([r for r in rows if r["sft_exposures"]]),
        "not_exposed": metrics([r for r in rows if not r["sft_exposures"]]),
        "history": {k: v for k, v in selection.items() if k != "selection"},
        "pilot_example_exposures": sft["max_steps"] * sft["gradient_accumulation_steps"] * sft["batch_size"],
        "training_executed": False, "held_out_evaluation": False,
    }
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (output_dir / "tasks.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "history_pairs.jsonl").open("x", encoding="utf-8") as f:
        for pair in pairs:
            print(json.dumps(pair, ensure_ascii=False, sort_keys=True, allow_nan=False), file=f)
    for name, obj in [("selection", selection), ("analysis", report)]:
        with (output_dir / (name + ".json")).open("x", encoding="utf-8") as f:
            print(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False), file=f)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "config", "admission", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run, args.config, args.admission, args.output_dir)
    print(json.dumps(result, sort_keys=True, indent=2))
