"""One public-only TRAIN diagnostic, reusing the recorded third action as control."""

import argparse
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.code_eval import _self_hash, _write_json, _write_jsonl, extract_code
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair import (
    _check_execution, _invalid_source, _validate_action, _validate_pair_decode,
    _validate_execution_environment, load_repair_run, public_feedback,
)
from posttrainlab.repair_data import load_repair_bundle
from posttrainlab.repair_policy import RepairContextLimit, load_repair_policy, prepare_repair_prompt
from posttrainlab.sandbox import DockerSandbox
from posttrainlab.training_run import _input_changes

HINT = ("\nYour last program was unchanged from the previous attempt. "
        "Recheck the public assertions and change the implementation to fix the failure.")
CAP = 512
COSTS = ("prompt_tokens", "completion_tokens", "model_generate_calls", "generation_seconds",
         "public_execution_seconds", "candidate_calls")


def eligible(episode):
    """The audited third turn need only exist. Never inspect its answer or result."""
    turns = episode["turns"]
    return (len(turns) >= 3 and all((t["public_result"] or {}).get("success") is False
                                  for t in turns[:2]) and bool(turns[0]["code_sha256"])
            and turns[0]["code_sha256"] == turns[1]["code_sha256"])


def messages_for(episode, *, hint):
    messages = deepcopy(episode["initial_messages"])
    for turn in episode["turns"][:2]:
        feedback = public_feedback(turn["public_result"])
        if feedback != turn["feedback_message"]:
            raise ValueError("unexpected public feedback")
        messages.extend([{"role": "assistant", "content": turn["action"]["completion"]},
                         {"role": "user", "content": feedback}])
    if hint:
        messages[-1]["content"] += HINT
    return messages


def check_identity(source, current):
    for policy in (source, current):
        _self_hash(policy, "policy_sha256")
        if policy.get("code_dirty") is not False:
            raise ValueError("policy checkout must be clean")
    if current != {**source, "code_revision": current["code_revision"],
                   "policy_sha256": current["policy_sha256"]}:
        raise ValueError("probe policy differs from collector")


def decode(action, identity, limit, messages, tokenizer):
    _validate_action(action, identity, CAP, limit)
    _validate_pair_decode(action, identity, CAP)
    if prepare_repair_prompt(messages, tokenizer, limit) != action["prompt_token_ids"]:
        raise ValueError("third-turn prompt tokens differ from reconstructed history")
    text = tokenizer.decode(action["completion_token_ids"], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)
    if text != action["completion"]:
        raise ValueError("third-turn completion differs from token evidence")
    try:
        return extract_code(text)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None


def public_metrics(action, code, previous, result, total, expected):
    digest = canonical_sha256(code) if code is not None else None
    if result is not None:
        if code is not None and result.get("sandbox") != expected:
            raise ValueError("public execution identity differs from preflight")
        _check_execution(result, total, invalid=code is None)
    return {
        "code_sha256": digest, "code_changed": digest is not None and digest != previous,
        "public_pass": result["success"] if result is not None else None,
        "status": result["status"] if result is not None else "not_evaluated",
        "tests_passed": result["tests_passed"] if result is not None else None,
        "tests_total": total, "candidate_calls": (result or {}).get("candidate_calls", 0),
        "public_execution_seconds": (result or {}).get("wall_seconds", 0),
        **{key: action[key] for key in (*COSTS[:4], "finish_reason")},
    }


def summarize(rows):
    summary = {"selected": len(rows)}
    for arm in ("original", "hint"):
        values = [r[arm] for r in rows]
        summary[arm] = {
            "statuses": dict(Counter(v["status"] for v in values)),
            **{k: sum(v[k] for v in values) for k in COSTS},
            **{k: sum(v[k] is True for v in values) for k in ("code_changed", "public_pass")},
        }
    for metric in ("code_changed", "public_pass"):
        counts = dict.fromkeys(("both", "original_only", "hint_only", "neither", "unscored"), 0)
        for row in rows:
            a, b = row["original"][metric], row["hint"][metric]
            key = ("unscored" if None in (a, b) else "both" if a and b else
                   "original_only" if a else "hint_only" if b else "neither")
            counts[key] += 1
        summary[metric] = counts
    return summary


def compare_tokens(episodes, rows):
    """Count input and output changes from token sequences, never their lengths."""
    paired = distinct = identical = 0
    selected = [e for e in episodes if eligible(e)]
    for episode, row in zip(selected, rows, strict=True):
        if row["task_id"] != episode["task_id"]:
            raise ValueError("diagnostic task order differs from eligible TRAIN histories")
        if "hint_action" not in row:
            if row["hint"]["status"] != "context_limit":
                raise ValueError("missing diagnostic action")
            continue
        original, hint = episode["turns"][2]["action"], row["hint_action"]
        paired += 1
        distinct += original["prompt_token_ids"] != hint["prompt_token_ids"]
        identical += original["completion_token_ids"] == hint["completion_token_ids"]
    return dict(paired=paired, distinct_prompts=distinct, identical_completions=identical)


def probe_one(episode, task, policy, sandbox, expected, limit):
    control = episode["turns"][2]
    previous = episode["turns"][1]["code_sha256"]
    total = len(task["public_tests"])
    original = messages_for(episode, hint=False)
    if canonical_sha256(original) != control["input_messages_sha256"]:
        raise ValueError("original prompt history changed")
    action = control["action"]
    code = decode(action, policy.identity, limit, original, policy._tokenizer)
    baseline = public_metrics(action, code, previous, control["public_result"], total, expected)
    if baseline["code_sha256"] != control["code_sha256"]:
        raise ValueError("collector program hash mismatch")
    alternative = messages_for(episode, hint=True)
    row = {"task_id": task["task_id"], "episode_sha256": episode["episode_sha256"],
           "previous_code_sha256": previous, "original": baseline,
           "original_prompt_sha256": control["input_messages_sha256"],
           "hint_prompt_sha256": canonical_sha256(alternative)}
    try:
        action = policy.generate(alternative, max_new_tokens=CAP, max_prompt_tokens=limit)
    except RepairContextLimit as exc:
        row["hint"] = {**dict.fromkeys(COSTS, 0), "code_changed": None, "public_pass": None,
                       "status": "context_limit", "rejected_prompt_tokens": exc.prompt_tokens,
                       "effective_limit": exc.effective_limit}
        return row
    code = decode(action, policy.identity, limit, alternative, policy._tokenizer)
    result = (_invalid_source(total) if code is None else sandbox.run(
        code, task["public_tests"], task["public_imports"], candidate_names=task["candidate_names"]))
    row["hint"] = public_metrics(action, code, previous, result, total, expected)
    row["hint_action"] = {key: action[key] for key in (
        "completion", "prompt_token_ids", "completion_token_ids", "eos_token_ids",
        "resolved_generation_config_sha256")}
    row["public_result_sha256"] = canonical_sha256(result)
    return row


def run_probe(run_path, config_path, admission_path, output):
    from posttrainlab.repair_collection import validate_collector
    from scripts.analyze_repair_train import verify_tokens

    run_digest = file_sha256(run_path)
    run, episodes = load_repair_run(run_path, allow_fixture=False)
    _, tracked = validate_collector(run, config_path, admission_path, run_path)
    bundle, tasks, _ = load_repair_bundle(run_path.parent / run["bundle_manifest"],
                                          allow_fixture=False, include_private=False)
    protocol = run["protocol"]
    if (run["train_only"] is not True or bundle["split"] != "train"
            or run["bundle_id"] != bundle["bundle_id"] or protocol != bundle["protocol"]
            or protocol["max_new_tokens_per_turn"] != CAP or protocol["max_generated_tokens"] < 3 * CAP
            or run["sandbox_preflight"]["ok"] is not True or run["policy_postflight"]["ok"] is not True):
        raise ValueError("expected a verified TRAIN collector with a full third-turn budget")
    _validate_execution_environment(run, bundle, episodes)
    tracked[run_path] = run_digest
    tracked[run_path.parent / run["bundle_manifest"]] = run["bundle_manifest_sha256"]
    tracked.update({run_path.parent / name: f["sha256"] for name, f in run["files"].items()})
    selected = [(e, t) for e, t in zip(episodes, tasks, strict=True) if eligible(e)]
    if any(e["task_id"] != t["task_id"] for e, t in selected):
        raise ValueError("public task order changed")
    limit = protocol["max_prompt_tokens"]
    plan = {
        "schema_version": 1, "kind": "repeated_repair_public_probe", "split": "train",
        "source_run_id": run["run_id"], "source_policy_sha256": run["policy_identity"]["policy_sha256"],
        "selection": "First two public failures, same nonempty program hash, third turn dispatched.",
        "task_ids": [t["task_id"] for _, t in selected], "feedback_suffix": HINT,
        "control": "Recorded third action and public result. No resampling.",
        "treatment": "Append suffix only to second feedback. One greedy third action.",
        "max_new_tokens": CAP, "max_prompt_tokens": limit,
        "outcomes": ["different valid program vs turn two", "third public check passed"],
        "invalid_source": "neither changed nor passed", "missing_observation": "unscored",
        "final_grading_executed": False, "training_executed": False, "model_quality_evaluated": False,
    }
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    plan_path = output / "plan.json"
    _write_json(plan_path, plan)
    tracked = {**tracked, plan_path: file_sha256(plan_path)}
    sandbox = DockerSandbox(bundle["sandbox"])
    preflight = sandbox.preflight()
    if preflight != run["sandbox_preflight"] or preflight.get("ok") is not True:
        raise ValueError("sandbox does not match frozen collector preflight")
    expected = {k: preflight[k] for k in
                ("image", "image_id", "worker_sha256", "implementation_sha256", "limits")}
    if _input_changes(tracked):
        raise ValueError("probe inputs changed before execution")
    policy = load_repair_policy(config_path)
    try:
        identity = policy.identity
        check_identity(run["policy_identity"], identity)
        verify_tokens(run, episodes, policy._tokenizer)
        rows = [probe_one(e, t, policy, sandbox, expected, limit) for e, t in selected]
        postflight = policy.verify_unchanged()
        if postflight.get("ok") is not True or postflight.get("policy_sha256") != identity["policy_sha256"]:
            raise ValueError("policy postflight mismatch")
    finally:
        policy.close()
    if _input_changes(tracked) or sandbox.preflight() != preflight:
        raise ValueError("probe inputs or sandbox changed during execution")
    summary = {**plan, **summarize(rows), "ok": True, "code_revision": identity["code_revision"],
               "token_contrast": compare_tokens(episodes, rows),
               "policy_postflight": postflight, "plan_sha256": tracked[plan_path],
               "sandbox_preflight_sha256": canonical_sha256(preflight),
               "rows_sha256": _write_jsonl(output / "rows.jsonl", rows)}
    summary["probe_id"] = canonical_sha256(summary)
    _write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--run", "--config", "--admission", "--output-dir"):
        parser.add_argument(option, type=Path, required=True)
    args = parser.parse_args()
    result = run_probe(args.run.resolve(), args.config.resolve(), args.admission.resolve(),
                       args.output_dir.resolve())
    print("Public TRAIN probe complete", result["selected"], result["probe_id"])
