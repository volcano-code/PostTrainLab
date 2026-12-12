"""Recount paired TRAIN evidence without a model, network, Docker, or access to DEV/TEST."""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.code_eval import _jsonl, _self_hash, _write_json, extract_code
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair import (
    _check_execution, _validate_action, _validate_execution_environment,
    _validate_pair_decode, load_repair_run,
)
from posttrainlab.repair_data import load_repair_bundle
from posttrainlab.repair_interventions import render
from posttrainlab.training_run import _read
from scripts.collect_public_diagnostics import context, plan_for, require
from scripts.compare_feedback_cpu import summarize, verify_pairing
from scripts.replay_repeat_rule import CHECK, decide, outcome, summarize as rule_summary


def outcome_codes(text):
    try:
        return canonical_sha256(extract_code(text))
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None


def inspect_retry(item, first):
    act = item["action"]
    code = outcome_codes(act["completion"])
    changed = code is not None and code != first
    success = item["public"]["success"] and item["final"]["success"]
    require(item["success"] is success and item["code_sha256"] == code and item["changed"] is changed
            and all(act[k+"_tokens"] == len(act[k+"_token_ids"]) for k in ("prompt", "completion")),
            "retry code, token counts or outcome mismatch")
    return dict(changed=changed, public=item["public"]["success"], success=success,
                prompt_tokens=act["prompt_tokens"], completion_tokens=act["completion_tokens"],
                input_sha256=canonical_sha256(act["prompt_token_ids"]),
                output_sha256=canonical_sha256(act["completion_token_ids"]))


def _read_arm(folder, run, cap, key):
    report = _read(folder/"summary.json")
    _self_hash(report, key)
    plan = _read(folder/"plan.json")
    require(report["source_run_id"] == plan["source_run_id"] == run["run_id"]
            and report["capture_id"] == plan["capture_id"] == cap["capture_id"]
            and report["plan_sha256"] == file_sha256(folder/"plan.json")
            and report["training_executed"] is False, "wrong inputs or scope")
    rows = _jsonl(folder/"rows.jsonl", report["rows_sha256"])[0]
    return report, plan, rows


def _audit_rules(folder, run, cases, cap, preflight):
    report, plan, rows = _read_arm(folder, run, cap, "replay_id")
    expected = rule_summary(rows)
    require(all(report[k] == v for k, v in expected.items()) and plan["sandbox_preflight"] == preflight
            and report["fresh_generations"] == 0 and report["baseline_reproduced"] is True,
            "rule summary mismatch")
    choices = []
    for (ep, _, obs), row in zip(cases, rows, strict=True):
        turns = ep["turns"]
        choice = decide(turns[:2], obs)
        require(row["task_id"] == ep["task_id"] and row["episode_sha256"] == ep["episode_sha256"]
                and row["observation_sha256"] == canonical_sha256(obs["observation"])
                and row["first_code_sha256"] == turns[0]["code_sha256"]
                and row["repeated"] == obs["repeat_before_third"]
                and row["replaced"] is (choice is not None), "rule selection mismatch")
        checks = row["checks"]
        original = [t["public_result"] for t in turns[1:]] + [ep["final_result"]]
        require(len(checks) == len(original) + 2*int(bool(choice)), "wrong count of replays")
        for i, saved in enumerate(original):
            check = checks[i]
            digest = turns[min(i+1, len(turns)-1)]["code_sha256"]
            require(check["origin"] == "baseline" and check["final"] is (i == len(original)-1)
                    and check["code_sha256"] == digest and all(check[k] == saved[k] for k in CHECK),
                    "replayed verdict differs from collector")
        first = turns[0]["code_sha256"]
        a = outcome(turns[-1]["code_sha256"], first, original[-2], original[-1])
        b = a
        if choice:
            new = checks[-2:]
            require([x["final"] for x in new] == [False, True] and all(
                x["origin"] == "rule" and x["code_sha256"] == choice["code_sha256"]
                and x["success"] is (x["status"] == "passed") for x in new), "unbound third action")
            b = outcome(choice["code_sha256"], first, *new)
            choices.append(dict(task_id=row["task_id"], code_sha256=choice["code_sha256"], rule=choice["rule"]))
        require(row["a"] == a and row["b"] == b and row["rule"] == (choice or {}).get("rule"),
                "rule outcome mismatch")
    require(choices == plan["decisions"], "precommitted rule decisions differ")
    return report, rows


def audit(root, *, tokenizer=None):
    run, episodes = load_repair_run(root/"train/repair_run.json")
    bundle, public, private = load_repair_bundle(root/"train"/run["bundle_manifest"], include_private=True)
    _validate_execution_environment(run, bundle, episodes)
    require(run["train_only"] and run["task_count"] == 119 and run["sandbox_preflight"]["ok"]
            and run["policy_postflight"]["ok"], "TRAIN-only replay requires the full source")
    failures = [(e, t) for e, t in zip(episodes, public, strict=True)
                if e["turns"][0]["public_result"]["success"] is False]
    counts = {v["task_id"]: len(v["final_tests"]) for v in private}
    cap = _read(root/"capture/capture.json")
    _self_hash(cap, "capture_id")
    plan = _read(root/"capture/plan.json")
    preflight = plan["sandbox_preflight"]
    require(plan == plan_for(run, failures, preflight, plan["code_revision"])
            and run["run_id"] == cap["source_run_id"] and cap["first_failures"] == len(failures)
            and file_sha256(root/"capture/plan.json") == cap["plan_sha256"], "bad observation plan")
    observations = _jsonl(root/"capture/observations.jsonl", cap["rows_sha256"])[0]
    cases = []
    for (ep, task), row in zip(failures, observations, strict=True):
        require(context(ep, task, row["result"]) == row, "public feedback reconstruction")
        cases.append((ep, task, row))
    rules, rr = _audit_rules(root/"rules", run, cases, cap, preflight)
    model, cpu_plan, pairs = _read_arm(root/"cpu", run, cap, "comparison_id")
    reload = _read(root/"cpu/reload.json")
    policy = reload["identity"]
    _self_hash(policy, "policy_sha256")
    require(all(model[k] == v for k, v in cpu_plan.items())
            and policy["adapter_sha256"] == plan["adapter"] and policy["kind"] == "cpu_diagnostic"
            and policy["runtime"] == {"device":"cpu", "dtype":"float32"}
            and model["independent_process_probe_match"] and reload["pid"] != model["pid"]
            and reload["last_logits_sha256"] == model["last_logits_sha256"]
            and file_sha256(root/"cpu/reload.json") == cpu_plan["reload_sha256"]
            and all(c["ok"] and c["policy_sha256"] == model["policy_sha256"] == policy["policy_sha256"]
                    for c in (reload["postflight"], model["policy_postflight"])), "CPU identity or reload")
    selected = [(ep, obs) for ep, _, obs in cases if obs["eligible"]]
    verify_pairing(pairs, [ep["task_id"] for ep, _ in selected])
    require(cap["eligible_ids"] == cpu_plan["task_ids"] == [r["task_id"] for r in pairs],
            "missing eligible tasks")
    generated = _jsonl(root/"cpu/generations.jsonl", model["generations_sha256"])[0]
    per_pair = {}
    for (ep, obs), row, frozen in zip(selected, pairs, generated, strict=True):
        require(row["first_action_sha256"] == obs["first_action_sha256"] and
                all(row[k] == frozen[k] for k in ("task_id","first_action_sha256","order")), "different history")
        result = {}
        for arm in "AB":
            item = row[arm]
            require({k:v for k,v in item.items() if k not in ("public","final","success")} == frozen[arm]
                    and item["prompt_sha256"] == obs["prompt_hashes"][arm], "pre-grade action changed")
            action = item["action"]
            _validate_action(action, policy, 512, 4096)
            _validate_pair_decode(action, policy, 512)
            if tokenizer is not None:
                from scripts.probe_repeated_repair import decode
                decode(action, policy, 4096, render(ep, obs["observation"], arm), tokenizer)
            values = inspect_retry(item, obs["first_code_sha256"])
            for k, total in [("public", 1), ("final", counts[row["task_id"]])]:
                status = item[k]
                _check_execution(status, total, invalid=item["code_sha256"] is None)
                if item["code_sha256"] is not None:
                    require(status["sandbox"] == {n: preflight[n] for n in (
                        "image", "image_id", "worker_sha256", "implementation_sha256", "limits")},
                        "CPU grading sandbox changed")
            result.update({arm+"_"+k:v for k,v in values.items()})
        previous = ep["turns"][1]["action"]
        require(previous["prompt_token_ids"] == row["A"]["action"]["prompt_token_ids"],
                "control differs from recorded second-turn prompt")
        result["source_retry_output_sha256"] = canonical_sha256(previous["completion_token_ids"])
        per_pair[row["task_id"]] = result
    require(all(model[k] == v for k,v in summarize(pairs).items()), "CPU score mismatch")
    table = []
    for (_, task, obs), replay in zip(cases, rr, strict=True):
        entry = dict(task_id=task["task_id"], first_status=obs["result"]["status"],
                     repeated=replay["repeated"], edit=replay["rule"], eligible=obs["eligible"])
        entry.update({k:v for k,v in obs["observation"].items() if k != "function"})
        for arm, label in (("a","baseline"),("b","rule")):
            entry.update({label+"_"+k:v for k,v in replay[arm].items() if k != "code_sha256"})
        entry.update(per_pair.get(task["task_id"], {}))
        table.append(entry)
    scope = dict(split="train", source_run_id=run["run_id"], capture_id=cap["capture_id"],
                 training_executed=False, gpu_sampling_validated=False,
                 same_control_output=sum(r["source_retry_output_sha256"] == r["A_output_sha256"]
                                         for r in per_pair.values()),
                 population=len(episodes), failures=len(cases), repeated=sum(x["repeated"] for x in table),
                 public_replay_calls=cap["public_calls"], adapter_sha256=plan["adapter"],
                 first_statuses=dict(Counter(x["first_status"] for x in table)))
    return dict(scope=scope, model=model, rules=rules), table


def write_public(report, rows, output):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write_json(output/"summary.json", report)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output/"outcomes.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-tokens", action="store_true")
    args = parser.parse_args()
    token_check = None
    if args.verify_tokens:
        from scripts.analyze_repair_train import _tokenizer, verify_tokens
        original, histories = load_repair_run(args.root/"train/repair_run.json")
        token_check = _tokenizer(original["policy_identity"])
        print("Checked source generations", verify_tokens(original, histories, token_check))
    summary, rows = audit(args.root, tokenizer=token_check)
    write_public(summary, rows, args.output_dir)
    print("Audited TRAIN population", len(rows), "paired retries", summary["model"]["success"]["n"])
