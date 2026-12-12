"""Paired, single-retry CPU FP32 experiment on captured TRAIN histories only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.code_eval import _jsonl, _self_hash, _write_json, _write_jsonl
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair import _check_execution, load_repair_run
from posttrainlab.repair_cpu_probe import load_cpu_probe
from posttrainlab.repair_data import load_repair_bundle
from posttrainlab.repair_interventions import branches, render
from posttrainlab.training_run import _input_changes, _read_hashed
from scripts.analyze_repair_train import verify_tokens
from scripts.collect_public_diagnostics import (
    arguments, checked_sandbox, context, execute, plan_for, require, source,
)
from scripts.probe_repeated_repair import decode


def load_inputs(args):
    run, failures, _, _, tracked = source(args.run, args.config, args.admission)
    directory = args.capture.resolve()
    capture, tracked[directory/"capture.json"] = _read_hashed(directory/"capture.json")
    _self_hash(capture, "capture_id")
    plan, tracked[directory/"plan.json"] = _read_hashed(directory/"plan.json")
    rows, tracked[directory/"observations.jsonl"] = _jsonl(directory/"observations.jsonl",
                                                          capture["rows_sha256"])
    require(plan == plan_for(run, failures, plan["sandbox_preflight"], plan["code_revision"])
            and tracked[directory/"plan.json"] == capture["plan_sha256"]
            and run["run_id"] == capture["source_run_id"], "capture plan or source mismatch")
    cases = []
    for (ep, task), row in zip(failures, rows, strict=True):
        result = row["result"]
        invalid = result["status"] == "invalid_source"
        _check_execution(result, 1, invalid=invalid)
        if not invalid:
            require(result["sandbox"] == {k: plan["sandbox_preflight"][k] for k in
                    ("image", "image_id", "worker_sha256", "implementation_sha256", "limits")},
                    "execution identity mismatch")
        require(row == context(ep, task, result), "observation or treatment differs")
        cases.append((ep, task, row))
    require(capture["eligible_ids"] == [r["task_id"] for r in rows if r["eligible"]]
            and capture["first_failures"] == len(cases), "eligibility differs")
    return run, cases, tracked, capture


def verify_pairing(rows, ids):
    require(ids and len(set(ids)) == len(ids) and [r["task_id"] for r in rows] == ids,
            "incomplete or reordered CPU pairs")
    for i, row in enumerate(rows):
        require(row["order"] == ("AB" if i % 2 == 0 else "BA"), "incorrect arm order")
        require(row["A"]["action"]["prompt_token_ids"] != row["B"]["action"]["prompt_token_ids"],
                "treatment was not tokenized")


def summarize(rows):
    comparisons = {}
    for label, get in [("public", lambda x: x["public"]["success"]),
                       ("success", lambda x: x["success"]), ("changed", lambda x: x["changed"])]:
        comparisons[label] = branches([(get(r["A"]), get(r["B"])) for r in rows])
    comparisons["identical_outputs"] = sum(r["A"]["action"]["completion_token_ids"] ==
                                           r["B"]["action"]["completion_token_ids"] for r in rows)
    for arm in "AB":
        values = [r[arm] for r in rows]
        comparisons[arm] = dict(
            generations=len(values), public_calls=sum(x["public"]["candidate_executed"] for x in values),
            grader_calls=sum(x["final"]["candidate_executed"] for x in values),
            **{k: sum(x["action"][k] for x in values) for k in
               ("prompt_tokens", "completion_tokens", "generation_seconds")})
    return comparisons


def _generate(cpu, ep, capture_row, arm):
    messages = render(ep, capture_row["observation"], arm)
    digest = canonical_sha256(messages)
    require(digest == capture_row["prompt_hashes"][arm], "precommitted prompt changed")
    action = cpu.generate(messages, max_new_tokens=512, max_prompt_tokens=4096)
    code = decode(action, cpu.identity, 4096, messages, cpu._tokenizer)
    changed = code is not None and canonical_sha256(code) != capture_row["first_code_sha256"]
    return dict(prompt_sha256=digest, action=action, changed=changed,
                code_sha256=canonical_sha256(code) if code is not None else None), code


def run_model(args):
    run, cases, tracked, capture = load_inputs(args)
    selected = [case for case in cases if case[2]["eligible"]]
    require(selected, "no actionable public feedback in this capture")
    sandbox, preflight = checked_sandbox(run)
    require(preflight == _read_hashed(args.capture/"plan.json")[0]["sandbox_preflight"],
            "different sandbox from the observation run")
    out = args.output_dir
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    # The read-only child exits and frees its weights before the parent loads its own copy.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--probe-only"],
                   check=True)
    check, tracked[out/"reload.json"] = _read_hashed(out/"reload.json")
    cpu = load_cpu_probe(args.config, run["policy_identity"])
    try:
        require(check["pid"] != os.getpid() and check["identity"] == cpu.identity
                and cpu.probe_sha256() == check["last_logits_sha256"], "CPU reload fingerprint mismatch")
        _, episodes = load_repair_run(args.run)
        verified = verify_tokens(run, episodes, cpu._tokenizer)
        plan = dict(kind="cpu_fp32_single_retry", split="train", source_run_id=run["run_id"],
                    capture_id=capture["capture_id"], policy_sha256=cpu.identity["policy_sha256"],
                    reload_sha256=tracked[out/"reload.json"], task_ids=capture["eligible_ids"],
                    pid=os.getpid(), last_logits_sha256=check["last_logits_sha256"],
                    independent_process_probe_match=True, gpu_equivalence_claimed=False,
                    training_executed=False, model_quality_evaluated=False, verified_source_actions=verified,
                    order="alternating AB, BA", max_new_tokens=512, max_prompt_tokens=4096)
        _write_json(out/"plan.json", plan)
        tracked[out/"plan.json"] = file_sha256(out/"plan.json")
        rows, codes = [], []
        with (out/"generations.jsonl").open("x", encoding="utf-8") as stream:
            for i, (ep, task, obs) in enumerate(selected):
                row = dict(task_id=task["task_id"], order="AB" if i % 2 == 0 else "BA",
                           first_action_sha256=obs["first_action_sha256"])
                programs = {}
                for arm in row["order"]:
                    row[arm], programs[arm] = _generate(cpu, ep, obs, arm)
                print(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False), file=stream, flush=True)
                rows.append(row)
                codes.append(programs)
                print("Generated pair", i+1, "/", len(selected), flush=True)
        tracked[out/"generations.jsonl"] = file_sha256(out/"generations.jsonl")
        postflight = cpu.verify_unchanged()
    finally:
        cpu.close()
    verify_pairing(rows, plan["task_ids"])
    require(not _input_changes(tracked), "input changed before grading")
    # No more model calls. The policy never sees any new grading results.
    bundle, _, private = load_repair_bundle(args.run.resolve().parent / run["bundle_manifest"],
                                           include_private=True)
    require(bundle["bundle_id"] == run["bundle_id"], "wrong grader bundle")
    graders = {v["task_id"]: v for v in private}
    for row, programs, (_, task, _) in zip(rows, codes, selected, strict=True):
        for arm in row["order"]:
            item, code = row[arm], programs[arm]
            item["public"] = execute(sandbox, preflight, code, task)
            item["final"] = execute(sandbox, preflight, code, graders[task["task_id"]], final=True)
            item["success"] = item["public"]["success"] and item["final"]["success"]
    require(not _input_changes(tracked) and sandbox.preflight() == preflight, "postflight mismatch")
    report = {**plan, **summarize(rows), "policy_postflight": postflight,
              "rows_sha256": _write_jsonl(out/"rows.jsonl", rows),
              "generations_sha256": tracked[out/"generations.jsonl"], "plan_sha256": tracked[out/"plan.json"]}
    report["comparison_id"] = canonical_sha256(report)
    _write_json(out/"summary.json", report)
    return report


def main():
    parser = arguments()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if not args.probe_only:
        print(run_model(args)["comparison_id"])
        return
    run, _, _, _ = load_inputs(args)
    cpu = load_cpu_probe(args.config, run["policy_identity"])
    try:
        check = dict(identity=cpu.identity, pid=os.getpid(), last_logits_sha256=cpu.probe_sha256(),
                     postflight=cpu.verify_unchanged())
        _write_json(args.output_dir/"reload.json", check)
    finally:
        cpu.close()


if __name__ == "__main__":
    main()
