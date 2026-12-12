"""Re-execute all first public failures without invoking a model or terminal grader."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.cli import code_checkout
from posttrainlab.code_eval import _write_json, _write_jsonl, extract_code
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair import (
    _check_execution, _invalid_source, _validate_execution_environment, load_repair_run,
)
from posttrainlab.repair_collection import validate_collector
from posttrainlab.repair_data import load_repair_bundle
from posttrainlab.repair_interventions import eligible, evidence, render, repeat
from posttrainlab.sandbox import DockerSandbox
from posttrainlab.training_run import _input_changes
from scripts.analyze_repair_train import _tokenizer, verify_tokens


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def source(run_path, config_path, admission_path):
    revision, dirty = code_checkout()
    require(revision and not dirty, "use a clean committed checkout")
    run_path = run_path.resolve()
    digest = file_sha256(run_path)
    run, episodes = load_repair_run(run_path)
    exposures, tracked = validate_collector(run, config_path, admission_path, run_path)
    bundle_path = run_path.parent / run["bundle_manifest"]
    bundle, tasks, _ = load_repair_bundle(bundle_path, include_private=False)
    _validate_execution_environment(run, bundle, episodes)
    require(run["sandbox_preflight"]["ok"] and run["policy_postflight"]["ok"]
            and run["bundle_id"] == bundle["bundle_id"], "collector identity")
    tracked[run_path] = digest
    tracked[bundle_path] = run["bundle_manifest_sha256"]
    tracked.update({run_path.parent / f: info["sha256"] for f, info in run["files"].items()})
    failures = []
    for ep, task in zip(episodes, tasks, strict=True):
        require(ep["task_id"] == task["task_id"] and ep["turns"] and ep["turns"][0]["public_result"],
                "missing first public outcome")
        if ep["turns"][0]["public_result"]["success"] is False:
            failures.append((ep, task))
    return run, failures, episodes, exposures, tracked


def checked_sandbox(run):
    old = run["sandbox_preflight"]
    sandbox = DockerSandbox(old["limits"])
    current = sandbox.preflight()
    # Only the controller gained the observational hook. Worker and scorer must match.
    keys = ("image_id", "image", "worker_sha256", "limits", "image_architecture",
            "controller_implementation", "controller_python", "controller_machine")
    require(current["ok"] and all(current[k] == old[k] for k in keys) and
            current["implementation_files"]["verifier.py"] == old["implementation_files"]["verifier.py"],
            "Docker runtime, verifier or worker mismatch")
    return sandbox, current


def execute(sandbox, preflight, code, task, *, final=False, diagnostic=False):
    require(not (diagnostic and final), "terminal diagnostics forbidden")
    key = "final" if final else "public"
    tests = task[key + "_tests"]
    if code is None:
        return _invalid_source(len(tests))
    result = sandbox.run(code, tests, task[key + "_imports"], candidate_names=task["candidate_names"],
                         public_diagnostics=diagnostic)
    _check_execution(result, len(tests))
    fields = ("image", "image_id", "worker_sha256", "implementation_sha256", "limits")
    require(result.get("sandbox") == {k: preflight[k] for k in fields}, "sandbox mismatch")
    return result


def context(ep, task, result):
    turn = ep["turns"][0]
    keys = ("status", "success", "tests_passed", "tests_total", "candidate_calls")
    require(all(result[k] == turn["public_result"][k] for k in keys), "first execution drift")
    meta = evidence(task, result)
    prompts = {arm: canonical_sha256(render(ep, meta, arm)) for arm in ("A", "B")} if eligible(meta) else {}
    return dict(task_id=task["task_id"], first_action_sha256=canonical_sha256(turn["action"]),
                first_code_sha256=turn["code_sha256"], observation=meta, prompt_hashes=prompts,
                eligible=eligible(meta), repeat_before_third=repeat(ep["turns"][:2]),
                result=result)


def plan_for(run, failures, preflight, revision):
    return dict(schema_version=1, split="train", source_run_id=run["run_id"], code_revision=revision,
                adapter=run["policy_identity"]["adapter"]["sha256"], sandbox_preflight=preflight,
                task_ids=[t["task_id"] for _, t in failures],
                scope="All first public failures including invalid source. TRAIN only.",
                model_subset="All direct equality type mismatches or allowlisted exceptions on first public check.",
                model_design="One greedy retry per arm with the same initial messages and first answer. "
                             "A original status/count, B adds type or exception and a repair instruction. "
                             "Alternate AB/BA in selected order. CPU FP32 diagnostic, no CUDA equivalence.",
                model_budget=dict(max_new_tokens=512, max_prompt_tokens=4096, max_retries_per_arm=1),
                rule_design="Use first applicable deterministic type/import edit on turn three only if "
                            "first two programs parse, fail and match. Keep recorded baseline otherwise.",
                outcomes=["changed_valid_program", "public_pass", "public_and_terminal_pass"],
                terminal="One final check per new candidate after stopping. Never returned to the policy.",
                training_executed=False, held_out_evaluation=False)


def collect(run_path, config, admission, output):
    run, failures, episodes, _, tracked = source(run_path, config, admission)
    tokenizer = _tokenizer(run["policy_identity"])
    verified = verify_tokens(run, episodes, tokenizer)
    sandbox, preflight = checked_sandbox(run)
    revision = code_checkout()[0]
    plan = plan_for(run, failures, preflight, revision)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    plan_path = output / "plan.json"
    _write_json(plan_path, plan)
    tracked[plan_path] = file_sha256(plan_path)
    rows = []
    for ep, task in failures:
        turn = ep["turns"][0]
        code = extract_code(turn["action"]["completion"]) if turn["code_sha256"] else None
        result = execute(sandbox, preflight, code, task, diagnostic=True)
        rows.append(context(ep, task, result))
    require(not _input_changes(tracked) and sandbox.preflight() == preflight
            and code_checkout() == (revision, False), "inputs changed during capture")
    summary = dict(plan_sha256=tracked[plan_path], rows_sha256=_write_jsonl(output/"observations.jsonl", rows),
                   source_run_id=run["run_id"], verified_generations=verified, first_failures=len(rows),
                   eligible_ids=[r["task_id"] for r in rows if r["eligible"]],
                   repeated=sum(r["repeat_before_third"] for r in rows),
                   public_calls=sum(r["result"]["candidate_executed"] for r in rows),
                   final_calls=0, fresh_generations=0)
    summary["capture_id"] = canonical_sha256(summary)
    _write_json(output/"capture.json", summary)
    return summary


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "config", "admission", "output-dir"):
        parser.add_argument("--"+key, type=Path, required=True)
    return parser


if __name__ == "__main__":
    args = arguments().parse_args()
    print(collect(args.run, args.config, args.admission, args.output_dir))
