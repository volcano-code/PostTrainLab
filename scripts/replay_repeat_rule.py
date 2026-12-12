"""Replay frozen TRAIN public failures and test one deterministic third-turn edit."""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.cli import code_checkout
from posttrainlab.code_eval import _write_json, _write_jsonl, extract_code
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair_data import load_repair_bundle, repair_bundle_files
from posttrainlab.repair_interventions import branches, repeat
from posttrainlab.training_run import _input_changes, _read_hashed
from posttrainlab.typed_edits import propose_edits
from scripts.collect_public_diagnostics import (
    arguments, checked_sandbox, execute, plan_for, require,
)

OUTCOMES = ("changed_valid_program", "public_pass", "public_and_terminal_pass")
MODEL_COST = ("prompt_tokens", "completion_tokens", "generation_seconds", "model_generate_calls")
CHECK = ("status", "success", "tests_passed", "tests_total", "candidate_calls", "candidate_executed")


def program(turn):
    try:
        code = extract_code(turn["action"]["completion"])
    except (ValueError, SyntaxError, TypeError, RecursionError):
        code = None
    require(turn["code_sha256"] == (canonical_sha256(code) if code is not None else None),
            "recorded program digest mismatch")
    return code


def decide(prefix, row):
    """Only the first two turns and a verified public observation are available here."""
    repeated = repeat(prefix)
    require(repeated is row["repeat_before_third"], "repeat indicator drift")
    if not repeated:
        return None
    first = program(prefix[0])
    require(first is not None and first == program(prefix[1]), "non-identical repeat")
    proposals = propose_edits(first, **row["observation"])
    if not proposals:
        return None
    proposal = proposals[0]
    code = extract_code(proposal["code"])
    require(first != code, "ineffective edit")
    return dict(rule=proposal["rule"], code=code, code_sha256=canonical_sha256(code))


def outcome(digest, first, public, terminal):
    return dict(code_sha256=digest, changed_valid_program=digest is not None and digest != first,
                public_pass=public["success"], public_and_terminal_pass=public["success"] and terminal["success"])


def costs(public, finals, actions=()):
    result = {key: sum(a[key] for a in actions) for key in MODEL_COST}
    for scope, results in (("public", public), ("final", finals)):
        result[scope + "_checks"] = len(results)
        result[scope + "_calls"] = sum(r["candidate_executed"] for r in results)
        result[scope + "_candidate_calls"] = sum(r["candidate_calls"] for r in results)
        result[scope + "_seconds"] = sum(r["wall_seconds"] for r in results)
    return result


def replay_case(sandbox, preflight, ep, task, row, verifier, edit):
    require(ep["task_id"] == task["task_id"] == verifier["task_id"] == row["task_id"],
            "case identity mismatch")
    turns = ep["turns"]
    require(2 <= len(turns) <= 3 and (edit is None or len(turns) == 3), "missing retry")
    checks = []

    def check(code, *, final=False, recorded=None, origin):
        result = execute(sandbox, preflight, code, verifier if final else task, final=final)
        if origin == "baseline":
            require(recorded is not None and all(result[k] == recorded[k] for k in CHECK),
                    "recorded terminal drift" if final else "recorded public drift")
        # No assertion text, diagnostic values, tracebacks or raw sandbox output.
        checks.append(dict(origin=origin, final=final, code_sha256=canonical_sha256(code) if code else None,
                           **{k: result[k] for k in (*CHECK, "wall_seconds")}))
        return checks[-1]

    first = turns[0]["code_sha256"]
    public = [turns[0]["public_result"]]
    for turn in turns[1:]:
        code = program(turn)
        public.append(check(code, recorded=turn["public_result"], origin="baseline"))
    terminal = check(code, final=True, recorded=ep["final_result"], origin="baseline")
    a = outcome(turns[-1]["code_sha256"], first, public[-1], terminal)
    require(a["public_and_terminal_pass"] is ep["success"], "recorded success drift")
    actions = [turn["action"] for turn in turns]
    logical_a = costs(public, [terminal], actions)
    b, logical_b = a, logical_a
    if edit is not None:
        require(row["repeat_before_third"] and canonical_sha256(edit["code"]) == edit["code_sha256"],
                "unbound rule candidate")
        new_public = check(edit["code"], origin="rule")
        new_terminal = check(edit["code"], final=True, origin="rule")
        b = outcome(edit["code_sha256"], first, new_public, new_terminal)
        logical_b = costs(public[:2] + [new_public], [new_terminal], actions[:2])
    physical = costs([r for r in checks if not r["final"]], [r for r in checks if r["final"]])
    return dict(task_id=task["task_id"], episode_sha256=ep["episode_sha256"],
                observation_sha256=canonical_sha256(row["observation"]), first_code_sha256=first,
                repeated=row["repeat_before_third"], replaced=edit is not None,
                rule=edit["rule"] if edit else None, a=a, b=b, checks=checks,
                physical=physical, logical=dict(a=logical_a, b=logical_b))


def summarize(rows):
    def paired(cohort):
        return {k: branches([(r["a"][k], r["b"][k]) for r in cohort]) for k in OUTCOMES}

    def total(items):
        return {k: sum(v[k] for v in items) for k in costs([], [])}

    return {
        "all": paired(rows), "repeated": paired([r for r in rows if r["repeated"]]),
        "replaced": paired([r for r in rows if r["replaced"]]),
        "rules": dict(Counter(r["rule"] for r in rows if r["replaced"])),
        "physical": total([r["physical"] for r in rows]),
        "logical": {arm: total([r["logical"][arm] for r in rows]) for arm in ("a", "b")},
        "executions_by_origin": {
            key: costs([c for r in rows for c in r["checks"] if not c["final"] and c["origin"] == key],
                       [c for r in rows for c in r["checks"] if c["final"] and c["origin"] == key])
            for key in ("baseline", "rule")},
    }


def bind_sources(revision, tracked):
    """Across revisions, enforce the original intervention code and selection."""
    require(re.fullmatch("[0-9a-f]{40}", revision), "invalid capture revision")
    checkout = Path(__file__).resolve().parents[1]
    frozen = ("src/posttrainlab/typed_edits.py", "src/posttrainlab/repair_interventions.py")
    sources = {}
    for name in (*frozen, "scripts/collect_public_diagnostics.py",
                 "scripts/compare_feedback_cpu.py", "scripts/replay_repeat_rule.py"):
        path = checkout / name
        sources[name] = tracked[path] = file_sha256(path)
        if name in frozen:
            original = subprocess.check_output(["git", "-C", str(checkout), "show", revision + ":" + name])
            require(hashlib.sha256(original).hexdigest() == sources[name], "frozen intervention changed")
    return sources


def replay(args):
    from scripts.compare_feedback_cpu import load_inputs

    started = perf_counter()
    revision, dirty = code_checkout()
    require(revision and not dirty, "clean checkout required")
    run, cases, tracked, capture = load_inputs(args)
    capture_dir = args.capture.resolve()
    previous, digest = _read_hashed(capture_dir / "plan.json")
    sandbox, preflight = checked_sandbox(run)
    failures = [(ep, task) for ep, task, _ in cases]
    require(digest == capture["plan_sha256"] and run["run_id"] == capture["source_run_id"]
            and previous == plan_for(run, failures, preflight, previous["code_revision"])
            and len(cases) == capture["first_failures"]
            and sum(row["repeat_before_third"] for _, _, row in cases) == capture["repeated"],
            "capture population, plan or runtime drift")
    # Freeze every choice before opening the separate terminal partition for scoring.
    sources = bind_sources(previous["code_revision"], tracked)
    decisions = [decide(ep["turns"][:2], row) for ep, _, row in cases]
    plan = dict(schema_version=1, kind="train_repeat_rule_replay", split="train",
                source_run_id=run["run_id"], source_revision=run["code_revision"],
                source_run_sha256=file_sha256(args.run), code_revision=revision,
                source_files_sha256=sources, capture_sha256=tracked[capture_dir / "capture.json"],
                config_sha256=file_sha256(args.config), admission_sha256=file_sha256(args.admission),
                capture_revision=previous["code_revision"], capture_id=capture["capture_id"],
                capture_plan_sha256=digest, observations_sha256=capture["rows_sha256"],
                rule_design=previous["rule_design"], task_ids=previous["task_ids"],
                terminal=previous["terminal"], sandbox_preflight=preflight,
                arms=dict(a="Recorded last candidate, replayed", b="Rule on repeated failure, else A"),
                costs="Physical excludes capture. Logical includes first-turn collector costs and reused model actions.",
                rule_model_tokens=0, training_executed=False, held_out_evaluation=False,
                decisions=[dict(task_id=t["task_id"], rule=d["rule"], code_sha256=d["code_sha256"])
                           for (_, t, _), d in zip(cases, decisions, strict=True) if d])
    output = args.output_dir
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = output / "plan.json"
    _write_json(path, plan)
    tracked[path] = file_sha256(path)
    bundle_path = args.run.resolve().parent / run["bundle_manifest"]
    bundle, tasks, private = load_repair_bundle(bundle_path, include_private=True)
    require(bundle["bundle_id"] == run["bundle_id"] and bundle["split"] == "train", "bundle drift")
    tracked.update(repair_bundle_files(bundle_path, bundle))
    lookup = {t["task_id"]: (t, v) for t, v in zip(tasks, private, strict=True)}
    require(not _input_changes(tracked), "input drift before replay")
    rows = []
    for (ep, task, row), edit in zip(cases, decisions, strict=True):
        public, verifier = lookup[task["task_id"]]
        require(task == public, "task drift")
        rows.append(replay_case(sandbox, preflight, ep, task, row, verifier, edit))
    require(not _input_changes(tracked) and sandbox.preflight() == preflight
            and code_checkout() == (revision, False), "input, sandbox or source drift during replay")
    summary = dict(**summarize(rows), source_run_id=run["run_id"], capture_id=capture["capture_id"],
                   code_revision=revision, plan_sha256=tracked[path], baseline_reproduced=True,
                   rows_sha256=_write_jsonl(output / "rows.jsonl", rows), fresh_generations=0,
                   held_out_evaluation=False, training_executed=False, wall_seconds=perf_counter()-started)
    summary["replay_id"] = canonical_sha256(summary)
    _write_json(output / "summary.json", summary)
    _write_json(output / "checksums.json", {name: file_sha256(output / name) for name in
                                           ("plan.json", "rows.jsonl", "summary.json")})
    return summary


if __name__ == "__main__":
    parser = arguments()
    parser.description = __doc__
    parser.add_argument("--capture", type=Path, required=True)
    print(replay(parser.parse_args()))
