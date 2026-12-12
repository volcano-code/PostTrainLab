"""Paired public-feedback experiment, restricted to validated TRAIN collection."""

import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.cli import code_checkout
from posttrainlab.code_eval import _write_json, _write_jsonl, extract_code
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair import _check_execution
from posttrainlab.repair_cpu_probe import load_cpu_probe
from posttrainlab.repair_data import load_repair_bundle
from posttrainlab.repair_policy import prepare_repair_prompt
from posttrainlab.structure_feedback import eligible, prompts, choose_edit
from posttrainlab.training_run import _input_changes
from scripts.analyze_repair_train import verify_tokens
from scripts.collect_public_diagnostics import arguments, source, checked_sandbox, execute, require
from scripts.probe_repeated_repair import decode


def capture(sandbox, preflight, ep, task):
    first = ep["turns"][0]
    meta = None
    if first["code_sha256"]:
        code = extract_code(first["action"]["completion"])
        result = sandbox.run(
            code,
            task["public_tests"],
            task["public_imports"],
            candidate_names=task["candidate_names"],
            public_diagnostics=True,
            public_structure=True,
        )
        _check_execution(result, 1)
        keys = ("image", "image_id", "worker_sha256", "implementation_sha256", "limits")
        require(result.get("sandbox") == {k: preflight[k] for k in keys}, "public replay identity")
        meta = result["structure"]
    else:
        result = execute(sandbox, preflight, None, task)
    keys = ("status", "success", "tests_passed", "tests_total", "candidate_calls")
    require(all(first["public_result"][k] == result[k] for k in keys), "replay drift")
    take = eligible(ep, meta)
    hashes = {k: canonical_sha256(v) for k, v in prompts(ep, meta).items()} if take else {}
    return dict(
        task_id=task["task_id"],
        status=result["status"],
        executed=result["candidate_executed"],
        structure=meta,
        eligible=take,
        first_tokens=first["action"]["completion_tokens"],
        first_action_sha256=canonical_sha256(first["action"]),
        prompt_hashes=hashes,
    )


def verify_draft(cpu, prompt, draft, with_edit):
    """Parallel causal check including EOS. Discard the entire draft on any mismatch."""
    import torch

    x = torch.tensor([prompt + draft[:-1]], dtype=torch.long)
    require(len(prompt) + 512 <= cpu.identity["model_context_capacity"], "context overflow")
    with torch.inference_mode():
        logits = (
            cpu._model(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                use_cache=False,
                logits_to_keep=len(draft),
            )
            .logits[0]
            .float()
        )
        require(len(logits) == len(draft) and torch.isfinite(logits).all(), "invalid logits")
        greedy = logits.argmax(dim=-1).tolist()
        scores = []
        if with_edit and greedy == draft:
            vals, ids = logits.topk(k=8, dim=-1)
            for best, vs, ts in zip(greedy, vals.tolist(), ids.tolist(), strict=True):
                scores.append(
                    [[best, 0.0]]
                    + [[t, v - vs[0]] for v, t in zip(vs, ts, strict=True) if t != best][:7]
                )
    return greedy, scores


def generate(cpu, ep, task, obs, order):
    tok = cpu._tokenizer
    first = ep["turns"][0]["action"]
    draft = first["completion_token_ids"]
    require(
        draft[-1] in first["eos_token_ids"]
        and not set(draft[:-1]).intersection(first["eos_token_ids"]),
        "draft EOS",
    )

    def render(ids):
        return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    row = dict(task_id=task["task_id"], order=order, first_action_sha256=obs["first_action_sha256"])
    programs = {}
    arms = prompts(ep, obs["structure"])
    for arm in order:
        start = time.perf_counter()
        msgs = arms[arm]
        require(canonical_sha256(msgs) == obs["prompt_hashes"][arm], "prompt drift")
        prompt = prepare_repair_prompt(msgs, tok, 4096)
        greedy, scores = verify_draft(cpu, prompt, draft, arm == "D")
        matched = greedy == draft
        if matched:
            ids = draft
            code = extract_code(render(ids))
        else:
            action = cpu.generate(msgs, max_new_tokens=512, max_prompt_tokens=4096)
            code = decode(action, cpu.identity, 4096, msgs, tok)
            ids = action["completion_token_ids"]
        programs[arm] = code
        row[arm] = dict(
            prompt_sha256=canonical_sha256(msgs),
            prompt_tokens=len(prompt),
            completion_token_ids=ids,
            draft_argmax=greedy,
            matched=matched,
            seconds=time.perf_counter() - start,
            fallback=None if matched else action,
            repeat=code == extract_code(first["completion"]),
        )
        if arm == "D":
            edit = None
            if scores and len(task["candidate_names"]) == 1:
                edit = choose_edit(
                    ids,
                    scores,
                    render,
                    set(tok.all_special_ids) | set(first["eos_token_ids"]),
                    task["candidate_names"][0],
                )
            programs["E"] = extract_code(render(edit["ids"])) if edit else code
            row["E"] = dict(
                edit=edit, scores=scores, repeat=programs["E"] == extract_code(first["completion"])
            )
        print(task["task_id"], arm, matched, len(ids), round(row[arm]["seconds"], 2), flush=True)
    return row, programs


def trial(args):
    run, failures, episodes, _, tracked = source(args.run, args.config, args.admission)
    sandbox, preflight = checked_sandbox(run)
    revision = code_checkout()[0]
    out = args.output_dir
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    observations = [capture(sandbox, preflight, ep, task) for ep, task in failures]
    selected = [
        (*item, obs) for item, obs in zip(failures, observations, strict=True) if obs["eligible"]
    ]
    require(selected, "empty cohort")
    print("Selected", len(selected), "of", len(observations), flush=True)
    tracked[out / "observations.jsonl"] = _write_jsonl(out / "observations.jsonl", observations)
    cpu = load_cpu_probe(args.config, run["policy_identity"])
    try:
        verified = verify_tokens(run, episodes, cpu._tokenizer)
        digest = cpu.probe_sha256()
        if args.reference:
            tracked[args.reference] = file_sha256(args.reference)
            ref = json.loads(args.reference.read_text())
            require(
                ref["pid"] != os.getpid()
                and digest == ref["last_logits_sha256"]
                and all(
                    ref["identity"][k] == cpu.identity[k]
                    for k in (
                        "adapter_sha256",
                        "source_policy_sha256",
                        "model_revision",
                        "environment",
                        "probe_prompt_sha256",
                    )
                ),
                "reference probe mismatch",
            )
        plan = dict(
            source_run_id=run["run_id"],
            code_revision=revision,
            identity=cpu.identity,
            verified_actions=verified,
            last_logits_sha256=digest,
            prior_probe_match=bool(args.reference),
            observations_sha256=tracked[out / "observations.jsonl"],
            preflight=preflight,
            task_ids=[task["task_id"] for _, task, _ in selected],
            orders=["ABCD", "BCDA", "CDAB", "DABC"],
            inclusion="TRAIN first public assertion failure, direct sequence equality, EOS within 64 tokens",
            arms=dict(
                A="status",
                B="status+instruction",
                C="status+structure",
                D="status+structure+instruction",
                E="D + minimum penalty legal top-8 token substitution on verified copies, suffix fixed",
            ),
            decoding="full causal draft check including EOS, full cached greedy restart on mismatch",
            max_new_tokens=512,
            max_prompt_tokens=4096,
            training_executed=False,
            gpu_equivalence_claimed=False,
            model_quality_evaluated=False,
        )
        _write_json(out / "plan.json", plan)
        tracked[out / "plan.json"] = file_sha256(out / "plan.json")
        rows, codes = [], []
        with (out / "generations.jsonl").open("x") as stream:
            for i, (ep, task, obs) in enumerate(selected):
                row, programs = generate(cpu, ep, task, obs, plan["orders"][i % 4])
                print(json.dumps(row, allow_nan=False, sort_keys=True), file=stream, flush=True)
                rows.append(row)
                codes.append(programs)
        tracked[out / "generations.jsonl"] = file_sha256(out / "generations.jsonl")
        post = cpu.verify_unchanged()
    finally:
        cpu.close()
    require(not _input_changes(tracked), "input drift")
    bundle, _, private = load_repair_bundle(
        args.run.resolve().parent / run["bundle_manifest"], include_private=True
    )
    require(bundle["bundle_id"] == run["bundle_id"], "wrong grader")
    graders = {g["task_id"]: g for g in private}
    for row, programs, (_, task, _) in zip(rows, codes, selected, strict=True):
        for arm in row["order"] + "E":
            item = row[arm]
            if arm == "E" and not item["edit"]:
                item.update({k: row["D"][k] for k in ("public", "final", "success")})
                continue
            item["public"] = execute(sandbox, preflight, programs[arm], task)
            item["final"] = execute(
                sandbox, preflight, programs[arm], graders[row["task_id"]], final=True
            )
            item["success"] = item["public"]["success"] and item["final"]["success"]
        print("Graded", row["task_id"], [a for a in "ABCDE" if row[a]["success"]], flush=True)
    require(
        not _input_changes(tracked)
        and sandbox.preflight() == preflight
        and code_checkout() == (revision, False),
        "postflight drift",
    )
    summary = dict(
        rows_sha256=_write_jsonl(out / "rows.jsonl", rows),
        policy_postflight=post,
        generations_sha256=tracked[out / "generations.jsonl"],
        plan_sha256=tracked[out / "plan.json"],
        pairs=len(rows),
        wins={a: sum(r[a]["success"] for r in rows) for a in "ABCDE"},
    )
    summary["trial_id"] = canonical_sha256(summary)
    _write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--reference", type=Path)
    print(trial(parser.parse_args()))
