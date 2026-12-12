"""Offline integrity audit and privacy-preserving counts for the paired TRAIN trial."""

import argparse
import csv
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.code_eval import _jsonl, _self_hash, _write_json, extract_code
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair import (
    _check_execution,
    _validate_action,
    _validate_pair_decode,
    _validate_execution_environment,
    load_repair_run,
)
from posttrainlab.repair_data import load_repair_bundle
from posttrainlab.repair_policy import prepare_repair_prompt
from posttrainlab.structure_feedback import choose_edit, eligible, prompts
from posttrainlab.training_run import _read
from scripts.analyze_repair_train import _tokenizer, verify_tokens
from scripts.collect_public_diagnostics import require
from scripts.probe_repeated_repair import decode

ARMS = "ABCDE"


def validate_draft(item, draft):
    matched = item["draft_argmax"] == draft
    require(
        len(item["draft_argmax"]) == len(draft)
        and item["matched"] is matched
        and (item["fallback"] is None) == matched,
        "invalid draft trace",
    )
    expected = draft if matched else item["fallback"]["completion_token_ids"]
    require(expected == item["completion_token_ids"], "committed tokens differ from decoding")


def verify_edit(edit, scores, draft, matched):
    require(
        (not scores or matched) and (not scores or len(scores) == len(draft)), "scores without copy"
    )
    for row, token in zip(scores, draft):
        require(
            1 <= len(row) <= 8
            and row[0] == [token, 0]
            and len({t for t, _ in row}) == len(row)
            and all(type(t) is int and t >= 0 and math.isfinite(s) and s <= 0 for t, s in row),
            "top-k trace",
        )
    if edit is None:
        return
    i = edit["index"]
    ids = edit["ids"]
    require(
        scores
        and 0 <= i < len(draft) - 1
        and len(ids) == len(draft)
        and [j for j, x in enumerate(ids) if x != draft[j]] == [i]
        and [ids[i], -edit["penalty"]] in scores[i][1:],
        "invalid local edit",
    )


def arm_summary(rows, a):
    return dict(
        changed=sum(not r[a]["repeat"] for r in rows),
        public=sum(r[a]["public"]["success"] for r in rows),
        terminal=sum(r[a]["final"]["success"] for r in rows),
        success=sum(r[a]["success"] for r in rows),
    )


def tally(rows, a, b):
    pairs = [(r[a]["success"], r[b]["success"]) for r in rows]
    return dict(
        gained=pairs.count((False, True)),
        lost=pairs.count((True, False)),
        both=pairs.count((True, True)),
        neither=pairs.count((False, False)),
    )


def action_check(action, messages, identity, tok):
    _validate_action(action, identity, 512, 4096)
    _validate_pair_decode(action, identity, 512)
    if tok:
        decode(action, identity, 4096, messages, tok)


def validate_row(row, ep, task, obs, plan, n_final, tok):
    first = ep["turns"][0]["action"]
    draft = first["completion_token_ids"]
    messages = prompts(ep, obs["structure"])
    first_code = extract_code(first["completion"])
    require(row["first_action_sha256"] == obs["first_action_sha256"], "different first answer")
    for a in "ABCD":
        item = row[a]
        validate_draft(item, draft)
        require(
            obs["prompt_hashes"][a] == item["prompt_sha256"] == canonical_sha256(messages[a]),
            "wrong feedback",
        )
        if tok:
            prompt = prepare_repair_prompt(messages[a], tok, 4096)
            require(len(prompt) == item["prompt_tokens"], "prompt count")
        if item["fallback"] is not None:
            action_check(item["fallback"], messages[a], plan["identity"], tok)
            try:
                code = extract_code(item["fallback"]["completion"])
            except (ValueError, SyntaxError, TypeError, RecursionError):
                code = None
            require(
                item["fallback"]["prompt_tokens"] == item["prompt_tokens"], "fallback prompt count"
            )
        else:
            code = first_code
        require(item["repeat"] is (code == first_code), "change status")
    e, d = row["E"], row["D"]
    verify_edit(e["edit"], e["scores"], draft, d["matched"])
    require(bool(e["scores"]) == d["matched"], "missing verified scores")
    if tok and e["scores"] and len(task["candidate_names"]) == 1:

        def render(ids):
            return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        choice = choose_edit(
            draft,
            e["scores"],
            render,
            set(tok.all_special_ids) | set(first["eos_token_ids"]),
            task["candidate_names"][0],
        )
        require(choice == e["edit"], "different minimum-penalty edit")
    if e["edit"] is None:
        require(
            all(e[k] == d[k] for k in ("public", "final", "success", "repeat")), "E must reuse D"
        )
    else:
        require(e["repeat"] is False, "edit is a repeat")
    for arm in ARMS:
        item = row[arm]
        for key, total in (("public", 1), ("final", n_final)):
            result = item[key]
            _check_execution(result, total, invalid=result["status"] == "invalid_source")
            require("structure" not in result and "diagnostic" not in result, "diagnostic in grade")
            if result["candidate_executed"]:
                require(
                    all(
                        result["sandbox"][k] == plan["preflight"][k]
                        for k in ("worker_sha256", "implementation_sha256", "image_id", "limits")
                    ),
                    "sandbox drift",
                )
        require(
            item["success"] is (item["public"]["success"] and item["final"]["success"]),
            "incorrect reward",
        )


def audit(root, with_tokens=False):
    run, episodes = load_repair_run(root / "train/repair_run.json")
    bundle, public, private = load_repair_bundle(
        root / "train" / run["bundle_manifest"], include_private=True
    )
    _validate_execution_environment(run, bundle, episodes)
    require(
        run["train_only"] and run["task_count"] == 119 and run["policy_postflight"]["ok"],
        "wrong source",
    )
    counts = {x["task_id"]: len(x["final_tests"]) for x in private}
    failures = [
        (ep, t)
        for ep, t in zip(episodes, public, strict=True)
        if not ep["turns"][0]["public_result"]["success"]
    ]
    p = root / "trial"
    summary = _read(p / "summary.json")
    _self_hash(summary, "trial_id")
    plan = _read(p / "plan.json")
    identity = plan["identity"]
    _self_hash(identity, "policy_sha256")
    ref = _read(root / "previous_probe.json")
    _self_hash(ref["identity"], "policy_sha256")
    require(
        ref["last_logits_sha256"] == plan["last_logits_sha256"]
        and all(
            ref["identity"][k] == identity[k]
            for k in (
                "adapter_sha256",
                "source_policy_sha256",
                "model_revision",
                "environment",
                "probe_prompt_sha256",
            )
        ),
        "prior process probe mismatch",
    )
    require(
        summary["plan_sha256"] == file_sha256(p / "plan.json")
        and plan["source_run_id"] == run["run_id"]
        and identity["source_policy_sha256"] == run["policy_identity"]["policy_sha256"]
        and identity["runtime"] == {"device": "cpu", "dtype": "float32"}
        and not plan["training_executed"]
        and summary["policy_postflight"]["ok"]
        and plan["prior_probe_match"]
        and plan["orders"] == ["ABCD", "BCDA", "CDAB", "DABC"],
        "trial provenance",
    )
    tok = _tokenizer(run["policy_identity"]) if with_tokens else None
    if tok:
        require(verify_tokens(run, episodes, tok) == plan["verified_actions"], "original tokens")
    observations = _jsonl(p / "observations.jsonl", plan["observations_sha256"])[0]
    rows = _jsonl(p / "rows.jsonl", summary["rows_sha256"])[0]
    outputs = _jsonl(p / "generations.jsonl", summary["generations_sha256"])[0]
    selected = []
    for (ep, task), obs in zip(failures, observations, strict=True):
        first = ep["turns"][0]
        require(
            ep["task_id"] == task["task_id"] == obs["task_id"]
            and canonical_sha256(first["action"]) == obs["first_action_sha256"]
            and first["public_result"]["status"] == obs["status"]
            and obs["executed"] is first["public_result"]["candidate_executed"]
            and first["action"]["completion_tokens"] == obs["first_tokens"]
            and eligible(ep, obs["structure"]) is obs["eligible"],
            "inclusion drift",
        )
        if obs["eligible"]:
            selected.append((ep, task, obs))
    require(
        plan["task_ids"] == [t["task_id"] for _, t, _ in selected] == [r["task_id"] for r in rows]
        and len(rows) == summary["pairs"] == len(set(plan["task_ids"])),
        "missing or duplicate task",
    )
    for i, ((ep, task, obs), row, saved) in enumerate(zip(selected, rows, outputs, strict=True)):
        require(row["order"] == plan["orders"][i % 4], "arm order")
        for a in ARMS:
            graded = {k: v for k, v in row[a].items() if k not in ("public", "final", "success")}
            require(saved[a] == graded, "generation changed after grading")
        require(
            all(saved[k] == row[k] for k in ("task_id", "order", "first_action_sha256")),
            "wrong generation",
        )
        validate_row(row, ep, task, obs, plan, counts[ep["task_id"]], tok)
    anchor = _read(root / "control/anchor.json")
    require(
        anchor["task_id"] == rows[0]["task_id"] and anchor["postflight"]["ok"],
        "cached control mismatch",
    )
    for a, msg in prompts(selected[0][0], selected[0][2]["structure"]).items():
        action = anchor["actions"][a]
        action_check(action, msg, identity, tok)
        require(
            anchor["matches"][a]
            is (action["completion_token_ids"] == rows[0][a]["completion_token_ids"]),
            "anchor parity",
        )
    arms = {a: arm_summary(rows, a) for a in ARMS}
    for a in "ABCD":
        arms[a].update(
            prompt_tokens=sum(r[a]["prompt_tokens"] for r in rows),
            output_tokens=sum(len(r[a]["completion_token_ids"]) for r in rows),
            full_draft_matches=sum(r[a]["matched"] for r in rows),
            seconds=round(sum(r[a]["seconds"] for r in rows), 3),
        )
    require(summary["wins"] == {a: v["success"] for a, v in arms.items()}, "success summary")
    physical = [r[a] for r in rows for a in ARMS if a != "E" or r[a]["edit"]]
    records = []
    for obs in observations:
        rec = dict(
            task_id=obs["task_id"],
            status=obs["status"],
            first_tokens=obs["first_tokens"],
            selected=int(obs["eligible"]),
            **{
                k: (obs["structure"] or {}).get(k, "")
                for k in ("observed", "expected", "length", "order", "join")
            },
        )
        row = next((r for r in rows if r["task_id"] == obs["task_id"]), None)
        for a in ARMS:
            rec[a + "_changed"] = int(not row[a]["repeat"]) if row else ""
            for k in ("public", "final"):
                rec[a + "_" + k] = row[a][k]["status"] if row else ""
            rec[a + "_success"] = int(row[a]["success"]) if row else ""
        records.append(rec)
    return dict(
        trial_id=summary["trial_id"],
        source=plan["source_run_id"],
        code_revision=plan["code_revision"],
        train_tasks=len(episodes),
        failures=len(observations),
        replayed=sum(o["executed"] for o in observations),
        structured=sum(o["structure"] is not None for o in observations),
        selected=len(rows),
        anchor_matches=sum(anchor["matches"].values()),
        arms=arms,
        edits=sum(r["E"]["edit"] is not None for r in rows),
        candidate_programs=len(physical),
        docker_calls=sum(i[k]["candidate_executed"] for i in physical for k in ("public", "final")),
        paired={a + b: tally(rows, a, b) for a, b in ("AB", "AC", "BD", "CD", "AD", "DE")},
        sampling_executed=False,
        training_executed=False,
        gpu_equivalence_claimed=False,
    ), records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-tokens", action="store_true")
    args = parser.parse_args()
    report, records = audit(args.root, args.verify_tokens)
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write_json(args.output_dir / "summary.json", report)
    with (args.output_dir / "outcomes.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(report["arms"], report["anchor_matches"])
