"""Replay a fixed TRAIN prefix and collect only budgeted fifth draws.

This is an exploratory ledger of candidate pairs, never a fixed-K DPO bundle.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo), str(repo / "src")]

from posttrainlab.cli import code_checkout
from posttrainlab.code_eval import _jsonl, _write_json, _write_jsonl
from posttrainlab.generation import validate_generated_tokens, _load_runtime
from posttrainlab.preferences import (
    load_preference_bundle,
    checked_sft_source,
    _sampling_config,
    _prompt_ids,
    _text_hash,
)
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.rewards import VerifiedCodeReward
from posttrainlab.rl_data import load_rl_bundle
from posttrainlab.training_run import _input_changes, _read
from scripts.check_phase36_precision import require, profile

SEED = 20261205


def valid(row, task, i):
    require(
        row["task_id"] == task
        and row["split"] == "train"
        and row["sample_index"] == i
        and type(row["reward"]) in (float, int)
        and row["reward"] in (0, 1)
        and type(row["completion_tokens"]) is int
        and row["completion_tokens"] > 0,
        "wrong task, split, sample order, cost or reward",
    )


def allocate(rows, tasks):
    require(
        len(tasks) == len(set(tasks)) > 0 and len(rows) == len(tasks) * 4,
        "incomplete fixed collection",
    )
    keep, constant = [], []
    for i, task in enumerate(tasks):
        seen = set()
        for j, row in enumerate(rows[4 * i : 4 * i + 4]):
            valid(row, task, j)
            if len(seen) < 2:
                keep.append(row)
                seen.add(row["reward"])
        if len(seen) == 1:
            constant.append(task)
    return keep, constant[: len(rows) - len(keep)]


def recount(rows, tasks, extra):
    keep, targets = allocate(rows, tasks)
    require(len(extra) == len(targets), "unexpected extra draw count")
    by_task = defaultdict(list)
    for row in keep:
        by_task[row["task_id"]].append(row)
    prior = sum(len({x["reward"] for x in g}) == 2 for g in by_task.values())
    for task, row in zip(targets, extra, strict=True):
        valid(row, task, 4)
        by_task[task].append(row)
    pairs = []
    for task, group in by_task.items():
        good = next((x for x in group if x["reward"]), None)
        bad = next((x for x in group if not x["reward"]), None)
        if good is not None and bad is not None:
            for x in group:
                require(
                    all(
                        x["reward"] == y["reward"]
                        or (
                            x["completion"] != y["completion"]
                            and x["completion_input_ids"] != y["completion_input_ids"]
                        )
                        for y in group
                    ),
                    "identical candidate with conflicting rewards",
                )
            pairs.append(
                dict(task_id=task, chosen=good["candidate_id"], rejected=bad["candidate_id"])
            )

    def tokens(samples):
        return sum(r["completion_tokens"] for r in samples)

    return dict(
        fixed_pairs=prior,
        adaptive_pairs=len(pairs),
        extra_pairs=len(pairs) - prior,
        fixed_draws=len(rows),
        kept_draws=len(keep),
        extra_draws=len(extra),
        adaptive_draws=len(keep) + len(extra),
        fixed_tokens=tokens(rows),
        kept_tokens=tokens(keep),
        extra_tokens=tokens(extra),
        adaptive_tokens=tokens(keep) + tokens(extra),
        physical_draws_including_prior=len(rows) + len(extra),
        physical_tokens_including_prior=tokens(rows) + tokens(extra),
    ), pairs


def source(previous):
    path = previous / "preferences/preference_manifest.json"
    m, _, tracked = load_preference_bundle(path)
    raw = _jsonl(path.parent / "candidates.jsonl", m["files"]["candidates.jsonl"]["sha256"])[0]
    b = previous / "rl_bundle/rl_manifest.json"
    frozen, tasks, _ = load_rl_bundle(b, include_private=False)
    require(
        m["config"] == profile("preferences")
        and frozen["bundle_id"] == m["source_rl_bundle_id"]
        and m["task_ids"] == [t["task_id"] for t in tasks]
        and len(tasks) == 119,
        "TRAIN source mismatch",
    )
    _, target = allocate(raw, m["task_ids"])
    return m, raw, tracked, b, [t for t in tasks if t["task_id"] in target]


def execute(previous, root):
    import torch

    revision, dirty = code_checkout()
    require(not dirty, "clean source required")
    plan = _read(root / "plan.json")
    require(
        all(
            file_sha256(previous / k) == v
            for k, v in plan["sources"].items()
            if k.startswith(("preferences/", "rl_bundle/", "sft/"))
        ),
        "source drift",
    )
    m, raw, tracked, b, tasks = source(previous)
    cfg = profile("preferences")
    adapter, meta, files = checked_sft_source(
        previous / "sft/training_run.json",
        previous / "sft/reload_verification.json",
        cfg["model"],
        cfg["runtime"],
    )
    require(m["initial_sft_adapter"] == meta, "SFT changed")
    tracked.update(files)
    tracked[root / "plan.json"] = file_sha256(root / "plan.json")
    script = Path(__file__).resolve()
    tracked[script] = file_sha256(script)
    dest = root / "extra"
    dest.mkdir(mode=0o700)
    start = time.monotonic()
    model, tok, _ = _load_runtime({**cfg, "generation": {"seed": SEED}}, adapter, None, None)
    decode, resolved, eos = _sampling_config(model, tok, cfg["sampling"])
    require(
        not any(p.requires_grad for p in model.parameters())
        and _text_hash(tok.chat_template) == meta["chat_template_sha256"]
        and canonical_sha256(resolved) == canonical_sha256(m["resolved_generation_config"])
        and torch.get_float32_matmul_precision() == "highest"
        and not torch.backends.cuda.matmul.allow_tf32,
        "sampling model, precision or decoder changed",
    )
    policy = dict(
        kind="phase37_fifth_draw",
        prior_policy_sha256=m["policy_sha256"],
        seed=SEED,
        train_ids=[t["task_id"] for t in tasks],
        revision=revision,
        script_sha256=tracked[script],
        plan_sha256=tracked[root / "plan.json"],
        model=cfg["model"],
        adapter=meta["sha256"],
    )
    _write_json(dest / "policy.json", policy)
    judge = VerifiedCodeReward(b, dest / "rewards.jsonl", policy_identity=policy)
    tracked.update(judge.tracked_files)
    setup = judge.preflight()
    require(
        setup["ok"]
        and all(
            setup[k] == m["reward_summary"]["sandbox_preflight"][k]
            for k in ("image_id", "worker_sha256", "limits", "implementation_sha256")
        ),
        "different judge",
    )
    extra = []
    with (dest / "candidates.jsonl").open("x", encoding="utf-8") as out:
        from posttrainlab.preferences import _append_json

        for task in tasks:
            prompt = _prompt_ids(task, tok, 2048)
            inputs = torch.tensor([prompt], device="cuda", dtype=torch.long)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    generation_config=decode,
                )
            ids, term = validate_generated_tokens(generated[0].tolist(), prompt, 512, eos)
            text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            values = judge(
                prompts=[task["prompt"]],
                completions=[text],
                task_id=[task["task_id"]],
                completion_ids=[ids],
            )
            event = judge.last_batch_records[0]
            record = dict(
                task_id=task["task_id"],
                split="train",
                sample_index=4,
                prompt_input_ids=prompt,
                completion_input_ids=ids,
                completion=text,
                completion_tokens=len(ids),
                termination=term,
                reward=values[0],
                status=event["status"],
                reward_record_sha256=event["record_sha256"],
            )
            record["candidate_id"] = canonical_sha256(record)
            extra.append(record)
            _append_json(out, record)
    session = judge.finish()
    require(
        session["ok"]
        and not session["backend_injected"]
        and not _input_changes(tracked)
        and code_checkout() == (revision, False),
        "collection drift",
    )
    _write_json(dest / "session.json", session)
    result, pairs = recount(raw, m["task_ids"], extra)
    _write_jsonl(dest / "pair_ids.jsonl", pairs)
    _write_json(
        dest / "cost.json",
        dict(wall_seconds=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated()),
    )
    _write_json(dest / "result.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    args = p.parse_args()
    execute(args.previous.resolve(), args.root.resolve())
