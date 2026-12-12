"""Offline paired analysis of SFT, fixed-policy TRAIN sampling and fresh GRPO updates."""

from __future__ import annotations
import argparse
import csv
import math
import random
import symtable
import sys
import warnings
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo), str(repo / "src")]

from posttrainlab.code_eval import _jsonl, _write_json, _self_hash, extract_code, load_eval_bundle
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.preferences import _text_hash
from posttrainlab.training_run import _read
from scripts.check_phase36_precision import require, profile
from scripts.audit_phase36 import check_dev, audit_grpo, chain, verify_sequence
from scripts.sample_phase37 import source, recount, SEED


def unbound_stdlib(text):
    """Module references without a visible binding. No candidate code is evaluated."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            table = symtable.symtable(extract_code(text), "<candidate>", "exec")
    except (ValueError, SyntaxError, OverflowError, RecursionError):
        return None
    bound = {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported()}
    pending = [table]
    unresolved = set()
    while pending:
        scope = pending.pop()
        unresolved.update(
            s.get_name()
            for s in scope.get_symbols()
            if s.is_global()
            and s.is_referenced()
            and s.get_name() in sys.stdlib_module_names
            and s.get_name() not in bound
        )
        pending.extend(scope.get_children())
    return sorted(unresolved)


def match_training(left, right):
    require(
        left["tasks"] == right["tasks"] and left["forwards"] == right["forwards"],
        "unmatched TRAIN exposures",
    )


def summarize_pairs(pairs):
    require(bool(pairs) and bool(pairs[0][0]), "empty comparison")
    keys = list(pairs[0][0])
    per_seed = []
    for a, b in pairs:
        require(
            list(a) == keys == list(b)
            and all(type(row[k]) is bool for k in keys for row in (a, b)),
            "missing, reordered or non-boolean task result",
        )
        per_seed.append(
            dict(
                wins=[k for k in keys if b[k] and not a[k]],
                losses=[k for k in keys if a[k] and not b[k]],
                left=sum(a.values()),
                right=sum(b.values()),
            )
        )
    changes = [sum(b[k] - a[k] for a, b in pairs) for k in keys]
    denom = len(keys) * len(pairs)
    rng = random.Random(20261213)
    samples = sorted(sum(rng.choices(changes, k=len(keys))) / denom for _ in range(10000))
    return dict(
        per_seed=per_seed,
        n_tasks=len(keys),
        n_seeds=len(pairs),
        delta=sum(changes) / denom,
        paired_interval=[samples[249], samples[9749]],
        unit="task_with_all_seeds",
        bootstrap_draws=10000,
        bootstrap_seed=20261213,
        left_rate=sum(s["left"] for s in per_seed) / denom,
        right_rate=sum(s["right"] for s in per_seed) / denom,
    )


def check_extra(row, event, policy, prompt):
    require(
        canonical_sha256({k: v for k, v in row.items() if k != "candidate_id"})
        == row["candidate_id"]
        and row["prompt_input_ids"] == prompt
        and row["task_id"] == event["task_id"]
        and _text_hash(row["completion"]) == event["completion_sha256"]
        and canonical_sha256(row["completion_input_ids"]) == event["completion_token_ids_sha256"]
        and len(row["completion_input_ids"])
        == event["completion_tokens"]
        == row["completion_tokens"]
        and row["reward_record_sha256"] == event["record_sha256"]
        and row["status"] == event["status"]
        and row["reward"] == event["reward"] == int(event["success"])
        and event["split"] == "train"
        and event["train_only"]
        and not event["dev_content_consumed"]
        and not event["test_content_consumed"]
        and event["policy_sha256"] == policy,
        "unbound fifth draw",
    )


def capped_prefix(rows, remaining):
    """Spend only if a full 512-token draw can be paid before generation."""
    keep = []
    for r in rows:
        if remaining < 512:
            break
        require(0 < r["completion_tokens"] <= 512, "invalid draw length")
        keep.append(r)
        remaining -= r["completion_tokens"]
    return keep


def check_draws(previous, root):
    m, raw, _, _, targets = source(previous)
    extra = root / "extra"
    policy = _read(extra / "policy.json")
    require(
        policy["prior_policy_sha256"] == m["policy_sha256"]
        and policy["seed"] == SEED
        and policy["train_ids"] == [x["task_id"] for x in targets]
        and policy["plan_sha256"] == file_sha256(root / "plan.json")
        and policy["adapter"] == m["initial_sft_adapter"]["sha256"]
        and policy["model"] == m["config"]["model"]
        and policy["script_sha256"] == file_sha256(Path(__file__).with_name("sample_phase37.py")),
        "fifth draw policy mismatch",
    )
    rows = _jsonl(extra / "candidates.jsonl")[0]

    def events(folder):
        s = _read(folder / "session.json")
        _self_hash(s, "manifest_id")
        logs = _jsonl(folder / "rewards.jsonl", s["ledger"]["sha256"])[0]
        chain(logs)
        require(
            s["ok"]
            and not s["fixture"]
            and not s["backend_injected"]
            and s["policy_sha256"] == canonical_sha256(policy)
            and s["bundle_id"] == m["source_rl_bundle_id"]
            and s["rewarded_rollouts"] == len(rows)
            and all(
                s["sandbox_preflight"][k] == m["reward_summary"]["sandbox_preflight"][k]
                for k in ("image_id", "limits", "implementation_sha256", "worker_sha256")
            ),
            "judge mismatch",
        )
        return [e for e in logs if e["event"] == "rollout_reward"]

    prompts = {x["task_id"]: x["prompt_input_ids"] for x in raw}
    status = changes = 0
    for row, event, repeat in zip(rows, events(extra), events(root / "rejudge"), strict=True):
        check_extra(row, event, canonical_sha256(policy), prompts[row["task_id"]])
        require(
            all(
                event[k] == repeat[k]
                for k in (
                    "task_id",
                    "policy_sha256",
                    "completion_sha256",
                    "completion_token_ids_sha256",
                    "split",
                    "train_only",
                    "bundle_id",
                    "prompt_sha256",
                    "task_sha256",
                )
            ),
            "changed rejudge input",
        )
        status += int(event["status"] != repeat["status"])
        changes += int(event["reward"] != repeat["reward"])
        stop = (
            "eos" if row["completion_input_ids"][-1] in m["policy"]["eos_token_ids"] else "length"
        )
        require(
            row["termination"] == stop and (stop == "eos" or row["completion_tokens"] == 512),
            "stop drift",
        )
    result, pairs = recount(raw, m["task_ids"], rows)
    require(
        result == _read(extra / "result.json") and pairs == _jsonl(extra / "pair_ids.jsonl")[0],
        "selection drift",
    )
    new = {p["task_id"] for p in pairs} & set(policy["train_ids"])
    prefix = capped_prefix(rows, result["fixed_tokens"] - result["kept_tokens"])
    restricted = {r["task_id"] for r in prefix}
    result.update(
        token_cap_draws=result["kept_draws"] + len(prefix),
        token_cap_tokens=result["kept_tokens"] + sum(x["completion_tokens"] for x in prefix),
        token_cap_pairs=result["fixed_pairs"] + len(new & restricted),
        token_cap_reserve=512,
        token_cap_post_hoc=True,
        new_train_tasks=sorted(new),
        reward_changes=changes,
        status_changes=status,
        extra_statuses=dict(Counter(row["status"] for row in rows)),
        extra_cost=_read(extra / "cost.json"),
        baseline_cost=m["costs"]["collection_wall_seconds"],
    )
    return result


def check_training(path, method, expected):
    from posttrainlab.reload import validate_sft_reload_evidence, validate_grpo_reload_evidence

    folder = path / method
    run = folder / "training_run.json"
    reload_file = folder / "reload_verification.json"
    loader = validate_sft_reload_evidence if method == "sft" else validate_grpo_reload_evidence
    loaded, _ = loader(run, reload_file)
    report = _read(run)
    ident = report["identity"]
    t = report["trainer_result"]
    checks = t["validation"]
    grads = checks["gradient_steps"] if method == "sft" else t["gradient_steps"]
    require(
        report["ok"]
        and not report["check_only"]
        and report["training_executed"]
        and report["run_identity"] == canonical_sha256(ident)
        and not report["test_contents_opened"]
        and not t["test_data_consumed"]
        and (method == "sft" or (not report["dev_contents_opened"] and not t["dev_data_consumed"]))
        and t["config"] == expected
        and t["config_sha256"] == canonical_sha256(expected)
        and t["global_step"] == len(grads) == 16
        and checks["finite_nonzero_gradient_observed"]
        and checks["trainable_parameters_finite"]
        and checks["changed_parameter_tensor_count"] > 0
        and t["gpu_compatibility_verified"]
        and t["cost"]["gpu_memory"]["measured"]
        and not t["model"]["injected_fixture"]
        and loaded["model_artifact_identity"] == t["model_artifact_identity"]
        and all(
            math.isfinite(g["gradient_l2_norm"])
            and g["gradient_l2_norm"] >= 0
            and g["optimizer_step"] == i
            for i, g in enumerate(grads, 1)
        ),
        "training or reload invalid",
    )
    return (
        t,
        ident,
        dict(
            revision=ident["code_revision"],
            training_sha256=file_sha256(run),
            reload_max_abs=_read(reload_file)["max_absolute_error"],
            adapter_sha256=t["model_artifact_identity"],
            weights_sha256=t["model_artifact_sha256"]["adapter_model.safetensors"],
            nonzero_gradient_steps=sum(g["gradient_l2_norm"] > 0 for g in grads),
            steps=len(grads),
            peak_bytes=t["cost"]["gpu_memory"]["peak_allocated_bytes"],
            seconds=t["cost"]["wall_seconds"]["total"],
        ),
    )


def run(root, previous, train_file):
    plan = _read(root / "plan.json")
    require(
        plan["sft_seeds"] == [20261203, 20261213, 20261223]
        and plan["grpo_seeds"] == [20261204, 20261214]
        and plan["sft_rates"] == dict(standard=1e-4, lower=2.5e-5)
        and all(file_sha256(previous / k) == v for k, v in plan["sources"].items()),
        "source or plan changed",
    )
    dev = previous / "dev/bundle_manifest.json"
    dev_hash = file_sha256(dev)
    dev_ids = _read(dev)["task_ids"]
    rl = _read(previous / "rl_bundle/rl_manifest.json")
    ids = rl["task_ids"]
    require(
        len(ids) == len(set(ids)) == 119
        and len(dev_ids) == len(set(dev_ids)) == 42
        and not set(ids).intersection(dev_ids),
        "mismatched split",
    )
    m, _, _, _, _ = source(previous)
    mixed = [x["task_id"] for x in m["coverage"] if 0 < x["passed"] < 4]
    require(len(mixed) == 49, "screening source drift")
    prior_training, origin, prior_claim = check_training(previous, "sft", profile("sft_pilot"))
    require(
        origin["admission_sha256"] == plan["admission"]
        and m["initial_sft_adapter"]["sha256"] == prior_claim["adapter_sha256"],
        "wrong initial SFT",
    )
    records = _jsonl(train_file, origin["data"]["train"]["sha256"])[0]
    require(
        [t["id"] for t in records] == ids and all(t["split"] == "train" for t in records),
        "wrong labels",
    )
    findings = [unbound_stdlib(t["answer"]) for t in records]
    stats = dict(
        plan_sha256=file_sha256(root / "plan.json"),
        dev_sha256=dev_hash,
        test_evaluated=False,
        train_labels=dict(
            count=len(records),
            unparsed=findings.count(None),
            flagged=sum(bool(f) for f in findings),
        ),
        preferences=check_draws(previous, root),
        training={},
        dev={},
    )
    table = {k: dict(task_id=k) for k in dev_ids}
    outputs = {}

    def score(path, method, label, claim=None):
        rows, summary = check_dev(path, method, claim["adapter_sha256"] if claim else None)
        g = _read(path / (method + "_generation") / "generation_manifest.json")
        require(
            g["bundle_manifest_sha256"] == dev_hash
            and not g["code_dirty"]
            and g["task_ids"] == dev_ids
            and [r["task_id"] for r in rows] == dev_ids,
            "DEV cohort drift",
        )
        if claim:
            require(
                g["adapter"][method + "_run_sha256"] == claim["training_sha256"]
                and g["code_revision"] == claim["revision"],
                "generation provenance",
            )
        preds = _jsonl(path / (method + "_generation") / "predictions.jsonl")[0]
        outputs[label] = [p["completion_token_ids"] for p in preds]
        flags = {}
        for r, p in zip(rows, preds, strict=True):
            k = r["task_id"]
            table[k][label] = r["status"]
            table[k][label + "_tokens"] = r["completion_tokens"]
            names = unbound_stdlib(p["completion"])
            if names:
                flags[k] = names
        stats["dev"][label] = dict(**summary, stdlib_flags=flags)
        return {r["task_id"]: r["success"] for r in rows}

    score(previous, "base", "base")
    comparisons = {}
    training = stats["training"]
    for method, arms in [("sft", ["standard", "lower"]), ("grpo", ["uniform", "mixed"])]:
        paired = []
        for seed in plan[method + "_seeds"]:
            pair = []
            for arm in arms:
                label = f"{arm}_{seed}"
                sub = root / label
                reused = label == "uniform_20261204"
                path = previous if reused else sub
                cfg = _read(sub / "train.json")
                target = profile("sft_pilot" if method == "sft" else "grpo_train")
                target[method]["seed"] = seed
                if method == "sft":
                    target[method]["learning_rate"] = plan["sft_rates"][arm]
                elif arm == "mixed":
                    spec = cfg["mixed_train_preferences"]
                    require(
                        set(spec) == {"manifest", "sha256"}
                        and spec["sha256"]
                        == plan["sources"]["preferences/preference_manifest.json"],
                        "unbound prior",
                    )
                    target["mixed_train_preferences"] = spec
                require(
                    cfg == target and file_sha256(sub / "train.json") == plan["configs"][label],
                    "unplanned training config",
                )
                t, identity, claim = check_training(path, method, cfg)
                actual_cfg = previous / "config/grpo_train.json" if reused else sub / "train.json"
                require(
                    _read(actual_cfg) == cfg
                    and identity["config_sha256"] == file_sha256(actual_cfg),
                    "training configuration bytes",
                )
                used = t["consumed_ids"]["train"]
                if method == "sft":
                    require(
                        len(set(used)) == len(used) == 64
                        and set(used) <= set(ids)
                        and origin["data"] == identity["data"]
                        and identity["admission_sha256"] == plan["admission"]
                        and claim["revision"] == plan["sft_revision"],
                        "wrong SFT TRAIN examples",
                    )
                    claim.update(tasks=used, forwards=t["cost"]["forwards"]["train"])
                else:
                    pool = mixed if arm == "mixed" else ids
                    require(
                        identity["rl_bundle_id"] == rl["bundle_id"]
                        and t["admitted_train_task_ids"] == identity["train_task_ids"] == pool
                        and t["initial_sft_adapter"]
                        == identity["initial_sft_adapter"]
                        == {k: v for k, v in m["initial_sft_adapter"].items() if k != "source_kind"}
                        and len(set(used)) == len(used) == 16
                        and set(used) <= set(pool),
                        "GRPO train pool drift",
                    )
                    actual = audit_grpo(path, t, m)
                    require(
                        used == [x["task_id"] for x in t["group_statistics"]["records"]]
                        and actual["generated_tokens"]
                        == t["cost"]["generation"]["completion_tokens"],
                        "online mismatch",
                    )
                    claim.update(
                        **actual,
                        pool_size=len(pool),
                        tasks=used,
                        prior_mixed_tasks=len(set(mixed) & set(used)),
                        per_1000=1000
                        * actual["active_advantage_tokens"]
                        / actual["generated_tokens"],
                    )
                training[label] = claim
                pair.append(score(path, method, label, claim))
            left, right = [f"{a}_{seed}" for a in arms]
            if method == "sft":
                match_training(training[left], training[right])
            paired.append(pair)
        comparisons[method] = summarize_pairs(paired)
    repeated = "standard_20261203"
    prior_preds = _jsonl(previous / "sft_generation/predictions.jsonl")[0]
    check_dev(previous, "sft", prior_claim["adapter_sha256"])
    stats["repeat"] = dict(
        weights_identical=training[repeated]["weights_sha256"] == prior_claim["weights_sha256"],
        changed_outputs=sum(
            a != b["completion_token_ids"]
            for a, b in zip(outputs[repeated], prior_preds, strict=True)
        ),
    )
    stats["comparisons"] = comparisons
    stats["online_totals"] = {}
    for arm in ("uniform", "mixed"):
        claims = [training[f"{arm}_{seed}"] for seed in plan["grpo_seeds"]]
        totals = {
            k: sum(x[k] for x in claims)
            for k in (
                "verified_rollouts",
                "mixed_groups",
                "nonzero_gradient_steps",
                "generated_tokens",
                "active_advantage_tokens",
                "masked_rollouts",
                "online_rewards",
                "seconds",
                "steps",
            )
        }
        totals["per_1000"] = 1000 * totals["active_advantage_tokens"] / totals["generated_tokens"]
        totals["unique_tasks"] = len(set().union(*(x["tasks"] for x in claims)))
        stats["online_totals"][arm] = totals
    return stats, list(table.values())


def verify_tokens(root, previous, summary):
    from transformers import AutoTokenizer
    from posttrainlab.rl_data import load_rl_bundle
    from posttrainlab.generation import prepare_prompt_ids
    from posttrainlab.preferences import _prompt_ids

    tok = AutoTokenizer.from_pretrained(
        str(previous / "sft/model"), local_files_only=True, trust_remote_code=False
    )
    _, train, _ = load_rl_bundle(previous / "rl_bundle/rl_manifest.json", include_private=False)
    _, dev, _ = load_eval_bundle(previous / "dev/bundle_manifest.json", include_private=False)
    prompts = {t["task_id"]: _prompt_ids(t, tok, 2048) for t in train}

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    for path in [previous / "preferences/candidates.jsonl", root / "extra/candidates.jsonl"]:
        for row in _jsonl(path)[0]:
            require(
                prompts[row["task_id"]] == row["prompt_input_ids"]
                and decode(row["completion_input_ids"]) == row["completion"],
                "TRAIN reconstruction failed",
            )
    count = 0
    targets = [(previous, "base"), (previous, "sft")]
    for label in summary["training"]:
        path = previous if label == "uniform_20261204" else root / label
        method = "sft" if label.startswith(("standard", "lower")) else "grpo"
        targets.append((path, method))
        if method == "grpo":
            for t in _jsonl(path / "grpo/rollouts.jsonl")[0]:
                ids = t["completion_token_ids"]
                verify_sequence(
                    prompts[t["task_id"]],
                    ids,
                    decode(ids),
                    t["source_sequence_sha256"],
                    t["decoded_completion_sha256"],
                )
                count += 1
    for path, method in targets:
        preds = _jsonl(path / (method + "_generation") / "predictions.jsonl")[0]
        for t, c in zip(dev, preds, strict=True):
            require(
                t["task_id"] == c["task_id"]
                and canonical_sha256(prepare_prompt_ids(t, tok, 2048)) == c["prompt_token_sha256"]
                and decode(c["completion_token_ids"]) == c["completion"],
                "DEV reconstruction failed",
            )
    print(
        "Token verification passed:",
        len(targets) * len(dev),
        "DEV predictions,",
        count,
        "online rollouts, fixed and extra TRAIN samples",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "train", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--verify-tokens", action="store_true")
    args = p.parse_args()
    summary, rows = run(args.root, args.previous, args.train)
    if args.verify_tokens:
        verify_tokens(args.root, args.previous, summary)
    args.out.mkdir(parents=True, exist_ok=False)
    _write_json(args.out / "summary.json", summary)
    with (args.out / "dev.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print({k: v["correct"] for k, v in summary["dev"].items()})
