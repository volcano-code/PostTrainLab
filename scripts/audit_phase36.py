"""Recompute Phase 3.6 from TRAIN ledgers, saved CUDA probes and paired DEV evaluations."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import math
from pathlib import Path
import statistics
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.code_eval import _jsonl, _self_hash, _write_json
from posttrainlab.comparison import _load_run, compare_evaluations
from posttrainlab.preferences import load_preference_bundle, preference_signal
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.training_run import _read
from scripts.check_phase36_precision import profile, require, valid_positions

CONTRASTS = [("base", "sft"), ("sft", "dpo"), ("sft", "grpo")]
METHODS = ["base", "sft", "dpo", "grpo"]


def holm(p):
    require(all(math.isfinite(v) and 0 <= v <= 1 for v in p), "invalid p-value")
    adjusted = [0.0] * len(p)
    current = 0.0
    for rank, index in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        current = max(current, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = current
    return adjusted


def mean_informative(hist, k):
    """Mean chance of at least one pass AND one failure when taking k of the K samples without replacement."""
    K = len(hist) - 1
    require(
        type(k) is int
        and 2 <= k <= K
        and all(type(c) is int and c >= 0 for c in hist)
        and sum(hist) > 0,
        "need complete observed groups and 2 <= k <= K",
    )
    total = sum(hist) * math.comb(K, k)
    homogeneous = sum(c * (math.comb(i, k) + math.comb(K - i, k)) for i, c in enumerate(hist))
    return (total - homogeneous) / total


def actionable(d):
    h = d["passed_histogram"]
    return (
        d["fixture"] is False
        and d["evidence_level"] == "model_preferences"
        and d["task_count"] == 119
        and d["candidate_count"] == 476
        and d["samples_per_task"] == 4
        and len(h) == 5
        and all(type(n) is int and n >= 0 for n in h)
        and sum(h) == 119
        and d["pair_count"] == d["mixed_groups"] == sum(h[1:-1]) > 0
        and d["conflicting_text_groups"] == d["identical_text_or_token_pairs"] == 0
        and d["on_policy_grpo_evaluated"] is False
    )


def pair_length(pairs):
    delta = [len(p["chosen_input_ids"]) - len(p["rejected_input_ids"]) for p in pairs]
    return dict(
        shorter=sum(x < 0 for x in delta),
        equal=delta.count(0),
        longer=sum(x > 0 for x in delta),
        mean_delta=statistics.mean(delta),
        median_delta=statistics.median(delta),
    )


def online_counts(groups):
    require(groups and len(groups[0]) >= 2, "empty groups")
    K = len(groups[0])
    hist = [0] * (K + 1)
    active = masked = tokens = updates = 0
    for g in groups:
        require(
            len(g) == K and all(r["reward"] in (0.0, 1.0) for r in g), "incomplete binary group"
        )
        n = int(sum(r["reward"] for r in g))
        hist[n] += 1
        contributes = False
        for r in g:
            a, t = r["advantage"], r["active_loss_tokens"]
            capped = r["termination"] == "length"
            require(
                r["termination"] in ("length", "eos")
                and 0 < r["completion_tokens"] <= 512
                and t == (0 if capped else r["completion_tokens"])
                and (not capped or r["completion_tokens"] == 512),
                "loss mask mismatch",
            )
            require(
                math.isfinite(a) and (a == 0 if n in (0, K) else (a > 0 if r["reward"] else a < 0)),
                "advantages inconsistent with rewards",
            )
            masked += int(capped)
            if t and a:
                contributes = True
                tokens += t
                active += 1
        updates += int(contributes)
    return dict(
        passed_histogram=hist,
        mixed_groups=sum(hist[1:-1]),
        active_groups=updates,
        active_advantage_rollouts=active,
        active_advantage_tokens=tokens,
        masked_rollouts=masked,
    )


def pair_outcomes(rows, pairs):
    by_id = {r["candidate_id"]: r for r in rows}
    chosen = rejected = both = 0
    for pair in pairs:
        a, b = (by_id[pair[k + "_candidate_id"]] for k in ("chosen", "rejected"))
        require(
            a["task_id"] == b["task_id"] == pair["task_id"]
            and a["reward"] == 1
            and b["reward"] == 0,
            "chosen/rejected task or reward mismatch",
        )
        chosen += int(a["termination"] == "length")
        rejected += int(b["termination"] == "length")
        both += int(a["termination"] == b["termination"] == "eos")
    return dict(chosen_capped=chosen, rejected_capped=rejected, both_eos=both)


def exposure_counts(coverage, consumed):
    seen = set(consumed)
    require(seen <= {g["task_id"] for g in coverage}, "SFT labels outside TRAIN")
    out = {}
    for key, match in (("seen", True), ("unseen", False)):
        subset = [g["passed"] for g in coverage if (g["task_id"] in seen) == match]
        out[key] = dict(tasks=len(subset), passes=sum(subset), mixed=sum(0 < n < 4 for n in subset))
    return out


def check_signal(root):
    p = root / "preferences/preference_manifest.json"
    signal = preference_signal(p)
    require(
        signal == _read(root / "signal.json") and actionable(signal),
        "unusable or unchecked TRAIN pairs",
    )
    manifest, pairs, _ = load_preference_bundle(p)
    cfg = profile("preferences")
    require(
        cfg == manifest["config"]
        and manifest["source_rl_bundle_id"]
        == _read(root / "rl_bundle/rl_manifest.json")["bundle_id"],
        "wrong source or sampling profile",
    )
    rows = _jsonl(p.parent / "candidates.jsonl", manifest["files"]["candidates.jsonl"]["sha256"])[0]
    first = [r for r in rows if r["sample_index"] == 0]
    length = pair_length(pairs)
    signal.update(
        length=length,
        pair_endings=pair_outcomes(rows, pairs),
        sft_exposure=exposure_counts(
            manifest["coverage"],
            _read(root / "sft/training_run.json")["trainer_result"]["consumed_ids"]["train"],
        ),
        counts_by_status=dict(Counter(r["status"] for r in rows)),
        sampled_passes=sum(int(r["reward"]) for r in rows),
        truncated=sum(r["termination"] == "length" for r in rows),
        first_sample_passes=sum(int(r["reward"]) for r in first),
        mixed_without_replacement={
            str(k): mean_informative(signal["passed_histogram"], k) for k in (2, 3, 4)
        },
        costs={
            k: manifest["costs"][k]
            for k in (
                "generated_tokens_including_eos",
                "prompt_tokens_processed",
                "generation_seconds",
                "reward_execution_seconds",
                "gpu_peak_allocated_bytes",
                "collection_wall_seconds",
            )
        },
    )
    return signal, manifest, pairs


def chain(records):
    previous = None
    for i, r in enumerate(records):
        require(
            r.get("sequence") == i and r.get("previous_record_sha256") == previous, "ledger order"
        )
        _self_hash(r, "record_sha256")
        previous = r["record_sha256"]
    require(previous, "empty ledger")
    return previous


def precision(d, stage):
    require(
        d.get("kind") == "cuda_fp32_sampling_probe"
        and d["stage"] == stage
        and d["ok"]
        and not d["bf16_certified"],
        "wrong acceptance scope",
    )
    _self_hash(d, "probe_id")
    require(
        d["environment_ok"]
        and d["kernel"]["ok"]
        and d["kernel"]["triton_selected"]
        and d["kernel"]["dtype"] == "float32"
        and d["kernel"]["device"] == "cuda"
        and d["profile"] == {"device": "cuda", "dtype": "float32"}
        and d["benchmark_tasks"] == 0
        and d["sampling_profile_sha256"] == canonical_sha256(profile("preferences"))
        and d["cache_tolerances"] == {"atol": 0.02, "rtol": 0.02}
        and valid_positions(d["positions"]),
        "cache or gradient probe",
    )
    a, b = d["fixed_seed_samples"]
    require(a == b and len(a) == 3 and d["seed"] == 20261204, "sampling probe")
    return dict(
        probe_id=d["probe_id"],
        positions=len(d["positions"]),
        max_abs=max(r["max_abs"] for r in d["positions"]),
        max_tv=max(r["tv"] for r in d["positions"]),
        original_bf16_match=d["original_bf16_match"],
        original_bf16_max_abs=d["original_bf16_max_abs"],
        peak_allocated_bytes=d["peak_allocated_bytes"],
    )


def audit_loss(row):
    p, q = row["policy_completion_logps"], row["reference_completion_logps"]
    require(
        len(p) == len(q) == 2
        and len(row["pair_ids"]) == 1
        and row["reference_adapter"] == "ref"
        and row["completion_masks_verified"]
        and row["standard_sigmoid_loss_verified"],
        "DPO loss inputs",
    )
    margin = 0.1 * ((p[0] - q[0]) - (p[1] - q[1]))
    expected = max(0.0, -margin) + math.log1p(math.exp(-abs(margin)))
    require(
        math.isfinite(margin) and math.isclose(row["loss"], expected, rel_tol=1e-5, abs_tol=1e-6),
        "DPO loss mismatch",
    )
    return margin


def exposure_schedule(size, steps, accumulation):
    """Batch size 1. The final nonempty accumulation at each epoch ends an optimizer step."""
    require(
        all(type(v) is int and v > 0 for v in (size, steps, accumulation)), "invalid epoch geometry"
    )
    epoch = [min(accumulation, size - i) for i in range(0, size, accumulation)]
    return [epoch[i % len(epoch)] for i in range(steps)]


def audit_dpo(root, train, pairs, signal):
    require(
        train["identity"]["preference_bundle_id"] == signal["bundle_id"]
        and train["validation"]["frozen_reference_unchanged"]
        and train["reference_checks"]["after_logits_unchanged"],
        "wrong or mutable DPO reference",
    )
    ids = {p["pair_id"]: p for p in pairs}
    require(list(ids) == train["admitted_pair_ids"], "DPO admission drift")
    consumed = _jsonl(
        root / "dpo/consumed_pairs.jsonl", train["evidence_sha256"]["consumed_pairs.jsonl"]
    )[0]
    forwards = _jsonl(
        root / "dpo/loss_forwards.jsonl", train["evidence_sha256"]["loss_forwards.jsonl"]
    )[0]
    cfg = train["config"]["dpo"]
    require(cfg["batch_size"] == 1, "unexpected DPO batch size")
    schedule = exposure_schedule(len(ids), cfg["max_steps"], cfg["gradient_accumulation_steps"])
    step_ids = [i for i, n in enumerate(schedule, 1) for _ in range(n)]
    require(
        len(consumed) == len(forwards) == sum(schedule) == train["cost"]["loss_forwards"]["pairs"],
        "DPO exposure budget",
    )
    for start in range(0, len(consumed), len(ids)):
        epoch = consumed[start : start + len(ids)]
        require(len({r["pair_id"] for r in epoch}) == len(epoch), "duplicate pair within epoch")
    exposures = Counter()
    margins = []
    for i, (c, f) in enumerate(zip(consumed, forwards, strict=True)):
        p = ids[c["pair_id"]]
        require(
            c["task_id"] == p["task_id"]
            and f["pair_ids"] == [c["pair_id"]]
            and f["before_optimizer_step"] == c["before_optimizer_step"] == step_ids[i],
            "DPO forward order",
        )
        for side in ("chosen", "rejected"):
            tokens = p["prompt_input_ids"] + p[side + "_input_ids"]
            require(
                c[side + "_sequence_sha256"] == canonical_sha256(tokens)
                and c[side + "_tokens"] == len(p[side + "_input_ids"]),
                "DPO candidate drift",
            )
        exposures[c["pair_id"]] += 1
        margins.append(audit_loss(f))
    require(exposures == train["cost"]["trained_pair_exposures"], "DPO counts")
    return dict(
        pair_exposures=len(consumed),
        unique_pairs=len(exposures),
        min_seen=min(exposures.values()),
        max_seen=max(exposures.values()),
        pairs_by_step=schedule,
        mean_margin_by_step=[
            statistics.mean(m for s, m in zip(step_ids, margins, strict=True) if s == step)
            for step in range(1, len(schedule) + 1)
        ],
        reference_unchanged=True,
        recomputed_sigmoid_losses=len(margins),
    )


def audit_grpo(root, train, manifest):
    def rows(name):
        return _jsonl(root / "grpo" / name, train["evidence_sha256"][name])[0]

    ledger = rows("rewards.jsonl")
    chain(ledger)
    rows_out = rows("rollouts.jsonl")
    forwards = rows("loss_forwards.jsonl")
    events = [r for r in ledger if r["event"] == "rollout_reward"]
    require(len(rows_out) == len(events) == 128 and len(forwards) == 64, "GRPO rollout budget")
    ids = {}
    for i, (r, e) in enumerate(zip(rows_out, events, strict=True)):
        require(
            r["generation_batch"] == i // 8 + 1
            and r["sample_index"] == i % 8
            and r["reward_record_sha256"] == e["record_sha256"]
            and r["task_id"] == e["task_id"]
            and r["task_id"] in manifest["task_ids"]
            and r["reward"] == e["reward"]
            and r["decoded_completion_sha256"] == e["completion_sha256"]
            and len(r["completion_token_ids"]) == r["completion_tokens"] == e["completion_tokens"]
            and canonical_sha256(r["completion_token_ids"]) == e["completion_token_ids_sha256"]
            and e["split"] == "train"
            and e["train_only"]
            and not e["dev_content_consumed"]
            and not e["test_content_consumed"],
            "GRPO reward drift",
        )
        require(
            r["rollout_id"]
            == canonical_sha256(
                {
                    "run_identity": train["run_identity"],
                    **{k: v for k, v in r.items() if k != "rollout_id"},
                }
            ),
            "rollout hash",
        )
        ids[r["rollout_id"]] = r["generation_batch"]
    keys = [x for row in forwards for x in row["rollout_ids"]]
    require(
        len(ids) == len(keys) == len(set(keys)) == 128
        and set(ids) == set(keys)
        and all(
            len(f["rollout_ids"]) == 2
            and all(ids[x] == f["before_optimizer_step"] for x in f["rollout_ids"])
            for f in forwards
        ),
        "missing, repeated or stale rollout",
    )
    groups = [rows_out[i : i + 8] for i in range(0, 128, 8)]
    for g, raw in zip(groups, train["group_statistics"]["records"], strict=True):
        require(
            {r["task_id"] for r in g} == {raw["task_id"]}
            and raw["rewards"] == [r["reward"] for r in g]
            and raw["advantages"] == [r["advantage"] for r in g],
            "GRPO group mismatch",
        )
    result = online_counts(groups)
    require(
        result["mixed_groups"] == 16 - train["group_statistics"]["zero_variance_groups"],
        "GRPO group counts",
    )
    result.update(
        online_rewards=sum(int(e["reward"]) for e in events),
        unique_tasks=len({e["task_id"] for e in events}),
        generated_tokens=sum(r["completion_tokens"] for r in rows_out),
        verified_rollouts=len(events),
        active_loss_tokens=sum(r["active_loss_tokens"] for r in rows_out),
        passes_by_batch=[sum(int(r["reward"]) for r in g) for g in groups],
    )
    return result


def check_train(folder, method, config_name):
    from posttrainlab.reload import (
        validate_sft_reload_evidence,
        validate_dpo_reload_evidence,
        validate_grpo_reload_evidence,
    )

    loader = {
        "sft": validate_sft_reload_evidence,
        "dpo": validate_dpo_reload_evidence,
        "grpo": validate_grpo_reload_evidence,
    }[method]
    run = folder / "training_run.json"
    report = folder / "reload_verification.json"
    loaded, _ = loader(run, report)
    expected = profile(config_name)
    result = _read(run)["trainer_result"]
    checks = result["validation"]
    steps = result["global_step"]
    grads = checks["gradient_steps"] if method == "sft" else result["gradient_steps"]
    require(
        steps == expected[method]["max_steps"] == len(grads)
        and result["config"] == expected
        and result["model_artifact_identity"] == loaded["model_artifact_identity"]
        and result["test_data_consumed"] is False
        and result["gpu_compatibility_verified"]
        and checks["finite_nonzero_gradient_observed"]
        and checks["trainable_parameters_finite"]
        and checks["changed_parameter_tensor_count"] > 0
        and result["cost"]["gpu_memory"]["measured"]
        and all(
            math.isfinite(r["gradient_l2_norm"])
            and r["gradient_l2_norm"] >= 0
            and r["optimizer_step"] == i + 1
            for i, r in enumerate(grads)
        ),
        method + " training evidence",
    )
    return result, dict(
        steps=steps,
        nonzero_gradient_steps=sum(r["gradient_l2_norm"] > 0 for r in grads),
        peak_allocated_bytes=result["cost"]["gpu_memory"]["peak_allocated_bytes"],
        changed_tensors=checks["changed_parameter_tensor_count"],
        reload_max_abs=_read(report)["max_absolute_error"],
        adapter_sha256=loaded["model_artifact_identity"],
        training_sha256=file_sha256(run),
        reload_sha256=file_sha256(report),
        seconds=result["cost"]["wall_seconds"]["total"],
    )


def check_dev(root, method, adapter_hash):
    import hashlib

    path = root / (method + "_generation")
    gen = path / "generation_manifest.json"
    g = _read(gen)
    _self_hash(g, "manifest_id")
    m, rows = _load_run(root / (method + "_evaluation/evaluation_manifest.json"))
    require(
        g["model_execution_verified"]
        and g["ok"]
        and not g["fixture"]
        and g["split"] == "dev"
        and not g["private_verifiers_opened"]
        and not g["test_answers_opened"]
        and g["config"]["runtime"] == profile("generation")["runtime"]
        and g["config"]["generation"] == profile("generation")["generation"]
        and m["policy"] == g["policy"]
        and m["policy"]["training_stage"] == method
        and g["policy"]["adapter_sha256"] == adapter_hash
        and m["generation_manifest_sha256"] == file_sha256(gen)
        and m["generation_manifest_id"] == g["manifest_id"]
        and m["model_quality_evaluated"]
        and m["split"] == "dev"
        and len(rows) == 42,
        "DEV provenance " + method,
    )
    if method != "base":
        require(
            g["adapter"]["reload_verification"]["reload_report_sha256"]
            == file_sha256(root / method / "reload_verification.json"),
            "wrong DEV reload",
        )
    ps = _jsonl(path / "predictions.jsonl", g["predictions"]["sha256"])[0]
    for r, p in zip(rows, ps, strict=True):
        require(
            all(
                r[k] == p[k]
                for k in (
                    "policy_sha256",
                    "task_id",
                    "task_sha256",
                    "prompt_tokens",
                    "completion_tokens",
                )
            )
            and p["attempt"] == 1
            and p["tool_calls"] == 0
            and len(p["completion_token_ids"]) == p["completion_tokens"] <= 512
            and hashlib.sha256(p["completion"].encode()).hexdigest() == p["completion_sha256"],
            "prediction identity",
        )
    passed = sum(r["success"] for r in rows)
    require(
        passed == m["metrics"]["correct"] and m["metrics"]["pass_at_1"] == passed / len(rows),
        "DEV metrics",
    )
    return rows, dict(
        correct=passed,
        n=len(rows),
        rate=passed / len(rows),
        ci95=m["metrics"]["pass_at_1_ci95"],
        tokens=sum(r["completion_tokens"] for r in rows),
        status_counts=dict(Counter(r["status"] for r in rows)),
        truncated=sum(p["termination"] == "length" for p in ps),
        manifest_id=m["manifest_id"],
    )


def different_outputs(a, b):
    require([r["task_id"] for r in a] == [r["task_id"] for r in b], "output pairing")
    return sum(
        x["completion_token_ids"] != y["completion_token_ids"] for x, y in zip(a, b, strict=True)
    )


def contrast(root, left, right):
    def ev(key):
        return root / (key + "_evaluation/evaluation_manifest.json")

    fresh = compare_evaluations(ev(left), ev(right))
    require(
        fresh["ok"] and fresh == _read(root / (left + "-vs-" + right + ".json")),
        "paired recount mismatch",
    )
    result = {
        k: fresh[k]
        for k in (
            "right_wins",
            "right_losses",
            "both_pass",
            "both_fail",
            "pass_at_1_difference",
            "paired_bootstrap_ci95",
            "mcnemar_exact_two_sided_p",
            "bootstrap",
        )
    }

    result["changed_outputs"] = different_outputs(
        *[_jsonl(root / (k + "_generation/predictions.jsonl"))[0] for k in (left, right)]
    )
    return result


def verify_sequence(prompt, completion, decoded, fingerprint, text_hash):
    import hashlib

    require(
        canonical_sha256(prompt + completion) == fingerprint
        and hashlib.sha256(decoded.encode()).hexdigest() == text_hash,
        "token evidence mismatch",
    )


def tokens(root):
    """Optional offline reconstruction from the archived tokenizer, without loading weights."""
    from transformers import AutoTokenizer
    from posttrainlab.code_eval import load_eval_bundle
    from posttrainlab.generation import prepare_prompt_ids
    from posttrainlab.preferences import _prompt_ids
    from posttrainlab.rl_data import load_rl_bundle
    import hashlib

    tok = AutoTokenizer.from_pretrained(
        str(root / "sft/model"), local_files_only=True, trust_remote_code=False
    )
    manifest = _read(root / "preferences/preference_manifest.json")
    require(
        hashlib.sha256(tok.get_chat_template().encode()).hexdigest()
        == manifest["initial_sft_adapter"]["chat_template_sha256"],
        "changed template",
    )
    rl, train, _ = load_rl_bundle(root / "rl_bundle/rl_manifest.json", include_private=False)
    require(rl["bundle_id"] == manifest["source_rl_bundle_id"], "training identity mismatch")
    prompts = {t["task_id"]: _prompt_ids(t, tok, 2048) for t in train}

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    for c in _jsonl(root / "preferences/candidates.jsonl")[0]:
        require(
            c["prompt_input_ids"] == prompts[c["task_id"]]
            and decode(c["completion_input_ids"]) == c["completion"],
            "fixed policy token reconstruction failed",
        )
    for r in _jsonl(root / "grpo/rollouts.jsonl")[0]:
        ids = r["completion_token_ids"]
        verify_sequence(
            prompts[r["task_id"]],
            ids,
            decode(ids),
            r["source_sequence_sha256"],
            r["decoded_completion_sha256"],
        )
    _, dev, _ = load_eval_bundle(root / "dev/bundle_manifest.json", include_private=False)
    for m in METHODS:
        for t, c in zip(dev, _jsonl(root / (m + "_generation/predictions.jsonl"))[0], strict=True):
            require(
                c["task_id"] == t["task_id"]
                and c["prompt_token_sha256"] == canonical_sha256(prepare_prompt_ids(t, tok, 2048))
                and decode(c["completion_token_ids"]) == c["completion"],
                "DEV token reconstruction failed",
            )
    print("Token reconstruction OK, using the archived SFT tokenizer")


def run(root):
    acceptance = {}
    outcomes = {}
    train = {}
    plan = _read(root / "analysis_plan.json")
    for f, sha in plan["budgets"].items():
        require(file_sha256(root / "config" / f) == sha, "configuration changed")
    for key, folder, code in [
        ("gate", root / "gate/sft", "one"),
        ("sft", root / "sft", "sft_pilot"),
    ]:
        d = _read(root / (key + "_precision.json"))
        acceptance[key] = precision(d, key)
        result, s = check_train(folder, "sft", code)
        require(
            d["training_run_sha256"] == s["training_sha256"]
            and d["adapter_sha256"] == s["adapter_sha256"]
            and d["independent_reload_sha256"] == s["reload_sha256"],
            "probe not bound to SFT",
        )
        train[key] = s
    train["sft"].update(
        train_forwards=result["cost"]["forwards"]["train"],
        unique_tasks=len(set(result["consumed_ids"]["train"])),
    )
    signal, manifest, pairs = check_signal(root)
    sft_hash = train["sft"]["adapter_sha256"]
    require(
        manifest["initial_sft_adapter"]["sha256"] == sft_hash
        and manifest["source_code"]["revision"] == plan["revision"],
        "wrong SFT source",
    )
    for method in ("dpo", "grpo"):
        result, s = check_train(root / method, method, method + "_train")
        require(
            result["initial_sft_adapter"]["sha256"] == sft_hash and not result["dev_data_consumed"],
            "wrong continuation",
        )
        details = (
            audit_dpo(root, result, pairs, signal)
            if method == "dpo"
            else audit_grpo(root, result, manifest)
        )
        train[method] = {**s, **details}
    paired = {}
    for method in METHODS:
        rows, score = check_dev(
            root, method, None if method == "base" else train[method]["adapter_sha256"]
        )
        outcomes[method] = {r["task_id"]: r for r in rows}
        paired[method] = score
    ids = list(outcomes["base"])
    require(
        not set(ids).intersection(manifest["task_ids"])
        and all(list(rows) == ids for rows in outcomes.values()),
        "TRAIN/DEV overlap or missing task",
    )
    table = [
        {
            "task_id": k,
            **{m: outcomes[m][k]["status"] for m in METHODS},
            **{m + "_tokens": outcomes[m][k]["completion_tokens"] for m in METHODS},
        }
        for k in ids
    ]
    stats = {a + "_vs_" + b: contrast(root, a, b) for a, b in CONTRASTS}
    p = holm([x["mcnemar_exact_two_sided_p"] for x in stats.values()])
    for row, adjusted in zip(stats.values(), p, strict=True):
        row["holm_p"] = adjusted
    from scripts.replay_phase36_rewards import summarize

    repeat = summarize(root, root / "rejudge")
    session = _read(root / "rejudge/session.json")
    _self_hash(session, "manifest_id")
    require(
        repeat == _read(root / "rejudge/summary.json")
        and session["ok"]
        and not session["backend_injected"]
        and session["ledger"]["sha256"] == repeat["ledger_sha256"],
        "replay summary drift",
    )
    summary = dict(
        kind="phase36_cuda_fp32_pilot",
        rejudge=repeat,
        sampling_revision=plan["revision"],
        precision=acceptance,
        training=train,
        dev=paired,
        contrasts=stats,
        preferences=signal,
        analysis_plan_sha256=file_sha256(root / "analysis_plan.json"),
        test_evaluated=False,
        training_costs_matched=False,
    )
    return summary, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-tokens", action="store_true")
    args = parser.parse_args()
    report, table = run(args.root.resolve())
    if args.verify_tokens:
        tokens(args.root.resolve())
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write_json(args.output_dir / "summary.json", report)
    with (args.output_dir / "dev.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print({k: v["correct"] for k, v in report["dev"].items()})
