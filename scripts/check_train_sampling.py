"""Count and validate production preference inputs without generating any candidates."""

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path.cwd()
    sys.path[:0] = [str(root), str(root / "src")]

from posttrainlab.preferences import collect_preferences, _prompt_ids
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.rl_data import load_rl_bundle
from posttrainlab.repair import load_repair_run
from posttrainlab.cli import code_checkout
from scripts.analyze_repair_train import _tokenizer
from scripts.collect_public_diagnostics import require


def budget(tasks, tokenizer, settings, capacity):
    prompts = [_prompt_ids(task, tokenizer, settings["max_prompt_tokens"]) for task in tasks]
    lengths = [len(p) for p in prompts]
    n = settings["samples_per_task"]
    rollout = [(t["task_id"], i) for t in tasks for i in range(n)]
    require(
        len(set(rollout)) == len(rollout)
        and len({canonical_sha256(p) for p in prompts}) == len(tasks),
        "duplicate prompt or sample slot",
    )
    require(max(lengths) + settings["max_new_tokens"] <= capacity, "context limit")
    return dict(
        task_count=len(tasks),
        prompt_min=min(lengths),
        prompt_max=max(lengths),
        distinct_prompt_tokens=sum(lengths),
        input_tokens_if_repeated=sum(lengths) * n,
        max_completion_tokens=len(rollout) * settings["max_new_tokens"],
        candidate_slots=len(rollout),
        rollout_order_sha256=canonical_sha256(rollout),
        prompt_ids_sha256=canonical_sha256(prompts),
    )


def check(args):
    rev, dirty = code_checkout()
    require(rev and not dirty, "clean checkout required")
    opts = dict(sft_run=args.sft_run, sft_reload=args.sft_reload, check_only=True)
    paths = [
        args.config,
        args.run,
        args.rl_bundle,
        args.sft_run,
        args.sft_reload,
        args.canary / "canary_result.json",
        args.canary / "generation.json",
    ]
    before = [file_sha256(f) for f in paths]
    check = collect_preferences(args.config, args.rl_bundle, args.output, **opts)
    source, tasks, _ = load_rl_bundle(args.rl_bundle, allow_fixture=False, include_private=False)
    run, eps = load_repair_run(args.run)
    config = json.loads(args.config.read_bytes())
    policy = run["policy_identity"]
    sft = check["initial_sft_adapter"]
    require(
        check["ok"]
        and not check["collection_executed"]
        and source["bundle_id"] == check["source_rl_bundle_id"]
        and policy["adapter"]["sha256"] == sft["sha256"]
        and policy["chat_template_sha256"] == sft["chat_template_sha256"]
        and [e["task_id"] for e in eps] == [t["task_id"] for t in tasks],
        "TRAIN policy mismatch",
    )
    b = budget(tasks, _tokenizer(policy), config["sampling"], policy["model_context_capacity"])
    require(b["candidate_slots"] == check["candidate_count"], "unexpected sampling count")
    gate, generation = (json.loads(f.read_bytes()) for f in paths[-2:])
    require(
        gate["gpu_canary_verified"] is False
        and gate["ok"] is False
        and generation["cached_logits_match"] is False
        and generation["device"] == "cuda"
        and generation["dtype"] == "bfloat16"
        and generation["model_artifact_identity"] != sft["sha256"],
        "expected separate failed GPU diagnostic",
    )
    require(
        before == [file_sha256(f) for f in paths]
        and check == collect_preferences(args.config, args.rl_bundle, args.output, **opts)
        and code_checkout() == (rev, False),
        "input drift",
    )
    return dict(
        **b,
        sampling=config["sampling"],
        train_only=True,
        source_sha256=before,
        train_bundle_id=source["bundle_id"],
        adapter_sha256=sft["sha256"],
        input_check_passed=True,
        historical_gpu_canary_passed=False,
        canary_adapter_sha256=generation["model_artifact_identity"],
        cache_max_absolute_error=generation["cache_max_absolute_error"],
        cache_tolerances=generation["cache_tolerances"],
        candidates_collected=0,
        training_executed=False,
        sampling_authorized_by_check=False,
        usable_preference_pairs=None,
        nonconstant_reward_groups=None,
        code_revision=rev,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "run", "sft-run", "sft-reload", "rl-bundle", "canary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = check(args)
    with args.output.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    print(result["task_count"], result["candidate_slots"], result["prompt_max"])
