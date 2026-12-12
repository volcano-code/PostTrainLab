"""Separate TRAIN-only reassessment of both DPO sides and all original timeouts.

No model calls, resampling or reselection. Reuses the original Docker judge.
"""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo), str(repo / "src")]

from posttrainlab.code_eval import _jsonl, _write_json
from posttrainlab.preferences import load_preference_bundle
from posttrainlab.rewards import VerifiedCodeReward
from posttrainlab.rl_data import load_rl_bundle
from scripts.check_phase36_precision import require
from scripts.audit_phase36 import chain


def replay_rows(rows, pairs):
    keys = {p[side + "_candidate_id"] for p in pairs for side in ("chosen", "rejected")}
    require(len(keys) == 2 * len(pairs), "repeated pair member")
    keys.update(r["candidate_id"] for r in rows if r["status"] == "timeout")
    selected = [r for r in rows if r["candidate_id"] in keys]
    require(
        len(selected) == len(keys) and {r["candidate_id"] for r in selected} == keys,
        "missing replay inputs",
    )
    return selected


def source(root):
    p = root / "preferences/preference_manifest.json"
    manifest, pairs, _ = load_preference_bundle(p)
    rows = _jsonl(p.parent / "candidates.jsonl", manifest["files"]["candidates.jsonl"]["sha256"])[0]
    return manifest, pairs, replay_rows(rows, pairs)


def summarize(root, path):
    m, pairs, selected = source(root)
    logs, digest = _jsonl(path / "rewards.jsonl")
    chain(logs)
    events = [r for r in logs if r["event"] == "rollout_reward"]
    selected_ids = {p[side + "_candidate_id"] for p in pairs for side in ("chosen", "rejected")}
    flipped = status_changes = pair_flips = 0
    for a, b in zip(selected, events, strict=True):
        require(
            b["task_id"] == a["task_id"]
            and b["completion_token_ids_sha256"] == a["completion_token_ids_sha256"]
            and b["completion_sha256"] == a["completion_sha256"]
            and b["reward"] in (0.0, 1.0)
            and b["train_only"]
            and b["split"] == "train"
            and not b["test_content_consumed"]
            and not b["dev_content_consumed"]
            and b["policy_sha256"] == m["policy_sha256"],
            "replay identity",
        )
        status_changes += a["status"] != b["status"]
        flipped += a["reward"] != b["reward"]
        pair_flips += a["candidate_id"] in selected_ids and a["reward"] != b["reward"]
    return dict(
        candidate_count=len(selected),
        pair_sides=len(selected_ids),
        original_timeouts=sum(r["status"] == "timeout" for r in selected),
        selected_timeouts=sum(
            r["status"] == "timeout" and r["candidate_id"] in selected_ids for r in selected
        ),
        reward_changes=flipped,
        changed_pair_rewards=pair_flips,
        status_changes=status_changes,
        ledger_sha256=digest,
        selection_changed=False,
    )


def execute(root, path):
    m, _, selected = source(root)
    bundle = root / "rl_bundle/rl_manifest.json"
    frozen, tasks, _ = load_rl_bundle(bundle, include_private=False)
    require(frozen["bundle_id"] == m["source_rl_bundle_id"], "wrong TRAIN bundle")
    prompts = {t["task_id"]: t["prompt"] for t in tasks}
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    judge = VerifiedCodeReward(bundle, path / "rewards.jsonl", policy_identity=m["policy"])
    pre = judge.preflight()
    original = m["reward_summary"]["sandbox_preflight"]
    require(
        pre["ok"]
        and all(
            pre[k] == original[k]
            for k in ("image_id", "worker_sha256", "limits", "implementation_sha256")
        ),
        "judge identity",
    )
    for c in selected:
        judge(
            prompts=[prompts[c["task_id"]]],
            completions=[c["completion"]],
            task_id=[c["task_id"]],
            completion_ids=[c["completion_input_ids"]],
        )
    result = judge.finish()
    require(result["ok"], "invalid repeat session")
    _write_json(path / "session.json", result)
    report = summarize(root, path)
    require(result["ledger"]["sha256"] == report["ledger_sha256"], "repeat ledger digest")
    _write_json(path / "summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    print(execute(args.root, args.output_dir))
