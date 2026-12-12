"""Repeat judging of every fifth draw with the frozen Docker worker."""

from pathlib import Path
import argparse
import sys

if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo), str(repo / "src")]

from posttrainlab.code_eval import _jsonl, _write_json
from posttrainlab.rewards import VerifiedCodeReward
from posttrainlab.training_run import _read
from scripts.check_phase36_precision import require
from scripts.sample_phase37 import source


def replay(previous, root):
    m, _, _, bundle, tasks = source(previous)
    extra = root / "extra"
    policy = _read(extra / "policy.json")
    rows = _jsonl(extra / "candidates.jsonl")[0]
    output = root / "rejudge"
    output.mkdir(mode=0o700)
    judge = VerifiedCodeReward(bundle, output / "rewards.jsonl", policy_identity=policy)
    setup = judge.preflight()
    require(
        setup["ok"]
        and all(
            setup[k] == m["reward_summary"]["sandbox_preflight"][k]
            for k in ("worker_sha256", "image_id", "limits", "implementation_sha256")
        ),
        "changed worker",
    )
    changes = 0
    for row, task in zip(rows, tasks, strict=True):
        require(
            row["task_id"] == task["task_id"] and row["split"] == "train",
            "not an admitted TRAIN draw",
        )
        reward = judge(
            prompts=[task["prompt"]],
            completions=[row["completion"]],
            task_id=[task["task_id"]],
            completion_ids=[row["completion_input_ids"]],
        )
        changes += int(row["reward"] != reward[0])
    session = judge.finish()
    require(session["ok"] and not session["backend_injected"], "sandbox error")
    _write_json(output / "session.json", session)
    print(len(rows), changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    replay(args.previous, args.root)
