"""Replay the first selected item through standard cached generation for all four prompts."""

from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path.cwd()
    sys.path[:0] = [str(root), str(root / "src")]
from posttrainlab.code_eval import _jsonl, _write_json
from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair_cpu_probe import load_cpu_probe
from posttrainlab.structure_feedback import prompts
from posttrainlab.training_run import _read, _input_changes
from scripts.collect_public_diagnostics import require, arguments, source
from scripts.probe_repeated_repair import decode


def control(args):
    run, failures, _, _, tracked = source(args.run, args.config, args.admission)
    path = args.trial
    plan = _read(path / "plan.json")
    obs = next(
        row
        for row in _jsonl(path / "observations.jsonl", plan["observations_sha256"])[0]
        if row["eligible"]
    )
    ep = next(ep for ep, _ in failures if ep["task_id"] == obs["task_id"])
    require(ep["task_id"] == plan["task_ids"][0], "anchor changed")
    cpu = load_cpu_probe(args.config, run["policy_identity"])
    actions = {}
    try:
        require(
            cpu.identity == plan["identity"] and cpu.probe_sha256() == plan["last_logits_sha256"],
            "runtime drift",
        )
        for arm, messages in prompts(ep, obs["structure"]).items():
            require(canonical_sha256(messages) == obs["prompt_hashes"][arm], "input drift")
            act = cpu.generate(messages, max_new_tokens=512, max_prompt_tokens=4096)
            decode(act, cpu.identity, 4096, messages, cpu._tokenizer)
            actions[arm] = act
            print(arm, len(act["completion_token_ids"]), flush=True)
        post = cpu.verify_unchanged()
    finally:
        cpu.close()
    require(not _input_changes(tracked), "source drift")
    row = _jsonl(path / "generations.jsonl")[0][0]
    matches = {
        a: act["completion_token_ids"] == row[a]["completion_token_ids"]
        for a, act in actions.items()
    }
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write_json(
        args.output_dir / "anchor.json",
        dict(task_id=ep["task_id"], actions=actions, matches=matches, postflight=post),
    )
    print(matches)


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--trial", type=Path, required=True)
    control(parser.parse_args())
