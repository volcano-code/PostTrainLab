"""Exercise the real pinned starting model and Docker on four fixed TRAIN prompts only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttrainlab.code_eval import _write_json
from posttrainlab.phase32 import build_plan
from posttrainlab.provenance import file_sha256
from posttrainlab.repair import _run_repair, _train_probe, compare_repair_run
from posttrainlab.repair_data import load_repair_bundle, prepare_repair_bundle
from posttrainlab.repair_policy import load_repair_policy
from posttrainlab.rl_data import prepare_rl_tasks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    plan = build_plan(root)
    if file_sha256(args.admission) != plan["inputs_sha256"]["evidence/mbpp-admission-2026-12-03.json"]:
        raise ValueError("the fixed admission is required")
    out = args.output_dir
    out.mkdir(mode=0o700, exist_ok=False, parents=True)
    prepare_rl_tasks(args.admission, root / "configs/mbpp_code_eval_v1.json", out / "source")
    prepare_repair_bundle(out / "source/rl_manifest.json", root / "configs/mbpp_repair_v1.json", out / "bundle")
    manifest = out / "bundle/repair_manifest.json"
    tasks, _ = _train_probe(*load_repair_bundle(manifest, include_private=True))
    config = json.loads((root / "configs/qwen35_2b_repair_generation.json").read_text())
    config.update(runtime={"device": "cpu", "dtype": "float32"})
    _write_json(out / "config.json", config)
    selection = {"study_id": plan["study_id"], "selection": "phase32-train-v1",
                 "task_ids": [t["task_id"] for t in tasks], "population": 119, "split": "train"}
    _write_json(out / "selection.json", selection)
    print(json.dumps(selection), flush=True)
    policy = load_repair_policy(out / "config.json")
    try:
        report = _run_repair(manifest, out / "probe", policy, fixture=False, paired=True, train_probe=True)
    finally:
        policy.close()
    if not report["ok"]:
        raise RuntimeError("incomplete diagnostic, inspect probe/paired_run.json")
    audited = compare_repair_run(out / "probe/paired_run.json")
    if audited["task_ids"] != selection["task_ids"] or audited["model_quality_evaluated"]:
        raise ValueError("unexpected selection or scope")
    _write_json(out / "summary.json", audited["summary"])
    print(json.dumps(audited["summary"]["physical_cost"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
