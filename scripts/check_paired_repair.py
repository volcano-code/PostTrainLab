"""Check a known contrast with real Docker, and optionally a real tiny policy.

No reference program is ever attributed to a trained model. The fixture is
separate from the admitted corpus and from the production paired CLI.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from check_code_repair import ScriptedRepairPolicy
from posttrainlab.code_eval import _write_json
from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair import compare_repair_run, initial_messages, run_fixture_repair
from posttrainlab.repair_data import load_repair_bundle, prepare_repair_bundle
from posttrainlab.rl_data import prepare_fixture_rl_tasks


class ContrastPolicy(ScriptedRepairPolicy):
    """Scripted contrast: only the detailed failure message triggers a fix."""
    def generate(self, messages, **kwargs):
        if len(messages) > 2 and '"status": "assertion_failed"' not in messages[-1]["content"]:
            return super().generate(messages[:2], **kwargs)
        return super().generate(messages, **kwargs)


def check(path: Path, directory: Path, policy) -> dict:
    result = run_fixture_repair(path, directory, policy, paired=True)
    if not result["ok"]:
        raise RuntimeError(f"paired fixture failed: {result['errors']}")
    run = compare_repair_run(directory / "paired_run.json", allow_fixture=True)
    if run["model_quality_evaluated"] or run["summary"]["model_quality_comparison"]:
        raise RuntimeError("fixture cannot claim model quality")
    return run["summary"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tiny", action="store_true", help="requires the locked CPU training dependencies")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    good = "def add_one(x):\n    return x + 1"
    wrong = "def add_one(x):\n    return x"
    tasks = [{"task_id": "fixture:" + suffix, "description": f"Return x + 1 ({suffix}).",
              "reference": good, "test_list": ["assert add_one(1) == 2", "assert add_one(94247) == 94248"]}
             for suffix in ("retry", "first_pass", "public_only")]
    prepare_fixture_rl_tasks(output / "source", tasks,
                             protocol=json.loads(Path("configs/mbpp_code_eval_v1.json").read_text()))
    source = output / "source/rl_manifest.json"
    prepare_repair_bundle(source, Path("configs/mbpp_repair_v1.json"), output / "bundle", allow_fixture=True)
    path = output / "bundle/repair_manifest.json"
    _, public, _ = load_repair_bundle(path, allow_fixture=True)
    programs = {"fixture:retry": [wrong, good], "fixture:first_pass": [good],
                "fixture:public_only": ["def add_one(x):\n    return 2"]}
    policy = ContrastPolicy({canonical_sha256(initial_messages(task)): programs[task["task_id"]]
                             for task in public}, "scripted_failure_contrast")
    summary = check(path, output / "docker", policy)
    physical = summary["physical_cost"]
    # Retry: 1 shared + 2 generic + 1 detailed; two other tasks each end on turn one.
    if (summary["task_count"], summary["first_public_failures"], summary["right_wins"],
            summary["both_pass"], summary["both_fail"], summary["left"]["recovered"],
            summary["right"]["recovered"], physical["public_tool_calls"],
            physical["final_grader_calls"], physical["model_generate_calls"]) != (3, 1, 1, 1, 1, 0, 1, 6, 4, 0):
        raise RuntimeError("incorrect public, terminal or shared-prefix accounting")
    if "94247" in (output / "docker/public_traces.jsonl").read_text():
        raise RuntimeError("private fixture assertion leaked into public trace")
    report = {"ok": True, "evidence_level": "software_fixture", "model_quality_evaluated": False,
              "training_executed": False, "docker_scripted": summary}
    if args.tiny:
        from smoke_repair_policy import build_fixture_policy
        model, _ = build_fixture_policy(output / "tiny_model", max_new_tokens=8)
        try:
            protocol = json.loads(Path("configs/mbpp_repair_v1.json").read_text())
            protocol.update(max_turns=2, max_public_tool_calls=2, max_generated_tokens=16,
                            max_new_tokens_per_turn=8)
            _write_json(output / "tiny.json", protocol)
            prepare_repair_bundle(source, output / "tiny.json", output / "tiny_bundle", allow_fixture=True)
            tiny = check(output / "tiny_bundle/repair_manifest.json", output / "tiny", model)
            if (tiny["physical_cost"]["model_generate_calls"] != 9 or
                    tiny["physical_cost"]["generated_tokens"] <= 0 or
                    any(tiny[k]["feedback_consuming_episodes"] != 3 for k in ("left", "right"))):
                raise RuntimeError("the tiny policy did not exercise both feedback paths")
            report["tiny_model"] = tiny
        finally:
            model.close()
    _write_json(output / "report.json", report)
    print(json.dumps({"ok": True, "docker": physical, "tiny_model": args.tiny}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
