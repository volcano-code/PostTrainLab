"""Verify train-only rewards with real Docker and the entire train reference set.

No model is trained or measured here. Correct/incorrect/exit/timeout programs
and admitted reference answers are software checks. Candidate Python executes
only through the same DockerSandbox used by real training rewards.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from posttrainlab.cli import code_checkout
    from posttrainlab.code_eval import _jsonl
    from posttrainlab.provenance import canonical_sha256, file_sha256
    from posttrainlab.rewards import RewardInfrastructureError, VerifiedCodeReward
    from posttrainlab.rl_data import load_rl_bundle, prepare_fixture_rl_tasks, prepare_rl_tasks
    from posttrainlab.sandbox import DockerSandbox
    from posttrainlab.training_run import _admitted_splits, _input_changes, _read_hashed

    revision, dirty = code_checkout()
    if dirty:
        raise ValueError("reward verification requires a clean committed source checkout")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "kind": "rl_reward_check", "ok": False,
              "fixture": True, "evidence_level": "software_fixture", "model_quality_evaluated": False,
              "model_execution_verified": False, "training_executed": False,
              "train_only": True, "dev_content_consumed": False, "test_content_consumed": False,
              "code_revision": revision, "checks": [], "errors": []}
    sessions = []
    tracked = {}

    def verify(name, passed, **details):
        report["checks"].append({"name": name, "passed": bool(passed), **details})
        if not passed:
            raise RuntimeError(f"reward check failed: {name}")

    def new_reward(bundle, name, *, sandbox=None):
        reward = VerifiedCodeReward(bundle, output / name / "reward_ledger.jsonl",
                                    policy_identity={"kind": "software_fixture", "code_revision": revision,
                                                     "reference_or_scripted_completion": True},
                                    sandbox=sandbox, allow_fixture=True, evidence_level="software_fixture")
        sessions.append(reward)
        return reward

    try:
        configuration, protocol_hash = _read_hashed(args.protocol.resolve())
        admission, admission_hash = _read_hashed(args.admission.resolve())
        trained = _admitted_splits(admission, args.admission.resolve().parent)["train"]
        tracked.update({args.protocol.resolve(): protocol_hash, args.admission.resolve(): admission_hash,
                        trained["path"]: trained["sha256"]})
        bundle = prepare_rl_tasks(args.admission, args.protocol, output / "bundle")
        verify("complete_admitted_train_bundle", bundle.get("ok") is True, errors=bundle.get("errors", []))
        bundle_path = output / "bundle" / "rl_manifest.json"
        bundle, tasks, _ = load_rl_bundle(bundle_path)
        report.update(bundle_id=bundle["bundle_id"], task_count=len(tasks),
                      unconsumed_splits=bundle["unconsumed_splits"])
        rows, source_hash = _jsonl(trained["path"], bundle["source_split_sha256"])
        references = {row["id"]: row["answer"] for row in rows}
        verify("complete_reference_task_set", set(references) == set(bundle["task_ids"])
               and len(rows) == len(tasks) == admission["split_counts"]["train"], train_sha256=source_hash)

        fixture_tasks = [{"task_id": "fixture:sum", "description": "Return the sum of two integers.",
                          "reference": "def sum(a, b):\n    return a + b\n",
                          "test_list": ["assert sum(2, 3) == 5", "assert sum(-2, 1) == -1"],
                          "test_imports": []}]
        fixture = prepare_fixture_rl_tasks(output / "fixture_bundle", fixture_tasks, protocol=configuration)
        fixture_path = output / "fixture_bundle" / "rl_manifest.json"
        _, fixture_public, _ = load_rl_bundle(fixture_path, allow_fixture=True)
        task = fixture_public[0]
        reward = new_reward(fixture_path, "actual_docker_cases")
        ready = reward.preflight()
        report["sandbox_preflight"] = ready
        cases = [
            ("correct_and_frozen_builtin_name", "def sum(a,b): return a+b", 1.0, "passed"),
            ("wrong_answer", "def sum(a,b): return 0", 0.0, "assertion_failed"),
            ("candidate_exit_zero", "import os\nos._exit(0)\ndef sum(a,b): return a+b", 0.0, "runtime_error"),
            ("candidate_runtime_error", "raise RuntimeError('scripted failure')", 0.0, "runtime_error"),
            ("candidate_timeout", "def sum(a,b):\n    while True: pass", 0.0, "timeout"),
            ("candidate_syntax_error", "def sum(:", 0.0, "syntax_error"),
        ]
        for name, completion, expected, expected_status in cases:
            values = reward(prompts=[task["prompt"]], completions=[completion], task_id=[task["task_id"]])
            result = reward.last_batch_records[-1]
            verify(name, values == [expected] and result["status"] == expected_status,
                   reward=values[0], status=result["status"],
                   actual_docker_execution=result["candidate_executed"],
                   verified_tests_passed=result["verified_tests_passed"],
                   verified_tests_total=result["verified_tests_total"],
                   cleanup_confirmed=result["cleanup_confirmed"])
        report["scripted_rewards"] = reward.finish()

        # This failure uses the real Docker preflight with a pinned absent image,
        # not a successful mock, and cannot pull or execute any candidate.
        absent = copy.deepcopy(configuration)
        absent["sandbox"]["image"] = "python@sha256:" + "0" * 64
        prepare_fixture_rl_tasks(output / "absent_image_bundle", fixture_tasks, protocol=absent)
        absent_reward = new_reward(output / "absent_image_bundle" / "rl_manifest.json", "absent_image")
        raised = False
        try:
            absent_reward(prompts=[task["prompt"]], completions=["def sum(a,b): return a+b"], task_id=[task["task_id"]])
        except RewardInfrastructureError:
            raised = True
        verify("real_docker_missing_image_aborts", raised and absent_reward.counters["rollouts"] == 0,
               actual_docker_preflight=True, candidate_executed=False, reward_returned=False)
        report["absent_image_failure"] = absent_reward.finish()

        # Deliberately invalidate a real Docker outcome to check the optimizer
        # boundary. The fault is injected and explicitly labelled as such.
        class InvalidatedDockerOutcome:
            def __init__(self, fault):
                self.backend = DockerSandbox(configuration["sandbox"])
                self.fault = fault
                self.validated_real_execution = False

            def preflight(self):
                return self.backend.preflight()

            def run(self, code, tests, imports, *, candidate_names=None):
                result = self.backend.run(code, tests, imports, candidate_names=candidate_names)
                if not result["ok"] or not result["success"]:
                    return result
                self.validated_real_execution = result.get("candidate_executed") is True and result.get("cleanup_confirmed") is True
                if self.fault == "cleanup":
                    result["cleanup_confirmed"] = False
                else:
                    result.update(ok=False, status="unsupported_verifier", success=False)
                return result

        for fault in ("cleanup", "unsupported_verifier"):
            fault_backend = InvalidatedDockerOutcome(fault)
            broken = new_reward(fixture_path, f"injected_{fault}", sandbox=fault_backend)
            raised = False
            try:
                broken(prompts=[task["prompt"]], completions=["def sum(a,b): return a+b"], task_id=[task["task_id"]])
            except RewardInfrastructureError:
                raised = True
            verify(f"injected_{fault}_aborts", raised and not broken.last_batch_rewards and fault_backend.validated_real_execution,
                   actual_docker_execution=fault_backend.validated_real_execution, injected_fault=True, reward_returned=False)
            report[f"injected_{fault}"] = broken.finish()

        # Entire original TRAIN denominator, never cherry-picked passing tasks.
        reference_reward = new_reward(bundle_path, "full_train_references")
        values = reference_reward(prompts=[item["prompt"] for item in tasks],
                                  completions=[references[item["task_id"]] for item in tasks],
                                  task_id=[item["task_id"] for item in tasks])
        report["reference_failures"] = [{"task_id": row["task_id"], "status": row["status"]}
                                         for row in reference_reward.last_batch_records if row["reward"] != 1.0]
        report["reference_rewards"] = reference_reward.finish()
        verify("entire_train_reference_corpus_passes", len(values) == len(tasks) and all(value == 1.0 for value in values),
               task_count=len(tasks), actual_docker_execution=True, evidence_level="reference_code_software_check",
               verified_tests_passed=report["reference_rewards"]["verified_tests_passed"],
               verified_tests_total=report["reference_rewards"]["verified_tests_total"])
        verify("no_heldout_content_consumed", bundle["dev_content_consumed"] is False and bundle["test_content_consumed"] is False)
        if _input_changes(tracked):
            raise RuntimeError("train reference/protocol/admission inputs changed during the check")
        report["ok"] = True
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        summaries = []
        for session in sessions:
            try:
                summaries.append(session.finish())
            except Exception as exc:
                report["ok"] = False
                report["errors"].append(f"session postflight: {type(exc).__name__}: {exc}")
        report["session_ledgers"] = [entry["ledger"] for entry in summaries]
        after, dirty = code_checkout()
        if dirty or after != revision or _input_changes(tracked):
            report["ok"] = False
            report["errors"].append("source checkout or consumed inputs changed during reward verification")
        report["manifest_id"] = canonical_sha256(report)
        with (output / "reward_check.json").open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
