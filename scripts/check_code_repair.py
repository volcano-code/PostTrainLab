#!/usr/bin/env python3
"""Actual Docker repair acceptance plus real tiny-model and supervision checks.

Scripted/reference policies are explicit software fixtures. All admitted train
references are exercised, but none of their results are model quality scores.
Random-model output is not replaced if it fails Python parsing.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from posttrainlab.code_eval import _jsonl, _write_json, prepare_eval_bundle
from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair import initial_messages, load_repair_run, run_fixture_repair
from posttrainlab.repair_data import load_repair_bundle, prepare_repair_bundle
from posttrainlab.repair_sft import export_repair_sft, prepare_repair_sft_rows
from posttrainlab.rl_data import prepare_fixture_rl_tasks, prepare_rl_tasks
from posttrainlab.training_run import _admitted_splits, _input_changes, _read_hashed


class ScriptedRepairPolicy:
    """An explicit immutable fixture, with no invented model tokens or logprobs."""

    def __init__(self, programs_by_initial_context: dict[str, list[str]], name: str):
        self._programs = copy.deepcopy(programs_by_initial_context)
        self._digest = canonical_sha256(self._programs)
        identity = {"kind": "scripted_fixture", "fixture": True, "evidence_level": "software_fixture",
                    "token_accounting": "unavailable", "name": name, "programs_sha256": self._digest,
                    "model_quality_evaluated": False, "rl_training_ready": False}
        identity["policy_sha256"] = canonical_sha256(identity)
        self.identity = identity
        self.public_contexts = []

    def generate(self, messages, *, max_new_tokens, max_prompt_tokens):
        programs = self._programs[canonical_sha256(messages[:2])]
        index = (len(messages) - 2) // 2
        self.public_contexts.append(copy.deepcopy(messages))
        return {"completion": programs[min(index, len(programs) - 1)], "prompt_token_ids": None,
                "completion_token_ids": None, "prompt_tokens": None, "completion_tokens": None,
                "finish_reason": "scripted", "model_generate_calls": 0, "generation_seconds": 0.0,
                "behavior_logprobs": None, "rl_training_ready": False}

    def verify_unchanged(self):
        return {"ok": canonical_sha256(self._programs) == self._digest,
                "policy_sha256": self.identity["policy_sha256"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--eval-protocol", type=Path, default=Path("configs/mbpp_code_eval_v1.json"))
    parser.add_argument("--repair-protocol", type=Path, default=Path("configs/mbpp_repair_v1.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    from posttrainlab.cli import code_checkout

    revision, dirty = code_checkout()
    if dirty:
        raise ValueError("cloud repair acceptance requires a clean committed checkout")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "kind": "code_repair_acceptance", "ok": False,
              "code_revision": revision, "fixture": True, "evidence_level": "software_fixture",
              "model_quality_evaluated": False, "optimizer_training_executed": False,
              "online_rl_training_executed": False, "rl_training_ready": False,
              "reference_execution_split": "train", "checks": [], "errors": []}

    def verify(name, passed, **details):
        report["checks"].append({"name": name, "passed": bool(passed), **details})
        print(f"{name}: {'PASS' if passed else 'FAIL'}", flush=True)
        if not passed:
            raise RuntimeError(f"repair acceptance failed: {name}")

    try:
        admission, admission_hash = _read_hashed(args.admission.resolve())
        train = _admitted_splits(admission, args.admission.resolve().parent)["train"]
        rows, train_hash = _jsonl(train["path"], train["sha256"])
        tracked = {args.admission.resolve(): admission_hash, train["path"]: train_hash}
        references = {row["id"]: row["answer"] for row in rows}
        eval_protocol, _ = _read_hashed(args.eval_protocol)
        protocol, _ = _read_hashed(args.repair_protocol)
        prepare_rl_tasks(args.admission, args.eval_protocol, output / "source_train")
        prepare_repair_bundle(output / "source_train/rl_manifest.json", args.repair_protocol, output / "train_bundle")
        train_path = output / "train_bundle/repair_manifest.json"
        train_bundle, tasks, _ = load_repair_bundle(train_path)
        partitions = {"train": {"tasks": len(tasks), **train_bundle["partition"]}}
        for split in ("dev", "test"):
            prepare_eval_bundle(args.admission, args.eval_protocol, output / f"source_{split}", split=split)
            bundle = prepare_repair_bundle(output / f"source_{split}/bundle_manifest.json", args.repair_protocol,
                                           output / f"{split}_bundle")
            partitions[split] = {"tasks": bundle["task_count"], **bundle["partition"]}
        verify("all_splits_preserved_without_task_selection", [partitions[k]["tasks"] for k in ("train", "dev", "test")]
               == [119, 42, 257], partitions=partitions)
        verify("reference_task_set_equals_entire_train_bundle", list(references) == train_bundle["task_ids"])
        scripted = ScriptedRepairPolicy({canonical_sha256(initial_messages(task)): [
            "raise ValueError('intentional first-round reference fixture failure')", references[task["task_id"]]
        ] for task in tasks}, "entire_train_reference_repair")
        result = run_fixture_repair(train_path, output / "train_reference_run", scripted)
        verify("all_train_references_repair_in_real_docker", result["ok"] and result["summary"]["successful_episodes"] == 119,
               summary=result["summary"], model_quality_evaluated=False)
        _, train_episodes = load_repair_run(output / "train_reference_run/repair_run.json", allow_fixture=True)
        verify("train_reference_two_turns_and_terminal_grade_once", all(
            len(x["turns"]) == 2 and x["turns"][0]["public_result"]["status"] == "runtime_error"
            and x["turns"][0]["feedback_consumed"] is True and x["budget"]["used"]["final_grader_calls"] == 1
            for x in train_episodes))
        export = export_repair_sft(output / "train_reference_run/repair_run.json", output / "train_reference_export", allow_fixture=True)
        report["reference_export"] = export
        verify("full_reference_export_keeps_one_target_per_episode", export["ok"])

        good = "def add_one(x):\n    return x + 1"
        wrong = "def add_one(x):\n    return x"
        public_only = "def add_one(x):\n    return 2"
        canary = "94247"
        prepare_fixture_rl_tasks(output / "fixture_source", [{
            "task_id": "fixture:repair_add", "description": "Return the input integer plus one.",
            "reference": good, "test_list": ["assert add_one(1) == 2", "assert add_one(94247) == 94248"],
        }], protocol=eval_protocol)
        fixture_source = output / "fixture_source/rl_manifest.json"
        prepare_repair_bundle(fixture_source, args.repair_protocol, output / "fixture_bundle", allow_fixture=True)
        fixture_path = output / "fixture_bundle/repair_manifest.json"
        _, fixture_tasks, _ = load_repair_bundle(fixture_path, allow_fixture=True)
        key = canonical_sha256(initial_messages(fixture_tasks[0]))

        def scenario(name, programs, *, custom_protocol=None):
            bundle_path = fixture_path
            if custom_protocol is not None:
                path = output / f"{name}_protocol.json"
                _write_json(path, custom_protocol)
                prepare_repair_bundle(fixture_source, path, output / f"{name}_bundle", allow_fixture=True)
                bundle_path = output / f"{name}_bundle/repair_manifest.json"
            policy = ScriptedRepairPolicy({key: programs}, name)
            result = run_fixture_repair(bundle_path, output / name, policy)
            verify(name + "_valid_execution", result["ok"])
            _, episodes = load_repair_run(output / name / "repair_run.json", allow_fixture=True)
            verify(name + "_no_terminal_test_in_policy_or_public_trace", canary not in json.dumps(policy.public_contexts)
                   and canary not in (output / name / "public_traces.jsonl").read_text())
            return result, episodes[0]

        _, repaired = scenario("failed_then_repaired", [wrong, good])
        verify("failed_then_repaired_exact_sequence", repaired["success"] is True
               and [x["public_result"]["status"] for x in repaired["turns"]] == ["assertion_failed", "passed"])
        _, overfit = scenario("public_overfit", [public_only, good])
        verify("public_pass_is_not_final_success", overfit["terminated"] and not overfit["success"]
               and len(overfit["turns"]) == 1 and overfit["terminal_reward"] == 0.0)
        _, exhausted = scenario("tool_budget", [wrong, good], custom_protocol={**protocol, "max_public_tool_calls": 1})
        verify("budget_has_no_extra_public_execution", exhausted["truncated"] and exhausted["terminal_reward"] is None
               and exhausted["budget"]["used"]["public_tool_calls"] == 1
               and exhausted["budget"]["used"]["final_grader_calls"] == 1 and len(exhausted["turns"]) == 1)
        _, parsed = scenario("invalid_then_repaired", ["this is not Python!", good])
        verify("invalid_source_repair_accounts_actual_executions", parsed["success"]
               and parsed["budget"]["used"]["generation_turns"] == 2
               and parsed["budget"]["used"]["public_tool_calls"] == 1)
        _, timed = scenario("candidate_timeout_then_repair", ["while True:\n    pass", good])
        verify("candidate_timeout_is_public_feedback", timed["success"]
               and timed["turns"][0]["public_result"]["status"] == "timeout")

        from smoke_repair_policy import build_fixture_policy
        policy, _ = build_fixture_policy(output / "tiny_model", max_new_tokens=8)
        tiny_protocol = {**protocol, "max_turns": 2, "max_public_tool_calls": 2,
                         "max_new_tokens_per_turn": 8, "max_generated_tokens": 16}
        _write_json(output / "tiny_protocol.json", tiny_protocol)
        prepare_repair_bundle(fixture_source, output / "tiny_protocol.json", output / "tiny_bundle", allow_fixture=True)
        tiny = run_fixture_repair(output / "tiny_bundle/repair_manifest.json", output / "tiny_run", policy)
        verify("real_tiny_policy_consumes_controller_feedback", tiny["ok"] and tiny["summary"]["model_generate_calls"] == 2)
        _, generated = load_repair_run(output / "tiny_run/repair_run.json", allow_fixture=True)
        turns = generated[0]["turns"]
        verify("raw_model_tokens_and_expanded_context_retained", turns[0]["feedback_consumed"]
               and turns[1]["action"]["prompt_tokens"] > turns[0]["action"]["prompt_tokens"]
               and generated[0]["budget"]["used"]["generated_tokens"] == sum(x["action"]["completion_tokens"] for x in turns))
        report["tiny_model_execution"] = {"model_generate_calls": tiny["summary"]["model_generate_calls"],
            "prompt_tokens": [x["action"]["prompt_tokens"] for x in turns],
            "completion_tokens": [x["action"]["completion_tokens"] for x in turns],
            "public_statuses": [x["public_result"]["status"] for x in turns],
            "docker_public_calls": tiny["summary"]["public_tool_calls"],
            "feedback_origin": "controller: static invalid_source or actual Docker status as recorded",
            "model_quality_evaluated": False}

        exported = export_repair_sft(output / "failed_then_repaired/repair_run.json", output / "fixture_export", allow_fixture=True)
        verify("successful_final_target_export", exported["ok"])
        examples, _ = _jsonl(output / "fixture_export/repair_sft_examples.jsonl")
        prepared, masking = prepare_repair_sft_rows(examples, policy._tokenizer, 4096)
        import torch
        import torch.nn.functional as F
        tensors = {k: torch.tensor([v], dtype=torch.long) for k, v in prepared[0].items()}
        with torch.inference_mode():
            prediction = policy._model(**tensors, use_cache=False)
            independent = F.cross_entropy(prediction.logits[:, :-1].float().reshape(-1, prediction.logits.shape[-1]),
                                          tensors["labels"][:, 1:].reshape(-1), ignore_index=-100)
        loss_error = abs(float(prediction.loss) - float(independent))
        verify("real_model_final_assistant_loss_matches_masked_cross_entropy",
               torch.isfinite(prediction.loss).item() and loss_error < 1e-5 and masking["token_supervision_verified"],
               actual_loss=float(prediction.loss), independent_loss=float(independent), absolute_error=loss_error)
        masking.update(actual_model_loss=float(prediction.loss), independently_recomputed_loss=float(independent),
                       loss_absolute_error=loss_error, optimizer_step_executed=False)
        _write_json(output / "supervision_check.json", masking)
        verify("model_and_inputs_remain_unchanged", policy.verify_unchanged()["ok"] and not _input_changes(tracked))
        policy.close()
        report["ok"] = all(x["passed"] for x in report["checks"])
    except Exception as exc:
        report["errors"] = [f"{type(exc).__name__}: {exc}"]
        raise
    finally:
        _write_json(output / "repair_check.json", report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
