#!/usr/bin/env python3
"""Independently audit the archived Phase 3.0 CPU repair acceptance evidence.

Uses only the standard library. It imports no PostTrainLab production module,
executes no candidate code, and does not load model weights or a tokenizer.
The supervision section checks archived counters and cross-entropy reports;
the original pretokenized labels are not present and are not reconstructed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import warnings
from collections import Counter
from pathlib import Path


SYSTEM = (
    "Solve the Python task by returning one complete Python program, either raw Python "
    "or one Python code fence, with no explanation. Each revision replaces the entire "
    "previous program. The controller executes the public assertions and may provide "
    "public status/count feedback for a further revision. Passing public assertions "
    "ends interaction. Final grading is performed once afterwards and is not feedback."
)
RUNS = {
    "train_reference_run": ("train_bundle", 119),
    "failed_then_repaired": ("fixture_bundle", 1),
    "public_overfit": ("fixture_bundle", 1),
    "tool_budget": ("tool_budget_bundle", 1),
    "invalid_then_repaired": ("fixture_bundle", 1),
    "candidate_timeout_then_repair": ("fixture_bundle", 1),
    "tiny_run": ("tiny_bundle", 1),
}
PUBLIC_STATUSES = {"passed", "assertion_failed", "runtime_error", "timeout", "output_limit"}
FALSE_EVIDENCE = ("model_quality_evaluated", "rl_training_ready", "behavior_logprobs_available")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def self_hash(value, field):
    require(isinstance(value, dict), "hashed record must be an object")
    require(value.get(field) == canonical({k: v for k, v in value.items() if k != field}),
            "record self-hash differs: " + field)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def close(left, right):
    return finite(left) and finite(right) and math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON object key")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError("non-finite JSON constant")


def parse(payload):
    return json.loads(payload, object_pairs_hook=unique_object, parse_constant=reject_constant)


def initial(task):
    imports = "\n".join(task["public_imports"]) or "(none)"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content":
            task["prompt"] + "\n\nPublic test imports:\n" + imports
            + "\n\nPublic assertions:\n" + "\n".join(task["public_tests"])}]


def feedback(result):
    value = {key: result[key] for key in ("status", "tests_passed", "tests_total")}
    value["first_failing_public_assertion"] = result["tests_passed"] + 1 if result["status"] == "assertion_failed" else None
    return "Public execution feedback (only the shown assertions):\n" + json.dumps(value, sort_keys=True)


def candidate_text(completion):
    require(isinstance(completion, str) and len(completion.encode("utf-8")) <= 131072,
            "completion is not bounded text")
    code = completion.strip()
    if code.startswith("```"):
        match = re.fullmatch(r"```(?:python|py)?[ \t]*\r?\n([\s\S]*?)\r?\n```", code)
        if not match or "```" in match.group(1):
            return None
        code = match.group(1)
    if not code.strip():
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(code)  # Syntax only. Never compile/exec the candidate.
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None
    return code


class Audit:
    def __init__(self, root):
        self.root = root.resolve()
        self.files = {}
        self.bundles = {}
        self.runs = {}
        self.report = {
            "schema_version": 1, "kind": "phase30_independent_artifact_audit", "ok": False,
            "artifact_root": str(self.root), "fixture": True, "evidence_level": "software_fixture",
            "production_modules_imported": False, "candidate_code_executed": False,
            "model_quality_evaluated": False, "optimizer_training_executed": False,
            "online_rl_training_executed": False, "rl_training_ready": False,
            "model_loss_recomputed_by_this_audit": False, "raw_labels_reconstructed": False,
            "checks": [], "metrics": {}, "errors": [],
            "boundaries": [
                "Checks archived execution evidence and its arithmetic; does not rerun Docker, generation, or training.",
                "Recomputes the difference between stored model loss and stored independent cross-entropy; no raw label tensor is archived.",
                "Checks public-context reconstruction and archived token counts; does not independently decode raw model tokens.",
                "Reference/scripted/tiny random-model results are software acceptance, not pretrained-model quality or an RL improvement.",
                "Controller-held-out assertions originate in historically public MBPP tests; this is a derived repair protocol.",
            ],
        }

    def payload(self, relative):
        relative = str(relative)
        path = self.root / relative
        require(not Path(relative).is_absolute() and ".." not in Path(relative).parts,
                "artifact path must be relative and contained")
        require(path.resolve().is_relative_to(self.root), "artifact path escapes root")
        cursor = self.root
        for component in Path(relative).parts:
            cursor /= component
            require(not cursor.is_symlink(), "artifact path contains a symlink")
        require(path.is_file(), "required artifact is absent: " + relative)
        require(path.stat().st_size <= 64 * 1024 * 1024, "JSON artifact exceeds audit size limit")
        raw = path.read_bytes()
        entry = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        require(relative not in self.files or self.files[relative] == entry, "artifact changed during audit")
        self.files[relative] = entry
        return raw

    def object(self, relative):
        result = parse(self.payload(relative))
        require(isinstance(result, dict), "JSON artifact must be an object")
        return result

    def rows(self, relative, info=None):
        raw = self.payload(relative)
        records = [parse(line) for line in raw.split(b"\n") if line]
        require(all(isinstance(row, dict) for row in records), "JSONL rows must be objects")
        if info is not None:
            require(info.get("sha256") == hashlib.sha256(raw).hexdigest()
                    and integer(info.get("records")) and info["records"] == len(records),
                    "declared JSONL hash or record count differs: " + str(relative))
        return records

    def stage(self, name, function):
        try:
            result = function()
        except Exception as exc:
            # No source program, prompt, exception from a grader, or private test is printed.
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            self.report["checks"].append({"name": name, "passed": False, "error": reason})
            self.report["errors"].append(name + ": " + reason)
            raise
        self.report["checks"].append({"name": name, "passed": True})
        return result

    def acceptance(self):
        data = self.object("repair_check.json")
        require(data.get("ok") is True and data.get("kind") == "code_repair_acceptance"
                and data.get("fixture") is True and data.get("evidence_level") == "software_fixture"
                and data.get("errors") == [] and data.get("reference_execution_split") == "train",
                "acceptance report is not successful software evidence")
        for key in ("model_quality_evaluated", "optimizer_training_executed", "online_rl_training_executed", "rl_training_ready"):
            require(data.get(key) is False, "acceptance report crosses its evidence boundary")
        require(isinstance(data.get("code_revision"), str) and re.fullmatch(r"[0-9a-f]{40}", data["code_revision"]),
                "acceptance source commit is not immutable")
        checks = data.get("checks")
        require(isinstance(checks, list) and checks and all(x.get("passed") is True for x in checks),
                "acceptance contains failed or missing checks")
        self.acceptance_checks = {x["name"]: x for x in checks}
        require(len(self.acceptance_checks) == len(checks), "duplicate acceptance check names")
        required = {
            "all_splits_preserved_without_task_selection", "reference_task_set_equals_entire_train_bundle",
            "all_train_references_repair_in_real_docker", "train_reference_two_turns_and_terminal_grade_once",
            "full_reference_export_keeps_one_target_per_episode", "failed_then_repaired_exact_sequence",
            "public_pass_is_not_final_success", "budget_has_no_extra_public_execution",
            "invalid_source_repair_accounts_actual_executions", "candidate_timeout_is_public_feedback",
            "real_tiny_policy_consumes_controller_feedback", "raw_model_tokens_and_expanded_context_retained",
            "successful_final_target_export", "real_model_final_assistant_loss_matches_masked_cross_entropy",
            "model_and_inputs_remain_unchanged",
        }
        for name in RUNS.keys() - {"train_reference_run", "tiny_run"}:
            required |= {name + "_valid_execution", name + "_no_terminal_test_in_policy_or_public_trace"}
        require(set(self.acceptance_checks) == required, "acceptance check coverage differs")
        self.report["source_commit"] = data["code_revision"]
        return data

    def bundle(self, folder, split, count):
        if folder in self.bundles:
            return self.bundles[folder]
        manifest = self.object(folder + "/repair_manifest.json")
        self_hash(manifest, "bundle_id")
        require(manifest.get("kind") == "frozen_code_repair_bundle" and manifest.get("ok") is True
                and manifest.get("split") == split and manifest.get("task_count") == count
                and manifest.get("train_only") is (split == "train")
                and manifest.get("model_quality_evaluated") is False and manifest.get("rl_training_ready") is False,
                "derived task bundle identity or split differs")
        require(manifest["protocol_sha256"] == canonical(manifest["protocol"])
                and manifest["sandbox_sha256"] == canonical(manifest["sandbox"]), "derived protocol hash differs")
        info = manifest["source_bundle"]
        source_name = info["path"]
        source = self.object(folder + "/" + source_name)
        self_hash(source, "bundle_id")
        require(self.files[folder + "/" + source_name]["sha256"] == info["sha256"]
                and source["bundle_id"] == info["bundle_id"] and source["kind"] == info["kind"]
                and source["split"] == split and source["task_count"] == count
                and source["fixture"] is manifest["fixture"], "copied source bundle identity differs")
        require(set(source["files"]) == {"public_tasks.jsonl", "verifiers.jsonl"}, "source files differ")
        source_dir = str(Path(folder) / Path(source_name).parent)
        source_public = self.rows(source_dir + "/public_tasks.jsonl", source["files"]["public_tasks.jsonl"])
        source_private = self.rows(source_dir + "/verifiers.jsonl", source["files"]["verifiers.jsonl"])
        expected_sources = {source_name: info["sha256"], **{
            str(Path(source_name).parent / name): item["sha256"] for name, item in source["files"].items()}}
        require(manifest["source_files"] == expected_sources, "copied source file inventory differs")
        require(set(manifest["files"]) == {"public_tasks.jsonl", "final_verifiers.jsonl"}, "derived files differ")
        public = self.rows(folder + "/public_tasks.jsonl", manifest["files"]["public_tasks.jsonl"])
        private = self.rows(folder + "/final_verifiers.jsonl", manifest["files"]["final_verifiers.jsonl"])
        ids = [row["task_id"] for row in source_public]
        require(len(ids) == len(set(ids)) == len(source_private) == len(public) == len(private) == count
                and ids == source["task_ids"] == manifest["task_ids"], "task coverage/order differs")
        for original, verifier, task, final in zip(source_public, source_private, public, private, strict=True):
            self_hash(original, "task_sha256")
            self_hash(task, "task_sha256")
            tests = verifier["test_list"]
            require(original["split"] == verifier["split"] == split
                    and verifier["task_id"] == original["task_id"] and len(tests) >= 2
                    and tests[0] not in tests[1:], "source task or public/final assertion separation differs")
            expected = {key: original[key] for key in ("task_id", "task_family", "split", "prompt")}
            expected.update(public_tests=tests[:1], public_imports=verifier["test_imports"], candidate_names=verifier["candidate_names"])
            expected["task_sha256"] = canonical(expected)
            require(task == expected and final == {
                "task_id": original["task_id"], "split": split, "final_tests": tests[1:],
                "final_imports": verifier["test_imports"], "candidate_names": verifier["candidate_names"],
            }, "derived assertion partition differs from complete source")
            if not manifest["fixture"]:
                match = re.fullmatch(r"mbpp:([0-9]+)", original["task_id"])
                require(match is not None, "source MBPP task ID is invalid")
                number = int(match.group(1))
                declared = "test" if 11 <= number <= 510 else "dev" if 511 <= number <= 600 else "train" if 601 <= number <= 974 else None
                require(declared == split, "source task ID crosses its official split")
        partition = {"public_test_policy": "first_assertion_v1",
                     "final_test_policy": "remaining_assertions_once_after_stop_v1",
                     "public_assertion_count": count,
                     "final_assertion_count": sum(len(row["final_tests"]) for row in private),
                     "final_duplicate_assertions": sum(len(row["final_tests"]) - len(set(row["final_tests"])) for row in private)}
        require(manifest["partition"] == partition, "partition summary differs")
        value = {"manifest": manifest, "public": public, "private": private, "source": source, "source_dir": source_dir}
        self.bundles[folder] = value
        return value

    def partitions(self):
        partitions, sets = {}, []
        for split, count in (("train", 119), ("dev", 42), ("test", 257)):
            value = self.bundle(split + "_bundle", split, count)
            source_name = "rl_manifest.json" if split == "train" else "bundle_manifest.json"
            root_source = self.object("source_" + split + "/" + source_name)
            require(root_source == value["source"], "top-level and copied source manifests differ")
            for name, info in root_source["files"].items():
                original = self.rows("source_" + split + "/" + name, info)
                require(original == self.rows(value["source_dir"] + "/" + name, info), "source snapshot rows differ")
            partitions[split] = {"tasks": count, **value["manifest"]["partition"]}
            sets.append(set(value["manifest"]["task_ids"]))
        require(not any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)), "task IDs overlap splits")
        require(self.acceptance_checks["all_splits_preserved_without_task_selection"]["partitions"] == partitions,
                "acceptance partition summary differs")
        self.report["metrics"]["partitions"] = partitions

    def execution(self, result, tests, valid_code, preflight):
        require(isinstance(result, dict) and result.get("ok") is True and result.get("tests_total") == tests,
                "candidate result is not valid execution evidence")
        require(integer(result.get("tests_passed")) and result["tests_passed"] <= tests
                and integer(result.get("candidate_calls")) and finite(result.get("wall_seconds")),
                "candidate execution counts/time are invalid")
        if not valid_code:
            expected = {"ok": True, "success": False, "status": "invalid_source", "tests_passed": 0,
                        "tests_total": tests, "candidate_calls": 0, "candidate_executed": False,
                        "execution_attempted": False, "wall_seconds": 0.0,
                        "errors": ["completion is not a single valid Python program"]}
            require(result == expected, "invalid-source record must not claim Docker execution")
            return
        require(result.get("status") in PUBLIC_STATUSES and result.get("success") is (result["status"] == "passed")
                and result.get("candidate_executed") is True and result.get("cleanup_confirmed") is True,
                "Docker candidate status, execution or cleanup differs")
        require(not result["success"] or result["tests_passed"] == tests, "successful execution has incomplete tests")
        require(result["status"] != "assertion_failed" or result["tests_passed"] < tests, "failed assertion index is out of range")
        sandbox = result.get("sandbox")
        require(isinstance(sandbox, dict), "Docker result lacks sandbox identity")
        for key in ("image", "image_id", "worker_sha256", "implementation_sha256"):
            require(sandbox.get(key) == preflight.get(key) and isinstance(sandbox.get(key), str), "Docker sandbox identity differs")

    def episode(self, item, trace, task, private, run):
        self_hash(item, "episode_sha256")
        require(item.get("ok") is True and item.get("kind") == "code_repair_episode" and item.get("errors") == [], "episode failed")
        for key in ("split", "fixture", "bundle_id", "policy_identity", "protocol_sha256"):
            require(item[key] == run[key], "episode/run identity differs")
        require(item["task_id"] == task["task_id"] and item["task_sha256"] == task["task_sha256"]
                and item["episode_id"] == canonical({"run_nonce": run["run_nonce"], "task_id": task["task_id"]}), "episode task identity differs")
        require(all(item.get(key) is False for key in FALSE_EVIDENCE), "episode makes unsupported evidence claims")
        protocol, turns = run["protocol"], item["turns"]
        measured = run["policy_identity"]["token_accounting"] == "model_token_ids"
        require(item.get("token_accounting_verified") is measured and item.get("observation_tokens_separately_measured") is False,
                "token accounting scope differs")
        require(isinstance(turns, list) and 0 < len(turns) <= protocol["max_turns"], "episode turn count differs")
        messages = initial(task)
        require(item["initial_messages"] == messages, "initial policy context is not the frozen public task")
        expected_trace = {"episode_id": item["episode_id"], "task_id": item["task_id"], "split": item["split"],
                          "initial_messages": messages.copy(), "turns": []}
        cost = dict.fromkeys(("generation_turns", "model_generate_calls", "tool_call_requests", "public_tool_calls",
                             "final_grader_calls", "public_candidate_rpc_calls", "final_candidate_rpc_calls",
                             "prompt_tokens", "generated_tokens", "observation_characters"), 0)
        cost.update(generation_seconds=0.0, public_execution_seconds=0.0, final_grading_seconds=0.0)
        statuses, code = [], None
        for index, turn in enumerate(turns):
            require(type(turn.get("turn_index")) is int and turn["turn_index"] == index
                    and turn["input_messages_sha256"] == canonical(messages)
                    and turn["feedback_consumed"] is (index < len(turns) - 1), "public history continuity differs")
            action = turn["action"]
            require(action.get("behavior_logprobs") is None and action.get("rl_training_ready", False) is False,
                    "execution action invents behavior probabilities or RL readiness")
            require(finite(action["generation_seconds"]), "generation time is invalid")
            if measured:
                require(action["model_generate_calls"] == 1 and action["finish_reason"] in {"eos", "length"}, "model generation evidence differs")
                for ids_key, count_key in (("prompt_token_ids", "prompt_tokens"), ("completion_token_ids", "completion_tokens")):
                    ids = action[ids_key]
                    require(isinstance(ids, list) and ids and all(integer(x) for x in ids)
                            and integer(action[count_key], 1) and action[count_key] == len(ids), "raw token IDs and counts differ")
                require(action["prompt_tokens"] <= protocol["max_prompt_tokens"]
                        and action["completion_tokens"] <= protocol["max_new_tokens_per_turn"], "per-turn token budget exceeded")
                cost["prompt_tokens"] += action["prompt_tokens"]
                cost["generated_tokens"] += action["completion_tokens"]
            else:
                require(action["model_generate_calls"] == 0 and action["finish_reason"] == "scripted"
                        and all(action[key] is None for key in ("prompt_token_ids", "completion_token_ids", "prompt_tokens", "completion_tokens")),
                        "scripted fixture invents token/model-call evidence")
            cost["generation_turns"] += 1
            cost["model_generate_calls"] += action["model_generate_calls"]
            cost["generation_seconds"] += action["generation_seconds"]
            messages.append({"role": "assistant", "content": action["completion"]})
            code = candidate_text(action["completion"])
            require(turn["code_sha256"] == (canonical(code) if code is not None else None), "candidate code hash differs")
            outcome = turn["public_result"]
            require(outcome is not None, "acceptance scenario contains an unexpected unexecuted public action")
            self.execution(outcome, len(task["public_tests"]), code is not None, run["sandbox_preflight"])
            require(turn["public_execution_attempted"] is (code is not None)
                    and turn["feedback_message"] == feedback(outcome), "public feedback includes altered/non-public fields")
            cost["tool_call_requests"] += 1
            cost["public_tool_calls"] += int(code is not None)
            cost["public_candidate_rpc_calls"] += outcome["candidate_calls"]
            cost["public_execution_seconds"] += outcome["wall_seconds"]
            cost["observation_characters"] += len(turn["feedback_message"])
            statuses.append(outcome["status"])
            require(not outcome["success"] or index == len(turns) - 1, "generation continued after public success")
            expected_trace["turns"].append({"turn_index": index, "input_messages_sha256": turn["input_messages_sha256"],
                                            "completion": action["completion"], "feedback_message": turn["feedback_message"],
                                            "feedback_consumed": turn["feedback_consumed"]})
            if index < len(turns) - 1:
                messages.append({"role": "user", "content": turn["feedback_message"]})
        require(trace == expected_trace, "public trace contains altered or private fields")
        self.execution(item["final_result"], len(private["final_tests"]), code is not None, run["sandbox_preflight"])
        cost["final_grader_calls"] = int(code is not None)
        cost["final_candidate_rpc_calls"] = item["final_result"]["candidate_calls"]
        cost["final_grading_seconds"] = item["final_result"]["wall_seconds"]
        terminated = statuses[-1] == "passed"
        success = terminated and item["final_result"]["success"]
        require(item["final_candidate_turn"] == len(turns) - 1 and item["terminated"] is terminated
                and item["truncated"] is (not terminated) and item["success"] is success
                and item["terminal_reward"] == (float(success) if terminated else None), "terminal grading/reward semantics differ")
        require(item["stop_reason"] == "public_passed" if terminated else item["stop_reason"] in {"max_turns", "max_public_tool_calls", "max_generated_tokens"},
                "acceptance stopping reason differs")
        if not measured:
            cost["prompt_tokens"] = cost["generated_tokens"] = None
        require(item["budget"]["limits"] == protocol, "episode budget limits differ")
        used = item["budget"]["used"]
        for key, expected in cost.items():
            require(close(used.get(key), expected) if key.endswith("_seconds") else used.get(key) == expected,
                    "recomputed episode cost differs: " + key)
        require(all(finite(used.get(key)) for key in ("interaction_seconds", "episode_seconds_including_final_grade"))
                and used["episode_seconds_including_final_grade"] >= used["interaction_seconds"], "elapsed wall-time counters are invalid")
        require(cost["public_tool_calls"] <= protocol["max_public_tool_calls"]
                and (cost["generated_tokens"] is None or cost["generated_tokens"] <= protocol["max_generated_tokens"]), "aggregate budget exceeded")
        return {"messages": messages, "cost": cost, "statuses": statuses}

    def run(self, folder, bundle_folder, count):
        run = self.object(folder + "/repair_run.json")
        self_hash(run, "run_id")
        require(run.get("kind") == "code_repair_run" and run.get("ok") is True and run.get("fixture") is True
                and run.get("evidence_level") == "software_fixture" and run.get("errors") == []
                and run.get("code_revision") == self.report["source_commit"] and run.get("code_dirty") is False
                and run.get("complete_task_coverage") is True and run.get("train_only") is True
                and run.get("private_feedback_to_policy") is False and run.get("training_executed") is False
                and all(run.get(key) is False for key in FALSE_EVIDENCE), "repair run is not complete software evidence")
        self_hash(run["policy_identity"], "policy_sha256")
        require(run["policy_identity"].get("fixture") is True and run["policy_postflight"].get("ok") is True,
                "fixture policy identity/postflight differs")
        require(run["sandbox_preflight"].get("ok") is True and run["sandbox_preflight"].get("backend") == "docker",
                "archived Docker preflight did not pass")
        frozen = self.bundle(bundle_folder, "train", count)
        snapshot = self.bundle(folder + "/bundle", "train", count)
        require(snapshot["manifest"] == frozen["manifest"] and run["bundle_manifest"] == "bundle/repair_manifest.json"
                and self.files[folder + "/bundle/repair_manifest.json"]["sha256"] == run["bundle_manifest_sha256"]
                and run["bundle_id"] == snapshot["manifest"]["bundle_id"]
                and run["protocol"] == snapshot["manifest"]["protocol"]
                and run["protocol_sha256"] == canonical(run["protocol"]), "run snapshot/protocol differs")
        require(set(run["files"]) == {"episodes.jsonl", "public_traces.jsonl"}, "run artifact set differs")
        episodes = self.rows(folder + "/episodes.jsonl", run["files"]["episodes.jsonl"])
        traces = self.rows(folder + "/public_traces.jsonl", run["files"]["public_traces.jsonl"])
        require(len(episodes) == len(traces) == run["episode_count"] == run["task_count"] == count
                and [x["task_id"] for x in episodes] == run["task_ids"] == snapshot["manifest"]["task_ids"], "run task coverage differs")
        verified = [self.episode(*items, run) for items in zip(episodes, traces, snapshot["public"], snapshot["private"], strict=True)]
        summary = {
            "successful_episodes": sum(x["success"] is True for x in episodes),
            "public_passed_episodes": sum(x["stop_reason"] == "public_passed" for x in episodes),
            "truncated_episodes": sum(x["truncated"] for x in episodes),
            "stop_reasons": dict(Counter(x["stop_reason"] for x in episodes)),
            **{key: sum(x["cost"][key] for x in verified) for key in ("model_generate_calls", "public_tool_calls", "final_grader_calls")},
        }
        require(run["summary"] == summary, "run summary differs from raw episodes")
        totals = {key: None if any(x["cost"][key] is None for x in verified) else sum(x["cost"][key] for x in verified)
                  for key in verified[0]["cost"]}
        self.report["metrics"].setdefault("runs", {})[folder] = {"episodes": count, "summary": summary, "recomputed_cost": totals}
        self.runs[folder] = {"manifest": run, "episodes": episodes, "verified": verified, "traces": traces}

    def scenario_expectations(self):
        train = self.runs["train_reference_run"]
        require(all(x["statuses"] == ["runtime_error", "passed"] and e["final_result"]["status"] == "passed"
                    and e["success"] is True for x, e in zip(train["verified"], train["episodes"], strict=True)),
                "not every admitted train reference completed the two-turn repair")
        summary = train["manifest"]["summary"]
        require(summary["successful_episodes"] == 119 and summary["public_tool_calls"] == 238
                and summary["final_grader_calls"] == 119 and summary["model_generate_calls"] == 0
                and self.acceptance_checks["all_train_references_repair_in_real_docker"]["summary"] == summary,
                "reference execution totals differ")
        expectations = {"failed_then_repaired": (["assertion_failed", "passed"], True),
                        "public_overfit": (["passed"], False), "tool_budget": (["assertion_failed"], False),
                        "invalid_then_repaired": (["invalid_source", "passed"], True),
                        "candidate_timeout_then_repair": (["timeout", "passed"], True)}
        for name, (statuses, success) in expectations.items():
            value = self.runs[name]
            require(value["verified"][0]["statuses"] == statuses and value["episodes"][0]["success"] is success,
                    "fixture scenario outcome differs: " + name)
            require("94247" not in json.dumps(value["traces"], ensure_ascii=False), "terminal canary leaked into public fixture trace")
        budget = self.runs["tool_budget"]["episodes"][0]
        require(budget["stop_reason"] == "max_public_tool_calls" and budget["truncated"] is True
                and budget["terminal_reward"] is None and budget["budget"]["used"]["final_grader_calls"] == 1,
                "tool budget scenario performed extra interaction or lost final grading")
        tiny = self.runs["tiny_run"]
        turns = tiny["episodes"][0]["turns"]
        require(tiny["manifest"]["policy_identity"]["kind"] == "huggingface" and len(turns) == 2
                and tiny["manifest"]["summary"]["model_generate_calls"] == 2
                and turns[0]["feedback_consumed"] is True
                and turns[1]["action"]["prompt_tokens"] > turns[0]["action"]["prompt_tokens"], "tiny model did not consume expanded repair context")
        observed = {"model_generate_calls": 2,
                    "prompt_tokens": [x["action"]["prompt_tokens"] for x in turns],
                    "completion_tokens": [x["action"]["completion_tokens"] for x in turns],
                    "public_statuses": [x["public_result"]["status"] for x in turns],
                    "docker_public_calls": tiny["manifest"]["summary"]["public_tool_calls"],
                    "feedback_origin": "controller: static invalid_source or actual Docker status as recorded",
                    "model_quality_evaluated": False}
        require(self.accepted["tiny_model_execution"] == observed, "tiny-model acceptance summary differs")
        self.report["metrics"]["tiny_model"] = observed

    def export(self, folder, run_folder, count):
        source = self.runs[run_folder]
        manifest = self.object(folder + "/repair_sft_manifest.json")
        self_hash(manifest, "export_id")
        require(manifest.get("ok") is True and manifest.get("kind") == "repair_sft_examples"
                and manifest.get("fixture") is True and manifest.get("split") == "train" and manifest.get("train_only") is True
                and manifest.get("evidence_level") == "software_fixture" and manifest.get("errors") == [], "SFT export scope differs")
        for key in FALSE_EVIDENCE + ("token_supervision_verified", "rollout_token_alignment_verified", "online_rl_ready", "training_executed"):
            require(manifest.get(key) is False, "unprepared SFT export overstates its evidence")
        require(manifest["source"] == {"run_manifest_sha256": self.files[run_folder + "/repair_run.json"]["sha256"],
                                     "run_id": source["manifest"]["run_id"], "code_revision": self.report["source_commit"],
                                     "evidence_level": "software_fixture"}, "export provenance differs")
        require(set(manifest["files"]) == {"repair_sft_examples.jsonl"}, "SFT export files differ")
        rows = self.rows(folder + "/repair_sft_examples.jsonl", manifest["files"]["repair_sft_examples.jsonl"])
        require(len(rows) == count == manifest["example_count"] == manifest["source_episode_count"] == manifest["selected_episode_count"]
                and manifest["excluded_episode_count"] == 0 and manifest["excluded_reasons"] == {}
                and type(manifest["episode_weight"]) is int and manifest["episode_weight"] == 1,
                "export coverage, selection or episode weighting differs")
        require(len({row["episode_id"] for row in rows}) == count, "episode was duplicated in SFT export")
        selection = []
        for row, episode, verified in zip(rows, source["episodes"], source["verified"], strict=True):
            require(episode["terminated"] is True and episode["truncated"] is False and episode["success"] is True,
                    "SFT selected an unsuccessful or truncated episode")
            expected = {"schema_version": 1, "kind": "repair_sft_example", "episode_id": episode["episode_id"],
                        "task_id": episode["task_id"], "task_sha256": episode["task_sha256"], "bundle_id": episode["bundle_id"],
                        "protocol_sha256": episode["protocol_sha256"], "source_episode_sha256": episode["episode_sha256"],
                        "source_evidence_level": "software_fixture", "split": "train", "fixture": True,
                        "target_turn": len(episode["turns"]) - 1, "episode_weight": 1, "messages": verified["messages"]}
            require(row == expected and type(row["episode_weight"]) is int and row["messages"][-1]["role"] == "assistant",
                    "SFT example contains private/extra fields or a different target/history")
            selection.append({"episode_id": row["episode_id"], "task_id": row["task_id"], "selected": True,
                              "reason": "selected_final_success", "target_turn": row["target_turn"]})
        require(manifest["selection"] == selection, "export selection ledger differs")
        if folder == "train_reference_export":
            require(self.accepted["reference_export"] == manifest, "embedded acceptance export differs")
        self.report["metrics"].setdefault("exports", {})[folder] = {"examples": count, "episode_weight": 1, "private_fields_exported": False}
        return manifest, rows

    def supervision(self):
        value = self.object("supervision_check.json")
        require(value.get("kind") == "repair_sft_preparation" and value.get("ok") is True
                and value.get("evidence_level") == "software_fixture" and value.get("errors") == []
                and value.get("token_supervision_verified") is True and value.get("optimizer_step_executed") is False,
                "supervision report is not successful fixture preprocessing")
        for key in FALSE_EVIDENCE + ("online_rl_ready", "training_executed", "rollout_token_alignment_verified"):
            require(value.get(key) is False, "supervision report crosses its evidence boundary")
        require(value["input_records"] == value["accepted_records"] == value["fixture_records"] == 1
                and all(value[key] == 0 for key in ("rejected_records", "overlength_records", "prefix_mismatch_records", "zero_target_records")),
                "supervision admission counts differ")
        require(all(integer(value[key], 1) for key in ("total_tokens", "masked_context_tokens", "supervised_tokens"))
                and value["masked_context_tokens"] + value["supervised_tokens"] == value["total_tokens"]
                and value["max_observed_length"] == value["total_tokens"] <= value["max_length"]
                and value["chat_template_sha256"] == self.runs["tiny_run"]["manifest"]["policy_identity"]["chat_template_sha256"],
                "archived token-mask counts/template identity are inconsistent")
        model_loss, ce_loss = value["actual_model_loss"], value["independently_recomputed_loss"]
        require(finite(model_loss) and finite(ce_loss), "archived loss is nonfinite")
        difference = abs(model_loss - ce_loss)
        check = self.acceptance_checks["real_model_final_assistant_loss_matches_masked_cross_entropy"]
        require(difference < 1e-5 and close(value["loss_absolute_error"], difference)
                and close(check["actual_loss"], model_loss) and close(check["independent_loss"], ce_loss)
                and close(check["absolute_error"], difference), "archived independent-loss reports disagree")
        self.report["metrics"]["supervision_report_consistency"] = {
            "total_tokens": value["total_tokens"], "masked_context_tokens": value["masked_context_tokens"],
            "supervised_tokens": value["supervised_tokens"], "stored_model_loss": model_loss,
            "stored_independent_cross_entropy": ce_loss, "recomputed_absolute_difference": difference,
            "raw_label_tensors_available": False, "new_model_forward_executed": False,
        }

    def audit(self):
        try:
            self.accepted = self.stage("acceptance_report_scope_and_complete_check_set", self.acceptance)
            self.stage("source_and_derived_train_dev_test_partition_coverage", self.partitions)
            for name, (bundle, count) in RUNS.items():
                self.stage(name + "_hashes_public_context_trace_terminal_result_and_costs", lambda n=name, b=bundle, c=count: self.run(n, b, c))
            self.stage("reference_totals_scenario_outcomes_and_actual_tiny_token_counts", self.scenario_expectations)
            self.stage("119_reference_final_only_examples_and_provenance", lambda: self.export("train_reference_export", "train_reference_run", 119))
            self.stage("positive_fixture_final_only_example_and_provenance", lambda: self.export("fixture_export", "failed_then_repaired", 1))
            self.stage("archived_supervision_counts_and_independent_loss_report_consistency", self.supervision)
            self.stage("all_consumed_artifacts_unchanged", lambda: [self.payload(path) for path in list(self.files)])
            self.report["ok"] = True
        except Exception:
            # The failed named stage already supplies the diagnostic. Preserve
            # completed stages and their metrics in a machine-readable report.
            pass
        self.report["source_files"] = {key: self.files[key] for key in sorted(self.files)}
        self.report["source_files_fingerprint"] = canonical(self.report["source_files"])
        self.report["audit_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return self.report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True,
                        help="Extracted root containing repair_check.json and train_reference_run/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = Audit(args.artifact_dir)
    report = audit.audit()
    require(args.output.resolve() not in {(audit.root / name).resolve() for name in audit.files},
            "audit output cannot replace an input artifact")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "checks_passed": sum(x["passed"] for x in report["checks"]),
                      "checks_total": len(report["checks"]), "source_commit": report.get("source_commit"),
                      "errors": report["errors"]}, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
