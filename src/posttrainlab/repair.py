"""Bounded full-program repair with public feedback and terminal-only grading.

This is an execution protocol, not a GRPO rollout implementation. In particular,
the sequential repairs are not independent samples in a GRPO group. Model token
IDs are retained when available; behavior log probabilities are never invented.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .code_eval import _jsonl, _self_hash, _validate_resolved_config, _write_json, _write_jsonl, extract_code
from .provenance import canonical_sha256, file_sha256
from .repair_data import load_repair_bundle, repair_bundle_files
from .sandbox import DockerSandbox
from .training_run import _input_changes, _read_hashed


_SYSTEM = (
    "Solve the Python task by returning one complete Python program, either raw Python "
    "or one Python code fence, with no explanation. Each revision replaces the entire "
    "previous program. The controller executes the public assertions and may provide "
    "public status/count feedback for a further revision. Passing public assertions "
    "ends interaction. Final grading is performed once afterwards and is not feedback."
)
_CANDIDATE_STATUSES = {"passed", "assertion_failed", "runtime_error", "timeout", "output_limit"}
_STOP_REASONS = {
    "public_passed", "max_turns", "max_public_tool_calls", "max_generated_tokens",
    "max_episode_seconds", "max_prompt_tokens", "execution_error",
}


def initial_messages(task: dict) -> list[dict]:
    """Only an explicitly public row is allowed across the policy boundary."""
    assertions = "\n".join(task["public_tests"])
    imports = "\n".join(task["public_imports"]) or "(none)"
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": (
        task["prompt"] + "\n\nPublic test imports:\n" + imports
        + "\n\nPublic assertions:\n" + assertions
    )}]


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _validate_policy_identity(identity: Any, fixture: bool) -> None:
    if not isinstance(identity, dict):
        raise ValueError("repair policy must have an immutable identity")
    _self_hash(identity, "policy_sha256")
    if type(identity.get("fixture")) is not bool or (identity["fixture"] and not fixture):
        raise ValueError("fixture policies are not permitted in production repair runs")
    if identity.get("token_accounting") not in {"model_token_ids", "unavailable"}:
        raise ValueError("unknown repair policy token accounting")
    if identity["token_accounting"] == "unavailable" and not fixture:
        raise ValueError("production repair requires measured model token IDs")
    if (identity.get("kind") not in {"huggingface", "scripted_fixture"}
            or (identity["kind"] == "scripted_fixture" and identity["fixture"] is not True)
            or (identity["kind"] == "huggingface" and identity["token_accounting"] != "model_token_ids")
            or (identity["kind"] == "scripted_fixture" and identity["token_accounting"] != "unavailable")):
        raise ValueError("repair policy kind and evidence boundary differ")


def _policy_identity(policy: Any, fixture: bool) -> dict:
    identity = copy.deepcopy(policy.identity)
    _validate_policy_identity(identity, fixture)
    return identity


def _validate_action(action: Any, identity: dict, maximum: int, prompt_maximum: int) -> None:
    fields = {"completion", "prompt_token_ids", "completion_token_ids", "prompt_tokens",
              "completion_tokens", "finish_reason", "model_generate_calls", "generation_seconds"}
    if not isinstance(action, dict) or not fields.issubset(action):
        raise ValueError("policy returned an incomplete repair action")
    if not isinstance(action["completion"], str) or len(action["completion"].encode()) > 131072:
        raise ValueError("repair completion must be bounded text")
    if not _finite(action["generation_seconds"]) or action["generation_seconds"] < 0:
        raise ValueError("repair generation time must be finite and nonnegative")
    if type(action["model_generate_calls"]) is not int:
        raise ValueError("model generation call count must be an integer")
    if action.get("behavior_logprobs") is not None or action.get("rl_training_ready", False) is not False:
        raise ValueError("execution actions cannot claim behavior-logprob or online-RL readiness")
    if identity["token_accounting"] == "unavailable":
        if (any(action[key] is not None for key in
                ("prompt_token_ids", "completion_token_ids", "prompt_tokens", "completion_tokens"))
                or action["finish_reason"] != "scripted" or action["model_generate_calls"] != 0):
            raise ValueError("scripted fixtures must not fabricate token or model-call evidence")
        return
    for ids_key, count_key, limit in (("prompt_token_ids", "prompt_tokens", prompt_maximum),
                                      ("completion_token_ids", "completion_tokens", maximum)):
        ids = action[ids_key]
        if (not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids)
                or type(action[count_key]) is not int or action[count_key] != len(ids) or len(ids) > limit):
            raise ValueError("measured token IDs disagree with repair counts or budgets")
    if action["finish_reason"] not in {"eos", "length"} or action["model_generate_calls"] != 1:
        raise ValueError("real repair actions require exactly one measured generation call")


def _validate_pair_decode(action: dict, identity: dict, maximum: int) -> None:
    """Reconstruct the effective greedy configuration even on a shorter last turn."""
    from .generation import validate_generated_tokens

    config = action.get("resolved_generation_config")
    _validate_resolved_config(config, action.get("resolved_generation_config_sha256"),
                              {"max_new_tokens": maximum}, required=True)
    original = identity.get("resolved_generation_config")
    if not isinstance(original, dict) or config != {**original, "max_new_tokens": maximum}:
        raise ValueError("paired repair generation settings changed after loading")
    eos = action.get("eos_token_ids")
    if (not isinstance(eos, list) or not eos or any(type(x) is not int or x < 0 for x in eos)
            or sorted(set(eos)) != eos or config.get("eos_token_id") != eos):
        raise ValueError("paired repair EOS IDs differ from generation configuration")
    prefix = action["prompt_token_ids"]
    _, reason = validate_generated_tokens(prefix + action["completion_token_ids"], prefix, maximum, set(eos))
    if reason != action["finish_reason"]:
        raise ValueError("paired repair stop reason contradicts generated tokens")


def _invalid_source(tests_total: int) -> dict:
    return {"ok": True, "success": False, "status": "invalid_source", "tests_passed": 0,
            "tests_total": tests_total, "candidate_calls": 0, "candidate_executed": False,
            "execution_attempted": False, "wall_seconds": 0.0,
            "errors": ["completion is not a single valid Python program"]}


def _check_execution(result: Any, tests_total: int, *, invalid: bool = False) -> None:
    if invalid:
        if result != _invalid_source(tests_total):
            raise RuntimeError("invalid Python must retain the exact nonexecuted rejection result")
        return
    statuses = _CANDIDATE_STATUSES
    if (not isinstance(result, dict) or result.get("ok") is not True
            or result.get("status") not in statuses):
        # Never forward a Docker/control-plane exception string to the policy.
        raise RuntimeError("isolated execution failed; this episode has no valid reward")
    if (type(result.get("success")) is not bool
            or result["success"] != (result["status"] == "passed")
            or type(result.get("tests_total")) is not int or result["tests_total"] != tests_total
            or type(result.get("tests_passed")) is not int
            or not 0 <= result["tests_passed"] <= tests_total
            or (result["success"] and result["tests_passed"] != tests_total)
            or (result["status"] == "assertion_failed" and result["tests_passed"] >= tests_total)
            or type(result.get("candidate_calls")) is not int or result["candidate_calls"] < 0):
        raise RuntimeError("isolated execution returned inconsistent candidate evidence")
    if result.get("cleanup_confirmed") is not True or result.get("candidate_executed") is not True:
        raise RuntimeError("candidate execution/cleanup was not verified")
    if not _finite(result.get("wall_seconds")) or result["wall_seconds"] < 0:
        raise RuntimeError("candidate execution time must be finite and nonnegative")


def public_feedback(result: dict) -> str:
    """An allowlist: no stderr, host paths, traceback, RPC values or grader text."""
    value = {key: result[key] for key in ("status", "tests_passed", "tests_total")}
    value["first_failing_public_assertion"] = (
        result["tests_passed"] + 1 if result["status"] == "assertion_failed" else None)
    return "Public execution feedback (only the shown assertions):\n" + json.dumps(value, sort_keys=True)


_PAIR_SPEC = {
    "name": "paired_feedback_v1", "A": "generic_failure_v1", "B": "public_status_counts_v1",
    "generic_message": "The public check failed. Please try again.",
    "first_arm": "A on even zero-based task indices, B on odd indices",
    "shared": "one initial generation and public execution; fork only after public failure",
}


@dataclass
class _Fork:
    """In-memory prefix before either feedback is rendered; never contains a final grade."""
    episode: dict | None = None
    messages: list[dict] | None = None
    code: str | None = None
    elapsed: float = 0.0


def _feedback(result: dict, arm: str | None) -> str:
    if arm == "A" and not result["success"]:
        return _PAIR_SPEC["generic_message"]
    return public_feedback(result)


def _record_feedback(episode: dict, messages: list[dict], arm: str | None) -> None:
    turn = episode["turns"][-1]
    result = turn["public_result"]
    feedback = _feedback(result, arm)
    turn["feedback_message"] = feedback
    episode["budget"]["used"]["observation_characters"] += len(feedback)
    if result["success"]:
        episode.update(terminated=True, stop_reason="public_passed")
    else:
        messages.append({"role": "user", "content": feedback})


def _episode_id(nonce: str, task_id: str, arm: str | None) -> str:
    fields = {"run_nonce": nonce, "task_id": task_id}
    if arm is not None:
        fields["paired_arm"] = arm
    return canonical_sha256(fields)


def _seal_episode(episode: dict, started: float, interaction_seconds: float) -> dict:
    episode["budget"]["used"]["interaction_seconds"] = interaction_seconds
    episode["budget"]["used"]["episode_seconds_including_final_grade"] = time.monotonic() - started
    episode["episode_sha256"] = canonical_sha256(episode)
    return episode


def _run_episode(task: dict, verifier: dict, protocol: dict, policy: Any, sandbox: Any, *,
                 identity: dict, bundle_id: str, run_nonce: str, fixture: bool,
                 fork: _Fork | None = None, arm: str | None = None) -> dict:
    from .repair_policy import RepairContextLimit

    started = time.monotonic()
    messages = initial_messages(task)
    measured = identity["token_accounting"] == "model_token_ids"
    used = {"generation_turns": 0, "model_generate_calls": 0, "tool_call_requests": 0,
            "public_tool_calls": 0, "final_grader_calls": 0, "public_candidate_rpc_calls": 0,
            "final_candidate_rpc_calls": 0, "prompt_tokens": 0 if measured else None,
            "generated_tokens": 0 if measured else None, "observation_characters": 0,
            "generation_seconds": 0.0, "public_execution_seconds": 0.0,
            "final_grading_seconds": 0.0}
    episode = {
        "schema_version": 1, "kind": "code_repair_episode", "ok": True,
        "episode_id": _episode_id(run_nonce, task["task_id"], None),
        "task_id": task["task_id"], "task_sha256": task["task_sha256"], "bundle_id": bundle_id,
        "split": task["split"], "fixture": fixture, "policy_identity": copy.deepcopy(identity),
        "protocol_sha256": canonical_sha256(protocol), "initial_messages": copy.deepcopy(messages),
        "turns": [], "final_candidate_turn": None, "terminated": False, "truncated": False,
        "stop_reason": None, "final_result": None, "success": None, "terminal_reward": None,
        "budget": {"limits": copy.deepcopy(protocol), "used": used},
        "token_accounting_verified": measured, "observation_tokens_separately_measured": False,
        "wall_budget_semantics": "dispatch deadline; in-flight generation/cleanup may overrun; final grading is separate",
        "rl_training_ready": False, "behavior_logprobs_available": False,
        "model_quality_evaluated": False, "errors": [],
    }
    code = None
    if fork is not None:
        episode["kind"] = "paired_repair_episode"
        episode["paired_arm"] = "shared"
        episode["episode_id"] = _episode_id(run_nonce, task["task_id"], "shared")
        if fork.episode is not None:
            # Reuse the actual action, public result and counters. No replayed
            # model or Docker calls, no time billed for the sibling's execution.
            started -= fork.elapsed
            episode = copy.deepcopy(fork.episode)
            used = episode["budget"]["used"]
            messages = copy.deepcopy(fork.messages)
            code = fork.code
            episode["paired_arm"] = arm
            episode["episode_id"] = _episode_id(run_nonce, task["task_id"], arm)
            _record_feedback(episode, messages, arm)
    interaction_seconds = 0.0
    try:
        while True:
            reason = None
            if len(episode["turns"]) >= protocol["max_turns"]:
                reason = "max_turns"
            elif used["public_tool_calls"] >= protocol["max_public_tool_calls"]:
                reason = "max_public_tool_calls"
            elif measured and used["generated_tokens"] >= protocol["max_generated_tokens"]:
                reason = "max_generated_tokens"
            elif time.monotonic() - started >= protocol["max_episode_seconds"]:
                reason = "max_episode_seconds"
            if reason:
                episode.update(truncated=True, stop_reason=reason)
                break
            remaining = (protocol["max_generated_tokens"] - used["generated_tokens"]
                         if measured else protocol["max_new_tokens_per_turn"])
            maximum = min(protocol["max_new_tokens_per_turn"], remaining)
            try:
                action = copy.deepcopy(policy.generate(copy.deepcopy(messages), max_new_tokens=maximum,
                                                        max_prompt_tokens=protocol["max_prompt_tokens"]))
            except RepairContextLimit as exc:
                episode.update(truncated=True, stop_reason="max_prompt_tokens")
                episode["rejected_prompt_tokens"] = exc.prompt_tokens
                episode["rejected_prompt_limit"] = exc.effective_limit
                episode["rejected_prompt_reason"] = exc.reason
                break
            _validate_action(action, identity, maximum, protocol["max_prompt_tokens"])
            if fork is not None and measured:
                _validate_pair_decode(action, identity, maximum)
            if episode["turns"]:
                episode["turns"][-1]["feedback_consumed"] = True
            used["generation_turns"] += 1
            used["model_generate_calls"] += action["model_generate_calls"]
            used["generation_seconds"] += action["generation_seconds"]
            if measured:
                used["prompt_tokens"] += action["prompt_tokens"]
                used["generated_tokens"] += action["completion_tokens"]
            turn = {"turn_index": len(episode["turns"]), "input_messages_sha256": canonical_sha256(messages),
                    "action": action, "code_sha256": None, "public_result": None,
                    "feedback_message": None, "feedback_consumed": False,
                    "public_execution_attempted": False}
            episode["turns"].append(turn)
            episode["final_candidate_turn"] = turn["turn_index"]
            messages.append({"role": "assistant", "content": action["completion"]})
            try:
                code = extract_code(action["completion"])
            except (ValueError, SyntaxError, TypeError, RecursionError):
                code = None
            if code is not None:
                turn["code_sha256"] = canonical_sha256(code)
            # A generation can overrun the dispatch deadline. Keep its measured
            # cost but never quietly launch an additional public execution.
            if time.monotonic() - started >= protocol["max_episode_seconds"]:
                episode.update(truncated=True, stop_reason="max_episode_seconds")
                break
            used["tool_call_requests"] += 1
            if code is None:
                result = _invalid_source(len(task["public_tests"]))
            else:
                turn["public_execution_attempted"] = True
                used["public_tool_calls"] += 1
                result = sandbox.run(code, task["public_tests"], task["public_imports"],
                                     candidate_names=task["candidate_names"])
            turn["public_result"] = result
            _check_execution(result, len(task["public_tests"]), invalid=code is None)
            used["public_candidate_rpc_calls"] += result["candidate_calls"]
            used["public_execution_seconds"] += result["wall_seconds"]
            if fork is not None and len(episode["turns"]) == 1 and not result["success"]:
                fork.elapsed = time.monotonic() - started
                episode["shared_prefix_seconds"] = fork.elapsed
                fork.episode = copy.deepcopy(episode)
                fork.messages = copy.deepcopy(messages)
                fork.code = code
                episode["paired_arm"] = arm
                episode["episode_id"] = _episode_id(run_nonce, task["task_id"], arm)
            _record_feedback(episode, messages, arm)
            if result["success"]:
                break
        interaction_seconds = time.monotonic() - started
        # No policy operation is permitted below this boundary.
        if episode["turns"]:
            if code is None:
                final = _invalid_source(len(verifier["final_tests"]))
            else:
                used["final_grader_calls"] += 1
                final = sandbox.run(code, verifier["final_tests"], verifier["final_imports"],
                                    candidate_names=verifier["candidate_names"])
            episode["final_result"] = final
            _check_execution(final, len(verifier["final_tests"]), invalid=code is None)
            used["final_candidate_rpc_calls"] += final["candidate_calls"]
            used["final_grading_seconds"] += final["wall_seconds"]
            # Passing reserved assertions alone must not excuse a known public failure.
            public_pass = bool(episode["turns"][-1]["public_result"]
                               and episode["turns"][-1]["public_result"]["success"])
            episode["success"] = bool(public_pass and final["success"])
        else:
            episode["success"] = False
        if episode["terminated"]:
            episode["terminal_reward"] = float(episode["success"])
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ArithmeticError) as exc:
        episode.update(ok=False, terminated=False, truncated=False, stop_reason="execution_error",
                       success=None, terminal_reward=None)
        episode["errors"] = [f"repair execution aborted ({type(exc).__name__}); no valid reward"]
        interaction_seconds = time.monotonic() - started
    return _seal_episode(episode, started, interaction_seconds)


def _run_pair(task: dict, verifier: dict, protocol: dict, policy: Any, sandbox: Any, *,
              identity: dict, bundle_id: str, run_nonce: str, fixture: bool, first: str) -> dict:
    """Charge the prefix to both logical budgets, execute it exactly once."""
    other = {"A": "B", "B": "A"}[first]
    fork = _Fork()
    def execute(arm: str) -> dict:
        return _run_episode(task, verifier, protocol, policy, sandbox, identity=identity,
                            bundle_id=bundle_id, run_nonce=run_nonce, fixture=fixture,
                            fork=fork, arm=arm)

    initial = execute(first)
    row = {"task_id": task["task_id"], "first": first, "ok": False, first: initial, other: None}
    if initial["ok"]:
        row[other] = execute(other) if fork.episode is not None else copy.deepcopy(initial)
        row["ok"] = row[other]["ok"]
    return row


def public_trace(episode: dict) -> dict:
    """Public interaction only; intentionally omits final scoring and raw results."""
    return {"episode_id": episode["episode_id"], "task_id": episode["task_id"], "split": episode["split"],
            "initial_messages": episode["initial_messages"],
            "turns": [{"turn_index": turn["turn_index"], "input_messages_sha256": turn["input_messages_sha256"],
                       "completion": turn["action"]["completion"], "feedback_message": turn["feedback_message"],
                       "feedback_consumed": turn["feedback_consumed"]} for turn in episode["turns"]]}


def _summary(episodes: list[dict]) -> dict:
    return {
        "successful_episodes": sum(x["success"] is True for x in episodes),
        "public_passed_episodes": sum(x["stop_reason"] == "public_passed" for x in episodes),
        "truncated_episodes": sum(x["truncated"] for x in episodes),
        "stop_reasons": dict(Counter(x["stop_reason"] for x in episodes)),
        "model_generate_calls": sum(x["budget"]["used"]["model_generate_calls"] for x in episodes),
        "public_tool_calls": sum(x["budget"]["used"]["public_tool_calls"] for x in episodes),
        "final_grader_calls": sum(x["budget"]["used"]["final_grader_calls"] for x in episodes),
    }


def _pair_trace(pair: dict) -> dict:
    return {arm: public_trace(pair[arm]) if pair[arm] else None for arm in ("A", "B")}


def _validate_pair_environment(run: dict, bundle: dict, rows: list[dict]) -> None:
    _validate_execution_environment(run, bundle, [row[k] for row in rows for k in ("A", "B")])


def _validate_execution_environment(run: dict, bundle: dict, episodes: list[dict]) -> None:
    """Link controller, policy and every actual public and final execution."""
    from .comparison import _controller_identity

    policy = run["policy_identity"]
    if run["policy_postflight"].get("policy_sha256") != policy["policy_sha256"]:
        raise ValueError("paired policy postflight does not match the policy used")
    if not run["fixture"]:
        if (run.get("code_dirty") is not False or policy.get("code_dirty") is not False
                or not re.fullmatch("[0-9a-f]{40}", str(run.get("code_revision")))
                or policy.get("code_revision") != run["code_revision"]):
            raise ValueError("paired policy does not match the clean source revision")
    preflight = run["sandbox_preflight"]
    _controller_identity(preflight)
    files = preflight.get("implementation_files")
    if (preflight.get("limits") != bundle["sandbox"] or preflight.get("image") != bundle["sandbox"]["image"]
            or not re.fullmatch("sha256:[0-9a-f]{64}", str(preflight.get("image_id")))
            or not isinstance(files, dict) or set(files) != {"sandbox.py", "verifier.py", "python_worker.py"}
            or not all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in files.values())
            or preflight.get("worker_sha256") != files["python_worker.py"]
            or preflight.get("implementation_sha256") != canonical_sha256(files)):
        raise ValueError("paired sandbox preflight differs from frozen limits or implementation")
    expected = {k: preflight[k] for k in ("image", "image_id", "worker_sha256", "implementation_sha256", "limits")}
    for episode in episodes:
        results = [turn["public_result"] for turn in episode["turns"]] + [episode["final_result"]]
        for outcome in results:
            if outcome is not None and outcome["status"] != "invalid_source" and outcome.get("sandbox") != expected:
                raise ValueError("paired sandbox execution differs from preflight")


def _paired_summary(rows: list[dict], task_ids: list[str]) -> dict:
    from .repair_comparison import compare_repair_episodes
    return compare_repair_episodes([(r["A"], r["B"]) for r in rows], expected_task_ids=task_ids)


def _train_probe(bundle: dict, tasks: list[dict], private: list[dict]) -> tuple[list[dict], list[dict]]:
    """Four deterministic diagnostic tasks, selected solely by public ID."""
    ids = [t["task_id"] for t in tasks]
    if (bundle["split"] != "train" or bundle["fixture"] is not False or bundle["task_count"] != 119
            or len(tasks) != 119 or len(set(ids)) != 119 or ids != [v["task_id"] for v in private]):
        raise ValueError("train probe requires the complete admitted training partition")
    chosen = sorted(range(len(ids)), key=lambda i: canonical_sha256(["phase32-train-v1", ids[i]]))[:4]
    return [tasks[i] for i in chosen], [private[i] for i in chosen]


def _run_repair(bundle_path: Path, output_dir: Path, policy: Any, *, fixture: bool,
                paired: bool = False, train_probe: bool = False) -> dict:
    from .cli import code_checkout

    revision, dirty = code_checkout()
    if dirty and not fixture:
        raise ValueError("production repair requires a clean committed source checkout")
    source = Path(bundle_path).resolve()
    bundle, tasks, private = load_repair_bundle(source, allow_fixture=fixture, include_private=True)
    tracked = repair_bundle_files(source, bundle)
    if train_probe:
        if not paired or fixture:
            raise ValueError("train probe requires paired model execution")
        tasks, private = _train_probe(bundle, tasks, private)
    identity = _policy_identity(policy, fixture)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    nonce = uuid.uuid4().hex
    episodes = []
    result = {"schema_version": 1, "kind": "code_repair_run", "ok": False, "run_nonce": nonce,
              "created_at": datetime.now(timezone.utc).isoformat(), "code_revision": revision, "code_dirty": dirty,
              "fixture": fixture, "evidence_level": "software_fixture" if fixture else "model_execution",
              "split": bundle["split"], "train_only": bundle["split"] == "train",
              "bundle_id": bundle["bundle_id"], "task_count": len(tasks),
              "task_ids": [task["task_id"] for task in tasks], "policy_identity": identity,
              "protocol": bundle["protocol"], "protocol_sha256": canonical_sha256(bundle["protocol"]),
              "model_quality_evaluated": False, "rl_training_ready": False,
              "behavior_logprobs_available": False, "training_executed": False,
              "private_feedback_to_policy": False, "token_accounting_verified": identity["token_accounting"] == "model_token_ids",
              "scope": "Derived repair protocol; historical public assertions are controller-held-out, not an uncontaminated official benchmark.",
              "errors": []}
    if paired:
        result.update(kind="paired_repair_run", experiment=copy.deepcopy(_PAIR_SPEC))
    if train_probe:
        result.update(kind="paired_repair_train_probe", selection="phase32-train-v1",
                      scope="Diagnostic on four fixed TRAIN tasks only. No held-out quality or full-split claim.")
    try:
        # A portable frozen snapshot; loaders verify the source bundle recursively.
        snapshot = output / "bundle"
        snapshot.mkdir()
        for path, digest in tracked.items():
            relative = Path("repair_manifest.json") if path == source else path.relative_to(source.parent)
            destination = snapshot / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            destination.chmod(0o600)
            if file_sha256(destination) != digest:
                raise ValueError("repair bundle changed during snapshot")
        result["bundle_manifest"] = "bundle/repair_manifest.json"
        result["bundle_manifest_sha256"] = file_sha256(snapshot / "repair_manifest.json")
        sandbox = DockerSandbox(bundle["sandbox"])
        result["sandbox_preflight"] = sandbox.preflight()
        if not result["sandbox_preflight"]["ok"]:
            raise RuntimeError("Docker repair preflight failed")
        for task, verifier in zip(tasks, private, strict=True):
            if _input_changes(tracked):
                raise ValueError("frozen repair inputs changed during execution")
            options = dict(identity=identity, bundle_id=bundle["bundle_id"], run_nonce=nonce, fixture=fixture)
            if paired:
                episode = _run_pair(task, verifier, bundle["protocol"], policy, sandbox,
                                    first="AB"[len(episodes) % 2], **options)
            else:
                episode = _run_episode(task, verifier, bundle["protocol"], policy, sandbox, **options)
            episodes.append(episode)
            # Flush each finished episode. Interrupted runs cannot produce a success manifest.
            with (output / "episodes.partial.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(episode, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            if not episode["ok"]:
                raise RuntimeError("repair episode aborted; no task-level reward substitution")
        if _input_changes(tracked):
            raise ValueError("frozen repair inputs changed during execution")
        result["policy_postflight"] = policy.verify_unchanged()
        if result["policy_postflight"].get("ok") is not True:
            raise RuntimeError("repair policy postflight failed")
        if paired:
            _validate_pair_environment(result, bundle, episodes)
            result["summary"] = _paired_summary(episodes, result["task_ids"])
            result["model_quality_evaluated"] = result["summary"]["model_quality_comparison"]
        result["ok"] = True
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ArithmeticError) as exc:
        result["errors"] = [f"repair run aborted ({type(exc).__name__}); inspect controller evidence"]
    finally:
        result["episode_count"] = len(episodes)
        result["complete_task_coverage"] = len(episodes) == len(tasks) and all(x["ok"] for x in episodes)
        if paired:
            result.setdefault("summary", None)
        else:
            result["summary"] = _summary(episodes)
        result["files"] = {}
        trace = _pair_trace if paired else public_trace
        records = "pairs.jsonl" if paired else "episodes.jsonl"
        for name, rows in ((records, episodes), ("public_traces.jsonl", [trace(x) for x in episodes])):
            digest = _write_jsonl(output / name, rows)
            (output / name).chmod(0o600)
            result["files"][name] = {"sha256": digest, "records": len(rows)}
        (output / "episodes.partial.jsonl").unlink(missing_ok=True)
        result["run_id"] = canonical_sha256(result)
        _write_json(output / ("paired_run.json" if paired else "repair_run.json"), result)
    return result


def run_repair(config_path: Path, bundle_path: Path, output_dir: Path, *, paired: bool = False) -> dict:
    """Production entry point: a pinned model and verified optional saved adapter."""
    from .repair_policy import load_repair_policy

    # Validate the complete controller input before downloading or loading a model.
    bundle, _, _ = load_repair_bundle(bundle_path, allow_fixture=False, include_private=True)
    config, _ = _read_hashed(Path(config_path))
    from .generation import validate_generation_config
    errors = validate_generation_config(config)
    if errors:
        raise ValueError("invalid repair generation config: " + "; ".join(errors))
    if (config["generation"]["max_prompt_tokens"] < bundle["protocol"]["max_prompt_tokens"]
            or config["generation"]["max_new_tokens"] < bundle["protocol"]["max_new_tokens_per_turn"]):
        raise ValueError("generation config must admit the frozen repair prompt and per-turn budgets")
    if Path(output_dir).exists():
        raise FileExistsError("repair output directory already exists")
    policy = load_repair_policy(config_path)
    try:
        return _run_repair(bundle_path, output_dir, policy, fixture=False, paired=paired)
    finally:
        policy.close()


def run_fixture_repair(bundle_path: Path, output_dir: Path, policy: Any, *,
                       paired: bool = False) -> dict:
    """Explicit software acceptance, including scripted/reference diagnostics."""
    return _run_repair(bundle_path, output_dir, policy, fixture=True, paired=paired)


def _validate_episode(episode: dict, task: dict, private: dict, run: dict, *,
                      arm: str | None = None) -> None:
    _self_hash(episode, "episode_sha256")
    kind = "code_repair_episode" if arm is None else "paired_repair_episode"
    if (episode.get("kind") != kind or episode.get("paired_arm") != arm or episode.get("schema_version") != 1
            or episode.get("ok") is not True or episode.get("task_id") != task["task_id"]
            or episode.get("task_sha256") != task["task_sha256"] or episode.get("split") != run["split"]
            or episode.get("bundle_id") != run["bundle_id"] or episode.get("fixture") != run["fixture"]
            or episode.get("policy_identity") != run["policy_identity"]
            or episode.get("protocol_sha256") != run["protocol_sha256"]
            or episode.get("episode_id") != _episode_id(run["run_nonce"], task["task_id"], arm)
            or episode.get("rl_training_ready") is not False or episode.get("behavior_logprobs_available") is not False
            or episode.get("model_quality_evaluated") is not False):
        raise ValueError("repair episode identity or evidence boundary differs")
    messages = initial_messages(task)
    if episode.get("initial_messages") != messages:
        raise ValueError("repair initial context differs from frozen public task")
    protocol, turns = run["protocol"], episode.get("turns")
    if not isinstance(turns, list) or len(turns) > protocol["max_turns"]:
        raise ValueError("repair turn budget differs")
    measured = run["policy_identity"]["token_accounting"] == "model_token_ids"
    generated = prompts = model_calls = public_calls = requests = public_rpcs = 0
    for index, turn in enumerate(turns):
        if (public_calls >= protocol["max_public_tool_calls"]
                or (measured and generated >= protocol["max_generated_tokens"])):
            raise ValueError("policy was called after a dispatch budget was exhausted")
        if (turn.get("turn_index") != index or turn.get("input_messages_sha256") != canonical_sha256(messages)
                or turn.get("feedback_consumed") is not (index < len(turns) - 1)):
            raise ValueError("repair history continuity differs")
        maximum = min(protocol["max_new_tokens_per_turn"], protocol["max_generated_tokens"] - generated)
        _validate_action(turn["action"], run["policy_identity"], maximum, protocol["max_prompt_tokens"])
        action = turn["action"]
        if arm is not None and measured:
            _validate_pair_decode(action, run["policy_identity"], maximum)
        model_calls += action["model_generate_calls"]
        if measured:
            generated += action["completion_tokens"]
            prompts += action["prompt_tokens"]
        try:
            code = extract_code(action["completion"])
        except (ValueError, SyntaxError, TypeError, RecursionError):
            code = None
        if turn.get("code_sha256") != (canonical_sha256(code) if code is not None else None):
            raise ValueError("repair candidate hash differs")
        messages.append({"role": "assistant", "content": action["completion"]})
        outcome = turn["public_result"]
        if outcome is None:
            if index != len(turns) - 1 or episode["stop_reason"] != "max_episode_seconds":
                raise ValueError("unexecuted action must be a terminal time-budget stop")
            if turn.get("feedback_message") is not None or turn.get("public_execution_attempted") is not False:
                raise ValueError("unexecuted action cannot claim public feedback or execution")
        else:
            _check_execution(outcome, len(task["public_tests"]), invalid=code is None)
            if turn.get("feedback_message") != _feedback(outcome, arm):
                raise ValueError("repair feedback contains non-public or altered fields")
            requests += 1
            public_rpcs += outcome["candidate_calls"]
            if turn["public_execution_attempted"] is not (code is not None):
                raise ValueError("repair execution-attempt accounting differs")
            public_calls += int(turn["public_execution_attempted"])
            if outcome["success"] and index != len(turns) - 1:
                raise ValueError("policy was called after public success")
        if index < len(turns) - 1:
            messages.append({"role": "user", "content": turn["feedback_message"]})
    if episode.get("final_candidate_turn") != (len(turns) - 1 if turns else None):
        raise ValueError("final grading must use the final generated candidate")
    if (type(episode.get("terminated")) is not bool or type(episode.get("truncated")) is not bool
            or episode["terminated"] == episode["truncated"] or episode.get("stop_reason") not in _STOP_REASONS
            or episode["stop_reason"] == "execution_error"
            or episode["terminated"] != (episode["stop_reason"] == "public_passed")):
        raise ValueError("invalid repair terminal/truncation semantics")
    final = episode.get("final_result")
    if turns:
        _check_execution(final, len(private["final_tests"]), invalid=turns[-1]["code_sha256"] is None)
        last = turns[-1]["public_result"]
        success = bool(last and last["success"] and final["success"])
        if episode["terminated"] != bool(last and last["success"]):
            raise ValueError("repair termination differs from public execution")
    else:
        if final is not None:
            raise ValueError("no-candidate episode cannot have a final grade")
        success = False
    expected_reward = float(success) if episode["terminated"] else None
    if (episode.get("success") is not success or episode.get("terminal_reward") != expected_reward
            or (expected_reward is not None and not _finite(episode.get("terminal_reward")))):
        raise ValueError("repair reward differs from public/final outcome")
    used = episode["budget"]["used"]
    expected = {"generation_turns": len(turns), "model_generate_calls": model_calls,
                "tool_call_requests": requests, "public_tool_calls": public_calls,
                "public_candidate_rpc_calls": public_rpcs,
                "final_grader_calls": int(bool(turns and turns[-1]["code_sha256"] is not None)),
                "final_candidate_rpc_calls": final["candidate_calls"] if final else 0,
                "prompt_tokens": prompts if measured else None,
                "generated_tokens": generated if measured else None}
    if (episode["budget"]["limits"] != protocol or any(used.get(k) != v for k, v in expected.items())
            or public_calls > protocol["max_public_tool_calls"] or generated > protocol["max_generated_tokens"]
            or episode.get("token_accounting_verified") is not measured):
        raise ValueError("repair budget accounting differs from recorded actions")
    for name, limit_key in (("max_turns", "generation_turns"), ("max_public_tool_calls", "public_tool_calls"),
                            ("max_generated_tokens", "generated_tokens")):
        if episode["stop_reason"] == name and (used[limit_key] is None or used[limit_key] < protocol[name]):
            raise ValueError("repair claimed a budget stop before consuming its budget")
    if episode["stop_reason"] == "max_prompt_tokens":
        reason = episode.get("rejected_prompt_reason")
        limit = protocol["max_prompt_tokens"]
        if reason == "model_context_capacity":
            capacity = run["policy_identity"].get("model_context_capacity")
            if type(capacity) is not int or capacity <= 0:
                raise ValueError("model context rejection requires actual policy capacity")
            next_maximum = min(protocol["max_new_tokens_per_turn"], protocol["max_generated_tokens"] - generated)
            limit = capacity - next_maximum
        elif reason != "protocol_prompt_limit":
            raise ValueError("unknown repair context limit reason")
        if (type(episode.get("rejected_prompt_tokens")) is not int
                or type(episode.get("rejected_prompt_limit")) is not int
                or episode["rejected_prompt_limit"] != limit or episode["rejected_prompt_tokens"] <= limit):
            raise ValueError("repair context-budget stop lacks measured overlength evidence")
    for key in ("generation_seconds", "public_execution_seconds", "final_grading_seconds", "interaction_seconds",
                "episode_seconds_including_final_grade"):
        if not _finite(used.get(key)) or used[key] < 0:
            raise ValueError("repair timing evidence must be finite and nonnegative")
    if (used["episode_seconds_including_final_grade"] < used["interaction_seconds"]
            or (episode["stop_reason"] == "max_episode_seconds"
                and used["interaction_seconds"] < protocol["max_episode_seconds"])):
        raise ValueError("repair wall-time stop lacks measured elapsed-time evidence")
    totals = {"observation_characters": sum(len(x["feedback_message"] or "") for x in turns),
              "generation_seconds": sum(x["action"]["generation_seconds"] for x in turns),
              "public_execution_seconds": sum(x["public_result"]["wall_seconds"] for x in turns if x["public_result"]),
              "final_grading_seconds": final["wall_seconds"] if final else 0.0}
    if any(used.get(k) != v for k, v in totals.items()):
        raise ValueError("repair detailed costs differ from the recorded actions")


def load_repair_run(manifest_path: Path, *, allow_fixture: bool = False) -> tuple[dict, list[dict]]:
    return _load_run(manifest_path, allow_fixture=allow_fixture, paired=False)


def compare_repair_run(manifest_path: Path, *, allow_fixture: bool = False) -> dict:
    """Audit the full immutable paired run, including a fresh comparison from its rows."""
    run, _ = _load_run(manifest_path, allow_fixture=allow_fixture, paired=True)
    return run


def _load_run(manifest_path: Path, *, allow_fixture: bool, paired: bool) -> tuple[dict, list[dict]]:
    path = Path(manifest_path).resolve()
    run, _ = _read_hashed(path)
    _self_hash(run, "run_id")
    kind = "paired_repair_run" if paired else "code_repair_run"
    train_probe = paired and run.get("kind") == "paired_repair_train_probe"
    if train_probe:
        kind = "paired_repair_train_probe"
        if run.get("selection") != "phase32-train-v1" or run.get("fixture") is not False:
            raise ValueError("train probe selection or scope differs")
    if paired and (run.get("experiment") != _PAIR_SPEC or run.get("sandbox_preflight", {}).get("ok") is not True
                   or run.get("policy_postflight", {}).get("ok") is not True):
        raise ValueError("paired experiment protocol or execution checks differ")
    if (run.get("schema_version") != 1 or run.get("kind") != kind or run.get("ok") is not True
            or type(run.get("fixture")) is not bool or (run["fixture"] and not allow_fixture)
            or run.get("rl_training_ready") is not False or run.get("behavior_logprobs_available") is not False
            or run.get("private_feedback_to_policy") is not False or run.get("complete_task_coverage") is not True
            or run.get("train_only") is not (run.get("split") == "train")
            or run.get("training_executed") is not False
            or run.get("evidence_level") != ("software_fixture" if run["fixture"] else "model_execution")):
        raise ValueError("a complete valid repair execution run is required")
    bundle_name = run.get("bundle_manifest")
    if bundle_name != "bundle/repair_manifest.json":
        raise ValueError("repair run bundle must be the contained frozen snapshot")
    bundle_path = path.parent / bundle_name
    if bundle_path.resolve() != bundle_path or file_sha256(bundle_path) != run["bundle_manifest_sha256"]:
        raise ValueError("repair snapshot identity differs")
    bundle, tasks, private = load_repair_bundle(bundle_path, allow_fixture=run["fixture"], include_private=True)
    if train_probe:
        tasks, private = _train_probe(bundle, tasks, private)
    if (bundle["bundle_id"] != run["bundle_id"] or bundle["split"] != run["split"]
            or run["protocol"] != bundle["protocol"] or run["protocol_sha256"] != canonical_sha256(run["protocol"])
            or run["task_ids"] != [x["task_id"] for x in tasks]
            or run["task_count"] != len(tasks) or run["episode_count"] != len(tasks)):
        raise ValueError("repair run differs from its entire frozen task set")
    _validate_policy_identity(run["policy_identity"], run["fixture"])
    if run.get("token_accounting_verified") is not (run["policy_identity"]["token_accounting"] == "model_token_ids"):
        raise ValueError("repair run token evidence differs from policy")
    files = run.get("files")
    records = "pairs.jsonl" if paired else "episodes.jsonl"
    if not isinstance(files, dict) or set(files) != {records, "public_traces.jsonl"}:
        raise ValueError("repair run requires controller episodes and separate public traces")
    loaded = {}
    for name, info in files.items():
        candidate = path.parent / name
        if candidate.is_symlink() or info.get("records") != len(tasks):
            raise ValueError("repair result file schema differs")
        # Paired files can include two full three-turn histories per test task.
        loaded[name], _ = _jsonl(candidate, info["sha256"], max_bytes=(128 if paired else 32) * 1024 * 1024)
        if len(loaded[name]) != len(tasks):
            raise ValueError("repair result coverage differs")
    episodes = loaded[records]
    rows = zip(episodes, tasks, private, loaded["public_traces.jsonl"], strict=True)
    for index, (episode, task, verifier, trace) in enumerate(rows):
        if paired:
            if (episode.get("first") != "AB"[index % 2] or episode.get("ok") is not True
                    or episode.get("task_id") != task["task_id"]
                    or not all(isinstance(episode.get(k), dict) for k in ("A", "B"))):
                raise ValueError("paired repair arm order or task differs")
            turns = episode["A"]["turns"]
            outcome = turns[0]["public_result"] if turns else None
            branched = bool(outcome and not outcome["success"])
            for arm in ("A", "B"):
                _validate_episode(episode[arm], task, verifier, run, arm=arm if branched else "shared")
            public = _pair_trace(episode)
        else:
            _validate_episode(episode, task, verifier, run)
            public = public_trace(episode)
        if trace != public:
            raise ValueError("public repair trace contains altered or private evidence")
    if paired:
        _validate_pair_environment(run, bundle, episodes)
    summary = _paired_summary(episodes, run["task_ids"]) if paired else _summary(episodes)
    if run.get("model_quality_evaluated") is not (paired and summary["model_quality_comparison"]):
        raise ValueError("repair run model quality scope differs from audited comparison")
    if run.get("summary") != summary:
        raise ValueError("repair summary differs from complete episode evidence")
    return run, episodes
