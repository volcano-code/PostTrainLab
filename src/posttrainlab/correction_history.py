"""Prepare matching public H0/H1 targets from an audited single-arm repair run."""

from collections import Counter
from copy import deepcopy

from .code_eval import _self_hash
from .provenance import canonical_sha256
from .repair import public_feedback
from .repair_sft import RepairSFTPreparationError, _public_example, prepare_repair_sft_rows


def classify_episode(episode: dict) -> str:
    """Describe controller outcomes before eligibility or token-length filters."""
    if episode.get("ok") is not True or type(episode.get("success")) is not bool:
        return "unscored"
    if episode.get("truncated") is True:
        return "truncated"
    turns = episode.get("turns")
    if (episode.get("terminated") is not True or episode.get("truncated") is not False
            or not turns or episode.get("final_candidate_turn") != len(turns) - 1
            or (turns[-1].get("public_result") or {}).get("success") is not True
            or (episode.get("final_result") or {}).get("success") is not episode["success"]):
        return "unscored"
    if not episode["success"]:
        return "final_failed"
    if len(turns) == 1:
        return "initial_success"
    # A syntactically invalid first answer may have no code hash.
    if any((t.get("public_result") or {}).get("success") is not False
           or t.get("feedback_consumed") is not True for t in turns[:-1]):
        return "unscored"
    return "recovered"


def _check_source(run: dict, episodes: list[dict]) -> None:
    _self_hash(run, "run_id")
    policy = run.get("policy_identity") or {}
    if (run.get("kind") != "code_repair_run" or run.get("ok") is not True
            or run.get("split") != "train" or run.get("train_only") is not True
            or run.get("fixture") is not False or run.get("evidence_level") != "model_execution"
            or policy.get("kind") != "huggingface" or policy.get("fixture") is not False
            or policy.get("token_accounting") != "model_token_ids"
            or run.get("token_accounting_verified") is not True
            or run.get("private_feedback_to_policy") is not False
            or run.get("complete_task_coverage") is not True or not episodes
            or run.get("task_count") != len(episodes) or run.get("episode_count") != len(episodes)
            or run.get("task_ids") != [e.get("task_id") for e in episodes]
            or len(set(run["task_ids"])) != len(episodes)
            or len({e.get("episode_id") for e in episodes}) != len(episodes)):
        raise ValueError("a complete successful non-fixture single-arm TRAIN run is required")
    for episode in episodes:
        _self_hash(episode, "episode_sha256")
        if (episode.get("kind") != "code_repair_episode" or episode.get("ok") is not True
                or episode.get("fixture") is not False or episode.get("split") != "train"
                or any(episode.get(k) != run[k] for k in ("bundle_id", "protocol_sha256", "policy_identity"))):
            raise ValueError("episode provenance differs from source run")


def _target(example, policy, tokenizer, max_length):
    try:
        [row], report = prepare_repair_sft_rows([example], tokenizer, max_length)
    except RepairSFTPreparationError as exc:
        for reason in ("overlength", "prefix_mismatch", "zero_target"):
            if exc.report[reason + "_records"]:
                return None, reason
        return None, "tokenization_failed"
    if any(policy.get(k) != report[k] for k in
           ("chat_template_sha256", "history_renderer", "history_template_sha256")):
        return None, "template_mismatch"
    start = report["masked_context_tokens"]
    target = row["input_ids"][start:]
    if (not target or start < 1 or len(target) != report["supervised_tokens"]
            or row["labels"] != [-100] * start + target):
        return None, "mask_mismatch"
    return target, None


def _pair(episode, run, tokenizer, max_length):
    turns = episode["turns"]
    if any(t["feedback_message"] != public_feedback(t["public_result"]) for t in turns[:-1]):
        raise ValueError("history must use controller-rendered public feedback")
    if not turns[-1]["action"]["completion"].strip():
        return None, "zero_target"
    h1 = _public_example(episode, run["evidence_level"])
    h0 = {**h1, "target_turn": 0, "messages": deepcopy(h1["messages"][:2] + h1["messages"][-1:])}
    t0, error = _target(h0, run["policy_identity"], tokenizer, max_length)
    if error:
        return None, error
    t1, error = _target(h1, run["policy_identity"], tokenizer, max_length)
    if error or t0 != t1:
        return None, error or "target_mismatch"
    return {"H0": h0, "H1": h1, "target_tokens": len(t0), "target_sha256": canonical_sha256(t0)}, None


def build_history_pairs(run: dict, episodes: list[dict], tokenizer, max_length: int) -> tuple[list[dict], dict]:
    """Call with load_repair_run() results. A label error withholds the whole cohort."""
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length must be an integer >= 2")
    _check_source(run, episodes)
    pairs, selection = [], []
    recovered, blocked = 0, False
    for episode in episodes:
        identity = {"task_id": episode["task_id"], "episode_id": episode["episode_id"],
                    "source_episode_sha256": episode["episode_sha256"]}
        category = reason = classify_episode(episode)
        if category == "recovered":
            recovered += 1
            turns = episode["turns"]
            if any(t["action"]["finish_reason"] == "length" for t in turns):
                reason = "generation_length"
            elif turns[-1]["code_sha256"] == turns[0]["code_sha256"]:
                reason = "unchanged_program"
            else:
                pair, error = _pair(episode, run, tokenizer, max_length)
                if error:
                    blocked, reason = True, error
                else:
                    pairs.append({**identity, **pair})
                    reason = "selected"
        selection.append({**identity, "category": category, "reason": reason})
    if blocked:
        pairs.clear()
        for item in selection:
            if item["reason"] == "selected":
                item["reason"] = "cohort_blocked"
    exclusions = Counter(item["reason"] for item in selection if item["reason"] != "selected")
    report = {
        "schema_version": 1, "kind": "correction_history_pairs", "source_run_id": run["run_id"],
        "status": "aligned" if pairs else "blocked" if recovered else "no_recoveries",
        "episode_count": len(episodes), "recovered_count": recovered, "pair_count": len(pairs),
        "aligned": bool(pairs), "max_length": max_length, "exclusions": dict(exclusions),
        "selection": selection, "training_executed": False, "model_quality_evaluated": False,
    }
    return pairs, report
