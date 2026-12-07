"""Admit final-success repair examples and verify their SFT token labels.

Export does not tokenize, train, or attest to rollout log probabilities. The
training loader reconstructs every selection and public message from the full
verified source run; a self-hashed export alone is insufficient. Preparation
supervises only the last assistant turn, using the given tokenizer's actual
chat template and an exact token-prefix check.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .provenance import canonical_sha256, file_sha256


def _load_repair_run(path: Path, *, allow_fixture: bool) -> tuple[dict, list[dict]]:
    # Keep the preprocessing API usable without any model/runtime imports.
    from .repair import load_repair_run

    return load_repair_run(path, allow_fixture=allow_fixture)


def _message(value: Any, role: str, *, allow_empty: bool = False) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != {"role", "content"}:
        raise ValueError("public messages must contain only role and content")
    if (value["role"] != role or not isinstance(value["content"], str)
            or (not allow_empty and not value["content"].strip())):
        raise ValueError("public message role/content is invalid")
    return {"role": role, "content": value["content"]}


def _selection_reason(episode: dict) -> str:
    if episode.get("truncated") is True:
        return "truncated"
    if episode.get("terminated") is not True:
        return "not_terminated"
    if episode.get("success") is not True:
        return "unsuccessful" if episode.get("success") is False else "unscored"
    target = episode.get("final_candidate_turn")
    turns = episode.get("turns")
    if type(target) is not int or target < 0 or not isinstance(turns, list) or not turns:
        return "missing_final_candidate"
    if target != len(turns) - 1:
        return "final_candidate_not_last_turn"
    return "selected_final_success"


def _public_example(episode: dict, source_evidence_level: str) -> dict:
    initial = episode.get("initial_messages")
    if not isinstance(initial, list) or len(initial) != 2:
        raise ValueError("repair episodes require initial system and user messages")
    messages = [_message(initial[0], "system"), _message(initial[1], "user")]
    target = episode["final_candidate_turn"]
    for index, turn in enumerate(episode["turns"][:target + 1]):
        if not isinstance(turn, dict) or type(turn.get("turn_index")) is not int or turn["turn_index"] != index:
            raise ValueError("repair turn indices must be contiguous and zero-based")
        if turn.get("input_messages_sha256") != canonical_sha256(messages):
            raise ValueError("repair turn public-context hash does not match reconstructed messages")
        action = turn.get("action")
        completion = action.get("completion") if isinstance(action, dict) else None
        messages.append(_message({"role": "assistant", "content": completion}, "assistant",
                                 allow_empty=index < target))
        if index < target:
            if turn.get("feedback_consumed") is not True:
                raise ValueError("a prior repair turn is missing consumed public feedback")
            messages.append(_message({"role": "user", "content": turn.get("feedback_message")}, "user"))
        elif turn.get("feedback_consumed") is not False:
            raise ValueError("the final repair turn cannot have consumed subsequent feedback")
    # Whitelist the public transcript and identifiers. In particular, never
    # serialize final_result, public_result, private error text, or raw actions.
    return {
        "schema_version": 1, "kind": "repair_sft_example",
        "episode_id": episode["episode_id"], "task_id": episode["task_id"],
        "task_sha256": episode["task_sha256"], "bundle_id": episode["bundle_id"],
        "protocol_sha256": episode["protocol_sha256"],
        "source_episode_sha256": episode["episode_sha256"],
        "source_evidence_level": source_evidence_level,
        "split": "train", "fixture": episode["fixture"],
        "target_turn": target, "episode_weight": 1, "messages": messages,
    }


def _export_content(
    run: dict, episodes: list[dict], source_hash: str, *, allow_fixture: bool,
) -> tuple[dict, list[dict], bytes]:
    """Reconstruct the exact export claim from a verified complete source run."""
    if type(allow_fixture) is not bool:
        raise ValueError("allow_fixture must be boolean")
    if run.get("ok") is not True or run.get("split") != "train" or run.get("train_only") is not True:
        raise ValueError("repair SFT export requires a complete successful train-only run")
    if type(run.get("fixture")) is not bool:
        raise ValueError("repair run fixture status must be explicit")
    fixture = run["fixture"]
    if fixture and not allow_fixture:
        raise ValueError("repair fixtures require allow_fixture and are only software evidence")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("repair SFT source must contain episodes")
    if type(run.get("episode_count")) is not int or run["episode_count"] != len(episodes):
        raise ValueError("repair run episode coverage is incomplete")
    source_evidence = run.get("evidence_level")
    if not isinstance(source_evidence, str) or not source_evidence:
        raise ValueError("repair run evidence level must be explicit")
    rows, selection = [], []
    excluded: Counter[str] = Counter()
    seen = set()
    for episode in episodes:
        if not isinstance(episode, dict) or episode.get("split") != "train":
            raise ValueError("all repair SFT source episodes must have split=train")
        if type(episode.get("fixture")) is not bool or episode["fixture"] is not fixture:
            raise ValueError("repair episode and run fixture status must agree")
        identity = episode.get("episode_id")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("repair episode identities must be nonempty and unique")
        seen.add(identity)
        reason = _selection_reason(episode)
        selected = reason == "selected_final_success"
        selection.append({
            "episode_id": identity, "task_id": episode["task_id"],
            "selected": selected, "reason": reason,
            "target_turn": episode.get("final_candidate_turn") if selected else None,
        })
        if selected:
            rows.append(_public_example(episode, source_evidence))
        else:
            excluded[reason] += 1
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows
    ).encode("utf-8")
    manifest = {
        "schema_version": 1, "kind": "repair_sft_examples", "ok": bool(rows),
        "status": "examples_exported" if rows else "no_successful_episodes",
        "split": "train", "train_only": True, "fixture": fixture,
        "evidence_level": "software_fixture" if fixture else "repair_sft_examples",
        "source": {
            "run_manifest_sha256": source_hash, "run_id": run.get("run_id"),
            "code_revision": run.get("code_revision"), "evidence_level": source_evidence,
        },
        "source_episode_count": len(episodes), "selected_episode_count": len(rows),
        "excluded_episode_count": len(episodes) - len(rows),
        "excluded_reasons": dict(sorted(excluded.items())), "selection": selection,
        "example_count": len(rows), "episode_weight": 1,
        "supervision_policy": "final_successful_assistant_only; prior turns and public feedback are context",
        "token_supervision_verified": False, "rollout_token_alignment_verified": False,
        "behavior_logprobs_available": False, "online_rl_ready": False,
        "rl_training_ready": False, "training_executed": False,
        "model_quality_evaluated": False,
        "errors": [] if rows else ["no terminated non-truncated successful train episodes were eligible"],
        "files": {"repair_sft_examples.jsonl": {
            "sha256": hashlib.sha256(payload).hexdigest(), "records": len(rows),
            "role": "public_final_success_sft_examples",
        }},
    }
    manifest["export_id"] = canonical_sha256(manifest)
    return manifest, rows, payload


def export_repair_sft(
    run_manifest_path: Path, output_dir: Path, *, allow_fixture: bool = False,
) -> dict:
    """Export one final-success example per train episode from a verified run.

    No successful episodes produces an explicit ``ok=False`` manifest and an
    empty examples file, never a successful empty dataset. The run loader is
    responsible for artifact hashes and full episode/task coverage; this layer
    additionally rejects every held-out episode, even one filtered from SFT.
    """
    if type(allow_fixture) is not bool:
        raise ValueError("allow_fixture must be boolean")
    source_path, output = Path(run_manifest_path), Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError("repair SFT output already exists")
    source_hash = file_sha256(source_path)
    run, episodes = _load_repair_run(source_path, allow_fixture=allow_fixture)
    if file_sha256(source_path) != source_hash:
        raise ValueError("repair run manifest changed during export admission")
    manifest, _, payload = _export_content(run, episodes, source_hash, allow_fixture=allow_fixture)
    output.mkdir(parents=True, exist_ok=False)
    try:
        (output / "repair_sft_examples.jsonl").write_bytes(payload)
        (output / "repair_sft_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except BaseException:
        shutil.rmtree(output)
        raise
    return manifest


def _regular_input(path: Path) -> Path:
    """Reject symlink aliases, including directory aliases, before reading."""
    absolute = Path(path).absolute()
    if any(part.is_symlink() for part in (*absolute.parents, absolute)):
        raise ValueError("repair SFT input files/directories cannot be symlinks")
    if not absolute.is_file():
        raise ValueError("repair SFT inputs must be regular files")
    return absolute.resolve()


def _export_inputs(
    manifest_path: Path, run_manifest_path: Path, *, allow_fixture: bool,
) -> tuple[dict, list[dict], dict[Path, str]]:
    """Validate a source-bound export and retain every byte opened by loaders."""
    from .code_eval import _digest, _jsonl, _self_hash
    from .repair_data import repair_bundle_files
    from .training_run import _input_changes, _read_hashed

    if type(allow_fixture) is not bool:
        raise ValueError("allow_fixture must be boolean")
    path, source_path = _regular_input(manifest_path), _regular_input(run_manifest_path)
    manifest, manifest_hash = _read_hashed(path)
    run_before, run_hash = _read_hashed(source_path)
    _self_hash(manifest, "export_id")
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("kind") != "repair_sft_examples" or manifest.get("ok") is not True
            or manifest.get("split") != "train" or manifest.get("train_only") is not True
            or type(manifest.get("fixture")) is not bool):
        raise ValueError("repair SFT training requires a successful nonempty train-only export")
    if manifest["fixture"] and not allow_fixture:
        raise ValueError("repair SFT fixtures require explicit allow_fixture")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"repair_sft_examples.jsonl"}:
        raise ValueError("repair SFT export must declare only repair_sft_examples.jsonl")
    info = files["repair_sft_examples.jsonl"]
    if (not isinstance(info, dict) or set(info) != {"sha256", "records", "role"}
            or not _digest(info.get("sha256"))
            or type(info.get("records")) is not int or info["records"] < 1
            or info.get("role") != "public_final_success_sft_examples"):
        raise ValueError("repair SFT examples file metadata is invalid")
    examples_path = _regular_input(path.parent / "repair_sft_examples.jsonl")
    rows, rows_hash = _jsonl(examples_path, info["sha256"])
    if len(rows) != info["records"]:
        raise ValueError("repair SFT example count differs from file metadata")

    # Bind input bytes before semantic validation. Names are a closed set, so
    # even a malformed declaration cannot make this admission read outside the
    # source run or its frozen snapshot.
    if (run_before.get("split") != "train" or run_before.get("train_only") is not True
            or run_before.get("bundle_manifest") != "bundle/repair_manifest.json"
            or type(run_before.get("fixture")) is not bool):
        raise ValueError("repair SFT source must be a complete train-only repair run")
    run_files = run_before.get("files")
    if not isinstance(run_files, dict) or set(run_files) != {"episodes.jsonl", "public_traces.jsonl"}:
        raise ValueError("repair SFT source requires controller episodes and public traces")
    tracked = {path: manifest_hash, examples_path: rows_hash, source_path: run_hash}
    for name, details in run_files.items():
        if (not isinstance(details, dict) or set(details) != {"sha256", "records"}
                or not _digest(details.get("sha256"))
                or type(details.get("records")) is not int or details["records"] < 1):
            raise ValueError("repair source result file metadata is invalid")
        tracked[_regular_input(source_path.parent / name)] = details["sha256"]
    bundle_path = _regular_input(source_path.parent / "bundle/repair_manifest.json")
    bundle, _ = _read_hashed(bundle_path)
    source_info = bundle.get("source_bundle")
    bundle_files, source_files = bundle.get("files"), bundle.get("source_files")
    if (bundle.get("split") != "train" or bundle.get("train_only") is not True
            or not isinstance(source_info, dict)
            or source_info.get("kind") != "frozen_rl_train_bundle"
            or source_info.get("path") != "source/rl_manifest.json"
            or not isinstance(bundle_files, dict)
            or set(bundle_files) != {"public_tasks.jsonl", "final_verifiers.jsonl"}
            or not isinstance(source_files, dict)
            or set(source_files) != {"source/rl_manifest.json", "source/public_tasks.jsonl", "source/verifiers.jsonl"}):
        raise ValueError("repair SFT source snapshot must retain the complete TRAIN RL bundle")
    if run_before["fixture"] is False and bundle.get("fixture") is not False:
        raise ValueError("fixture source data cannot be promoted to a production repair run")
    if (run_before["fixture"] is False
            and (run_before.get("code_dirty") is not False
                 or not isinstance(run_before.get("code_revision"), str)
                 or not re.fullmatch(r"[0-9a-f]{40}", run_before["code_revision"]))):
        raise ValueError("production repair SFT requires a clean immutable source-run revision")
    tracked.update(repair_bundle_files(bundle_path, bundle))
    for candidate in tracked:
        _regular_input(candidate)
    if _input_changes(tracked):
        raise ValueError("repair SFT inputs changed during admission binding")

    # This loader checks the complete episode set, source task partition,
    # results, feedback and public-trace separation, including excluded tasks.
    run, episodes = _load_repair_run(source_path, allow_fixture=allow_fixture)
    if canonical_sha256(run) != canonical_sha256(run_before):
        raise ValueError("repair run manifest changed during SFT admission")
    expected, expected_rows, _ = _export_content(run, episodes, run_hash, allow_fixture=allow_fixture)
    if not expected["ok"]:
        raise ValueError("repair SFT source has no eligible successful train episodes")
    if canonical_sha256(rows) != canonical_sha256(expected_rows):
        raise ValueError("repair SFT examples differ from reconstructed complete source episodes")
    # Whitespace is not semantic evidence; its exact bytes are still bound by
    # the manifest and postflight. All manifest claims and types are rebuilt.
    expected["files"]["repair_sft_examples.jsonl"]["sha256"] = rows_hash
    expected.pop("export_id")
    expected["export_id"] = canonical_sha256(expected)
    if canonical_sha256(manifest) != canonical_sha256(expected):
        raise ValueError("repair SFT manifest differs from reconstructed source selection and provenance")
    for candidate in tracked:
        _regular_input(candidate)
    if _input_changes(tracked):
        raise ValueError("repair SFT inputs changed during source validation")
    return manifest, rows, tracked


def load_repair_sft(
    manifest_path: Path, run_manifest_path: Path, *, allow_fixture: bool = False,
) -> tuple[dict, list[dict]]:
    """Admit only a faithful, nonempty export from a complete TRAIN repair run.

    The original source run and its frozen bundle are required. Recomputed
    export hashes cannot authorize changed targets, feedback, sample weights,
    exclusions, evidence levels or fixture labels. This validates consistency,
    not model quality or the original external dataset's admission bytes; a
    production launcher must additionally bind that admission independently.
    """
    manifest, rows, _ = _export_inputs(manifest_path, run_manifest_path, allow_fixture=allow_fixture)
    return manifest, rows


def repair_sft_input_files(manifest_path: Path, run_manifest_path: Path) -> dict[Path, str]:
    """Return every validated export/source input for unchanged-input checks.

    Includes examples, the complete source run and both public/private frozen
    source partitions. Fixtures are accepted here so CPU software runs can bind
    their inputs too; this inventory is not permission to treat them as real
    data. Production callers must use ``load_repair_sft`` without opt-in first.
    """
    _, _, tracked = _export_inputs(manifest_path, run_manifest_path, allow_fixture=True)
    return tracked


class RepairSFTPreparationError(ValueError):
    """An entire preparation was rejected; the report contains no source text."""

    def __init__(self, report: dict[str, Any]):
        self.report = report
        super().__init__("repair SFT preparation failed: " + "; ".join(report["errors"]))


def _example_messages(record: Any, seen: set[str]) -> list[dict[str, str]]:
    if not isinstance(record, dict) or record.get("split") != "train":
        raise ValueError("repair SFT records must have split=train")
    for field in ("episode_id", "task_id"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise ValueError("repair SFT episode/task identities must be nonempty strings")
    if record["episode_id"] in seen:
        raise ValueError("duplicate repair SFT episode identity")
    seen.add(record["episode_id"])
    if type(record.get("fixture")) is not bool:
        raise ValueError("repair SFT fixture status must be explicit")
    if type(record.get("episode_weight")) is not int or record["episode_weight"] != 1:
        raise ValueError("repair SFT requires one equally weighted example per episode")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 3 or len(messages) % 2 != 1:
        raise ValueError("repair SFT messages must contain system, user and complete assistant/user turns")
    target = record.get("target_turn")
    if type(target) is not int or target != (len(messages) - 3) // 2:
        raise ValueError("target_turn must identify the final assistant message")
    return [_message(message, "system" if index == 0 else "user" if index % 2 else "assistant",
                     allow_empty=index > 0 and index % 2 == 0 and index < len(messages) - 1)
            for index, message in enumerate(messages)]


def _token_ids(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(type(item) is int and item >= 0 for item in value)


def prepare_repair_sft_rows(
    records: Iterable[dict[str, Any]], tokenizer: Any, max_length: int,
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """Use actual template tokens; mask every token before the final assistant.

    Includes the template-emitted final turn ending in the target. No truncation
    or character-count boundary estimation is allowed. This verifies the SFT
    labels, not the rollout's model provenance, logprobs, or optimizer behavior.
    """
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length must be an integer >= 2")
    report: dict[str, Any] = {
        "schema_version": 1, "kind": "repair_sft_preparation", "ok": False,
        "input_records": 0, "accepted_records": 0, "rejected_records": 0,
        "fixture_records": 0, "overlength_records": 0, "prefix_mismatch_records": 0,
        "zero_target_records": 0, "total_tokens": 0, "masked_context_tokens": 0,
        "supervised_tokens": 0, "max_observed_length": 0, "max_length": max_length,
        "enable_thinking": False, "truncation": "reject_entire_dataset_on_any_bad_record",
        "token_supervision_verified": False, "rollout_token_alignment_verified": False,
        "behavior_logprobs_available": False, "online_rl_ready": False,
        "rl_training_ready": False, "training_executed": False,
        "model_quality_evaluated": False, "errors": [],
    }
    try:
        template = tokenizer.get_chat_template()
    except Exception as exc:
        report["errors"].append(f"chat template is unavailable ({type(exc).__name__})")
        raise RepairSFTPreparationError(report) from None
    if not isinstance(template, str) or not template:
        report["errors"].append("tokenizer must provide a nonempty chat template")
        raise RepairSFTPreparationError(report)
    report["chat_template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
    rows: list[dict[str, list[int]]] = []
    seen: set[str] = set()
    fixture_values: set[bool] = set()
    for index, record in enumerate(records, 1):
        report["input_records"] += 1
        error = None
        try:
            messages = _example_messages(record, seen)
        except ValueError as exc:
            error = str(exc)  # All errors above are fixed strings, never source text.
        else:
            fixture_values.add(record["fixture"])
            report["fixture_records"] += int(record["fixture"])
            try:
                kwargs = dict(tokenize=True, enable_thinking=False, truncation=False, return_dict=False)
                prompt_ids = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
                full_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
            except Exception as exc:
                error = f"chat template failed ({type(exc).__name__})"
            else:
                if not _token_ids(prompt_ids) or not _token_ids(full_ids):
                    error = "chat template must return nonempty lists of integer token IDs"
                else:
                    report["max_observed_length"] = max(report["max_observed_length"], len(full_ids))
                    if full_ids[:len(prompt_ids)] != prompt_ids:
                        report["prefix_mismatch_records"] += 1
                        error = "generation prompt is not an exact token prefix of the full conversation"
                    elif len(full_ids) > max_length:
                        report["overlength_records"] += 1
                        error = "sequence exceeds max_length; truncation is forbidden"
                    elif len(full_ids) <= len(prompt_ids):
                        report["zero_target_records"] += 1
                        error = "final assistant has no supervised tokens"
                    else:
                        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
                        rows.append({"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels})
                        report["accepted_records"] += 1
                        report["total_tokens"] += len(full_ids)
                        report["masked_context_tokens"] += len(prompt_ids)
                        report["supervised_tokens"] += sum(label != -100 for label in labels[1:])
        if error:
            report["rejected_records"] += 1
            report["errors"].append(f"record {index}: {error}")
    if not report["input_records"]:
        report["errors"].append("dataset must contain at least one record")
    if len(fixture_values) > 1:
        report["errors"].append("fixture and non-fixture examples cannot be mixed")
    if report["errors"]:
        raise RepairSFTPreparationError(report)
    report.update(ok=True, token_supervision_verified=True,
                  evidence_level="software_fixture" if True in fixture_values else "repair_sft_token_masks")
    return rows, report
