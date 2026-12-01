"""Validate full-episode JSONL records before they enter a training pipeline.

These checks establish structural consistency only. A supplied ``loss_mask`` or
``alignment_verified`` flag is not proof that a tokenizer, context compressor,
or behavior policy produced the claimed tokens. The rollout producer must
verify those facts and retain the original trajectory and transform artifacts.

One JSONL record represents one complete episode. Expanding an episode into
training rows is a separate operation and must preserve its trajectory identity
and aggregation semantics; this auditor rejects duplicate episode identities.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


_REVISION = re.compile(r"[0-9a-fA-F]{40}\Z")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_ROLES = frozenset({"system", "user", "assistant", "tool"})
_TRANSFORMS = frozenset({"identity", "compaction", "retokenization"})
_REQUIRED = frozenset(
    {
        "trajectory_id",
        "group_id",
        "task_id",
        "policy_revision",
        "token_ids",
        "roles",
        "loss_mask",
        "behavior_logprobs",
        "terminated",
        "truncated",
        "terminal_reward",
        "context_transforms",
    }
)


def _finite_number(value: Any) -> bool:
    """Accept JSON numbers, excluding booleans and unrepresentable magnitudes."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _mask_value(value: Any) -> bool:
    return type(value) is bool or (type(value) is int and value in (0, 1))


def validate_trajectory(record: dict) -> list[str]:
    """Return structural errors for a single full-episode JSON record.

    Only assistant tokens may be trainable. Every trainable token must have a
    finite, nonpositive behavior-policy log probability. Nontrainable positions
    may contain a finite number or null. JSON integers are accepted as numbers,
    but booleans are never accepted as token IDs, rewards, or log probabilities.

    Each declared context transform must have immutable input/output hashes and
    an explicit true alignment declaration. This conservative rule also applies
    to identity transforms; an empty transform list is valid. Declarations do
    not independently verify tokenizer alignment or probability provenance.
    """
    if not isinstance(record, dict):
        return ["record must be a JSON object"]

    errors = [f"missing required field: {key}" for key in sorted(_REQUIRED - record.keys())]
    for key in ("trajectory_id", "group_id", "task_id"):
        if key in record and (not isinstance(record[key], str) or not record[key].strip()):
            errors.append(f"{key} must be a nonempty string")

    if "policy_revision" in record:
        revision = record["policy_revision"]
        if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
            errors.append("policy_revision must be an immutable 40-character hexadecimal revision")

    vectors: dict[str, list] = {}
    for key in ("token_ids", "roles", "loss_mask", "behavior_logprobs"):
        if key in record:
            value = record[key]
            if not isinstance(value, list):
                errors.append(f"{key} must be a list")
            else:
                vectors[key] = value

    tokens = vectors.get("token_ids")
    if tokens is not None:
        for index, value in enumerate(tokens):
            if type(value) is not int or value < 0:
                errors.append(f"token_ids[{index}] must be a nonnegative integer")
        for key, vector in vectors.items():
            if key != "token_ids" and len(vector) != len(tokens):
                errors.append(f"{key} length must equal token_ids length")

    roles = vectors.get("roles", [])
    for index, role in enumerate(roles):
        if not isinstance(role, str) or role not in _ROLES:
            errors.append(f"roles[{index}] must be system, user, assistant, or tool")

    mask = vectors.get("loss_mask", [])
    trainable_indices: list[int] = []
    for index, value in enumerate(mask):
        if not _mask_value(value):
            errors.append(f"loss_mask[{index}] must be a boolean or integer 0/1")
        elif value:
            trainable_indices.append(index)
            if index < len(roles) and roles[index] != "assistant":
                errors.append(f"loss_mask[{index}] must be false for a non-assistant token")
    if "loss_mask" in vectors and not trainable_indices:
        errors.append("loss_mask must contain at least one trainable assistant action token")

    logprobs = vectors.get("behavior_logprobs", [])
    trainable = set(trainable_indices)
    for index, value in enumerate(logprobs):
        if index in trainable:
            if not _finite_number(value) or value > 0:
                errors.append(f"behavior_logprobs[{index}] must be finite and <= 0 for a trainable token")
        elif value is not None and not _finite_number(value):
            errors.append(f"behavior_logprobs[{index}] must be a finite number or null")

    for key in ("terminated", "truncated"):
        if key in record and type(record[key]) is not bool:
            errors.append(f"{key} must be a boolean")
    if record.get("terminated") is True and record.get("truncated") is True:
        errors.append("terminated and truncated cannot both be true")

    if "terminal_reward" in record:
        reward = record["terminal_reward"]
        if reward is None:
            if record.get("terminated") is True:
                errors.append("terminal_reward cannot be null for a terminated episode")
        elif not _finite_number(reward):
            errors.append("terminal_reward must be a finite number or null for a nonterminated episode")

    if "rollout_policy_version" in record:
        version = record["rollout_policy_version"]
        if type(version) is not int or version < 0:
            errors.append("rollout_policy_version must be a nonnegative integer")

    if "context_transforms" in record:
        transforms = record["context_transforms"]
        if not isinstance(transforms, list):
            errors.append("context_transforms must be a list")
        else:
            for index, transform in enumerate(transforms):
                prefix = f"context_transforms[{index}]"
                if not isinstance(transform, dict):
                    errors.append(f"{prefix} must be an object")
                    continue
                kind = transform.get("kind")
                if not isinstance(kind, str) or kind not in _TRANSFORMS:
                    errors.append(f"{prefix}.kind must be identity, compaction, or retokenization")
                for key in ("input_sha256", "output_sha256"):
                    digest = transform.get(key)
                    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                        errors.append(f"{prefix}.{key} must be a 64-character hexadecimal SHA256")
                if transform.get("alignment_verified") is not True:
                    errors.append(f"{prefix}.alignment_verified must be true")
    return errors


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value} is not allowed")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def audit_trajectories(path: str | Path) -> dict:
    """Audit UTF-8 JSONL full episodes, returning ``ok``, count, and errors.

    ``record_count`` counts nonblank input lines, including malformed records.
    Empty inputs are rejected. Errors name the physical line in the input file;
    duplicate IDs are rejected even when another field in a record is invalid.
    This is a structural audit, not proof of model or rollout correctness.
    """
    errors: list[str] = []
    record_count = 0
    seen: dict[str, int] = {}
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record_count += 1
                try:
                    record = json.loads(
                        line,
                        parse_constant=_reject_constant,
                        object_pairs_hook=_unique_object,
                    )
                except (ValueError, RecursionError) as exc:
                    errors.append(f"line {line_number}: invalid JSON: {exc}")
                    continue
                errors.extend(f"line {line_number}: {error}" for error in validate_trajectory(record))
                if isinstance(record, dict):
                    identity = record.get("trajectory_id")
                    if isinstance(identity, str) and identity.strip():
                        if identity in seen:
                            errors.append(
                                f"line {line_number}: duplicate trajectory_id {identity!r}; "
                                f"first seen on line {seen[identity]}"
                            )
                        else:
                            seen[identity] = line_number
    except (OSError, UnicodeError) as exc:
        errors.append(f"cannot read trajectory file: {exc}")
    if record_count == 0:
        errors.append("trajectory file must contain at least one episode")
    return {"ok": not errors, "record_count": record_count, "errors": errors}
