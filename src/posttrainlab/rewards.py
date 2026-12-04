"""Binary train-only code rewards for TRL, executed exclusively by Docker.

This callable is deliberately independent of torch/TRL. Model mistakes return
0; verifier, isolation, cleanup and provenance failures raise and abort the
optimizer. A local append-only hash-chained ledger records attempts, including
failed infrastructure attempts, without publishing expected tests or code text.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .code_eval import _digest, _integer, _number, extract_code
from .provenance import canonical_sha256, file_sha256
from .rl_data import load_rl_bundle, rl_bundle_files
from .training_run import _input_changes

_MODEL_FAILURES = {"assertion_failed", "runtime_error", "timeout", "output_limit", "memory_limit", "syntax_error"}


class RewardInfrastructureError(RuntimeError):
    """The reward is unavailable, so optimization must stop (never substitute 0)."""


class RewardIntegrityError(RewardInfrastructureError):
    """Frozen tasks, scorer implementation or append-only evidence changed."""


def _message_text(value: Any, role: str) -> str:
    if isinstance(value, str):
        return value
    if (isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict)
            and set(value[0]) == {"role", "content"} and value[0]["role"] == role
            and isinstance(value[0]["content"], str)):
        return value[0]["content"]
    raise ValueError(f"reward {role} input must be text or one exact {role} message")


class VerifiedCodeReward:
    """A ``GRPOTrainer(reward_funcs=[...])`` compatible train-only reward.

    ``policy_identity`` identifies the initial policy/config, not every updated
    weight tensor. Each record also retains the trainer's global_step when TRL
    supplies it. The trainer is responsible for binding the final checkpoint.
    Injection is exclusively for explicit software-fixture tests. The normal
    path constructs DockerSandbox from the frozen protocol and has no fallback.
    The ledger has one owner and does not support concurrent distributed ranks.
    """

    __name__ = "verified_train_code_reward"

    def __init__(self, bundle_path: Path, ledger_path: Path, *, policy_identity: dict,
                 sandbox=None, allow_fixture: bool = False, evidence_level: str = "model_training"):
        if evidence_level not in ("model_training", "software_fixture"):
            raise ValueError("reward evidence_level must be model_training or software_fixture")
        if (sandbox is not None or evidence_level == "software_fixture") and (not allow_fixture or evidence_level != "software_fixture"):
            raise ValueError("backend injection is reserved for explicit software_fixture reward checks")
        if not isinstance(policy_identity, dict) or not policy_identity:
            raise ValueError("reward policy_identity must be a nonempty fingerprintable object")
        self._policy = copy.deepcopy(policy_identity)
        self._policy_hash = canonical_sha256(self._policy)
        self._manifest, tasks, private = load_rl_bundle(bundle_path, allow_fixture=allow_fixture)
        if self._manifest["fixture"] and evidence_level != "software_fixture":
            raise ValueError("fixture tasks cannot claim real-data model training")
        self._tasks = {task["task_id"]: task for task in tasks}
        self._private = {row["task_id"]: row for row in private}
        self._tracked = rl_bundle_files(bundle_path, self._manifest)
        # Detect source changes even when the reward is used without a launcher.
        for filename in ("rewards.py", "rl_data.py", "code_eval.py", "sandbox.py", "verifier.py"):
            path = Path(__file__).with_name(filename).resolve()
            self._tracked[path] = file_sha256(path)
        worker_path = Path(__file__).resolve().parents[2] / "sandbox" / "python_worker.py"
        self._tracked[worker_path] = file_sha256(worker_path)
        self._scope = evidence_level
        self._fixture = evidence_level == "software_fixture"
        self._injected = sandbox is not None
        if sandbox is None:
            from .sandbox import DockerSandbox
            sandbox = DockerSandbox(copy.deepcopy(self._manifest["protocol"]["sandbox"]))
        self._sandbox = sandbox
        self._preflight = None
        self._failed = None
        self._finished = False
        self._summary = None
        self._batch_count = 0
        self._rollout_count = 0
        self._rewarded_count = 0
        self._status_counts = Counter()
        self._wall_seconds = 0.0
        self._tests_passed = 0
        self._tests_total = 0
        self.last_batch_rewards: list[float] = []
        self.last_batch_records: list[dict] = []
        self._lock = threading.RLock()
        path = Path(ledger_path).absolute()
        if path.is_symlink() or path.exists():
            raise ValueError("reward ledger already exists; append-only runs require a new path")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path = path
        self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
        self._file_identity = (os.fstat(self._fd).st_dev, os.fstat(self._fd).st_ino)
        self._ledger_hasher = hashlib.sha256()
        self._ledger_records = 0
        self._chain_head = None
        try:
            self._append({"event": "reward_session", **self._identity(), "policy": self._policy,
                          "created_at": datetime.now(timezone.utc).isoformat(),
                          "backend_injected": self._injected,
                          "ledger_scope": "local tamper-evident append-only log; not a remote immutable storage guarantee"})
        except BaseException:
            os.close(self._fd)
            self._fd = None
            raise

    @property
    def tracked_files(self) -> dict[Path, str]:
        return dict(self._tracked)

    @property
    def counters(self) -> dict:
        return {"batches": self._batch_count, "rollouts": self._rollout_count,
                "rewarded_rollouts": self._rewarded_count,
                "status_counts": dict(sorted(self._status_counts.items())),
                "verified_tests_passed": self._tests_passed, "verified_tests_total": self._tests_total,
                "execution_wall_seconds": self._wall_seconds}

    def _identity(self) -> dict:
        return {"bundle_id": self._manifest["bundle_id"], "policy_sha256": self._policy_hash,
                "protocol_sha256": self._manifest["protocol_sha256"],
                "public_tasks_sha256": self._manifest["files"]["public_tasks.jsonl"]["sha256"],
                "train_verifiers_sha256": self._manifest["files"]["verifiers.jsonl"]["sha256"],
                "source_split_sha256": self._manifest["source_split_sha256"],
                "split": "train", "train_only": True, "dev_content_consumed": False,
                "test_content_consumed": False, "fixture": self._fixture,
                "evidence_level": self._scope, "model_quality_evaluated": False}

    def _check_integrity(self) -> None:
        changes = _input_changes(self._tracked)
        try:
            stat = self.ledger_path.lstat()
            if (self.ledger_path.is_symlink() or (stat.st_dev, stat.st_ino) != self._file_identity
                    or file_sha256(self.ledger_path) != self._ledger_hasher.hexdigest()):
                changes.append("reward ledger was modified, replaced or truncated")
        except OSError:
            changes.append("reward ledger disappeared")
        if changes:
            self._failed = "; ".join(changes)
            raise RewardIntegrityError(self._failed)

    def _append(self, event: dict) -> dict:
        self._check_integrity()
        record = {"schema_version": 1, "sequence": self._ledger_records,
                  "previous_record_sha256": self._chain_head, **event}
        record["record_sha256"] = canonical_sha256(record)
        payload = (json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        view = memoryview(payload)
        try:
            while view:
                count = os.write(self._fd, view)
                if count <= 0:
                    raise OSError("reward ledger append made no progress")
                view = view[count:]
            os.fsync(self._fd)
        except OSError as exc:
            self._failed = "reward ledger append failed"
            raise RewardInfrastructureError(self._failed) from exc
        self._ledger_hasher.update(payload)
        self._ledger_records += 1
        self._chain_head = record["record_sha256"]
        return record

    def preflight(self) -> dict:
        with self._lock:
            if self._finished or self._failed:
                raise RewardInfrastructureError(self._failed or "reward session is already finished")
            self._check_integrity()
            if self._preflight is None:
                try:
                    result = self._sandbox.preflight()
                    if isinstance(result, dict):
                        canonical_sha256(result)
                        # Retain an unsuccessful real preflight as diagnostic
                        # evidence, while _failed prevents it ever being reused.
                        self._preflight = copy.deepcopy(result)
                    if (not isinstance(result, dict) or result.get("ok") is not True
                            or not _digest(result.get("implementation_sha256"))
                            or not isinstance(result.get("image_id"), str)
                            or not re.fullmatch(r"sha256:[0-9a-f]{64}", result["image_id"])):
                        raise RewardInfrastructureError("Docker reward preflight/identity verification failed; no host fallback")
                    self._preflight = copy.deepcopy(result)
                    self._append({"event": "sandbox_preflight", **self._identity(),
                                  "image_id": result["image_id"],
                                  "implementation_sha256": result["implementation_sha256"],
                                  "backend_injected": self._injected})
                except Exception as exc:
                    self._failed = f"reward preflight failed: {type(exc).__name__}: {exc}"
                    raise RewardInfrastructureError(self._failed) from exc
            return copy.deepcopy(self._preflight)

    def _validate_batch(self, prompts, completions, task_id, kwargs) -> list[tuple[dict, str]]:
        if (not isinstance(prompts, list) or not isinstance(completions, list) or not isinstance(task_id, list)
                or not prompts or len(prompts) != len(completions) or len(prompts) != len(task_id)):
            raise ValueError("reward requires equal-length nonempty prompts/completions/task_id lists")
        for private_key in ("answer", "reference", "test_list", "test_imports", "candidate_names"):
            if private_key in kwargs:
                raise ValueError("private answers/verifiers cannot enter the trainer reward batch")
        batch = []
        for i, (raw_prompt, raw_completion, key) in enumerate(zip(prompts, completions, task_id, strict=True)):
            if not isinstance(key, str) or key not in self._tasks:
                raise ValueError("unknown/nontrain reward task_id")
            task = self._tasks[key]
            if _message_text(raw_prompt, "user") != task["prompt"]:
                raise ValueError("reward prompt differs from the exact frozen train task")
            completion = _message_text(raw_completion, "assistant")
            try:
                completion.encode("utf-8")
            except UnicodeError as exc:
                raise ValueError("completion must be valid UTF-8 text") from exc
            for field in ("split", "task_sha256", "task_family"):
                if field in kwargs:
                    values = kwargs[field]
                    if not isinstance(values, list) or len(values) != len(prompts) or values[i] != task[field]:
                        raise ValueError(f"reward {field} differs from the frozen train task")
            batch.append((task, completion))
        token_ids = kwargs.get("completion_ids")
        if token_ids is not None and (not isinstance(token_ids, list) or len(token_ids) != len(batch)
                                     or any(not isinstance(ids, list) or not ids or any(not _integer(x) for x in ids)
                                            for ids in token_ids)):
            raise ValueError("reward completion_ids must match the sampled rollout batch")
        return batch

    def _validate_outcome(self, outcome: Any, total: int) -> None:
        if not isinstance(outcome, dict) or outcome.get("ok") is not True:
            raise RewardInfrastructureError("isolated reward infrastructure/verifier failed")
        status, success = outcome.get("status"), outcome.get("success")
        if (type(success) is not bool or (success and status != "passed")
                or (not success and status not in _MODEL_FAILURES)):
            raise RewardInfrastructureError("isolated reward returned an inconsistent status")
        if (not _integer(outcome.get("tests_passed")) or type(outcome.get("tests_total")) is not int
                or outcome["tests_total"] != total or outcome["tests_passed"] > total
                or (success and outcome["tests_passed"] != total)
                or (not success and outcome["tests_passed"] == total)):
            raise RewardInfrastructureError("isolated reward assertion counts are inconsistent")
        if not _number(outcome.get("wall_seconds")):
            raise RewardInfrastructureError("isolated reward cost is invalid")
        if (outcome.get("cleanup_confirmed") is not True or outcome.get("attachment_disconnected") is not True
                or outcome.get("worker_ready") is not True or outcome.get("candidate_executed") is not True):
            raise RewardInfrastructureError("isolated reward bootstrap/execution/cleanup was not verified")
        identity = outcome.get("sandbox")
        if (not isinstance(identity, dict) or identity.get("image_id") != self._preflight["image_id"]
                or identity.get("implementation_sha256") != self._preflight["implementation_sha256"]):
            raise RewardInfrastructureError("isolated reward backend identity changed")

    def __call__(self, prompts, completions, task_id=None, **kwargs) -> list[float]:
        with self._lock:
            if self._finished or self._failed:
                raise RewardInfrastructureError(self._failed or "reward session is already finished")
            self._check_integrity()
            batch = self._validate_batch(prompts, completions, task_id, kwargs)
            self.preflight()
            self.last_batch_rewards = []
            self.last_batch_records = []
            batch_id = self._batch_count
            self._batch_count += 1
            trainer_state = kwargs.get("trainer_state")
            step = getattr(trainer_state, "global_step", None)
            if step is not None and not _integer(step):
                raise ValueError("trainer global_step must be a nonnegative integer")
            for index, (task, completion) in enumerate(batch):
                outcome = None
                verifier = self._private[task["task_id"]]
                total = len(verifier["test_list"])
                event = {"event": "rollout_reward", **self._identity(), "batch_id": batch_id,
                         "batch_index": index, "rollout_index": self._rollout_count,
                         "trainer_global_step": step, "task_id": task["task_id"],
                         "task_sha256": task["task_sha256"],
                         "prompt_sha256": hashlib.sha256(task["prompt"].encode()).hexdigest(),
                         "completion_sha256": hashlib.sha256(completion.encode()).hexdigest(),
                         "candidate_names_sha256": canonical_sha256(verifier["candidate_names"]),
                         "sandbox_image_id": self._preflight["image_id"],
                         "sandbox_implementation_sha256": self._preflight["implementation_sha256"],
                         "backend_injected": self._injected}
                if kwargs.get("completion_ids") is not None:
                    ids = kwargs["completion_ids"][index]
                    event.update(completion_tokens=len(ids), completion_token_ids_sha256=canonical_sha256(ids))
                self._rollout_count += 1
                try:
                    code = extract_code(completion)
                except (ValueError, SyntaxError, UnicodeError, RecursionError):
                    outcome = {"ok": True, "success": False, "status": "syntax_error", "wall_seconds": 0.0,
                               "tests_passed": 0, "tests_total": total, "candidate_executed": False,
                               "cleanup_confirmed": True, "worker_ready": False}
                else:
                    try:
                        outcome = self._sandbox.run(code, list(verifier["test_list"]), list(verifier["test_imports"]),
                                                    candidate_names=list(verifier["candidate_names"]))
                        self._validate_outcome(outcome, total)
                    except Exception as exc:
                        self._failed = f"reward unavailable for {task['task_id']}: {type(exc).__name__}"
                        failure = {**event, "reward": None, "status": "infrastructure_error",
                                   "success": False, "optimization_must_abort": True,
                                   "error_type": type(exc).__name__, "verified_tests_passed": None,
                                   "verified_tests_total": total, "execution_wall_seconds": None}
                        if isinstance(outcome, dict):
                            observed = outcome
                            failure["reported_status"] = observed.get("status")
                            if _number(observed.get("wall_seconds")):
                                failure["execution_wall_seconds"] = observed["wall_seconds"]
                        self._status_counts["infrastructure_error"] += 1
                        self.last_batch_records.append(self._append(failure))
                        raise RewardInfrastructureError(self._failed) from exc
                self._check_integrity()
                reward = 1.0 if outcome["success"] else 0.0
                event.update(reward=reward, success=outcome["success"], status=outcome["status"],
                             verified_tests_passed=outcome["tests_passed"], verified_tests_total=total,
                             execution_wall_seconds=outcome["wall_seconds"],
                             candidate_executed=outcome["candidate_executed"],
                             worker_ready=outcome["worker_ready"], cleanup_confirmed=outcome["cleanup_confirmed"])
                record = self._append(event)
                self.last_batch_records.append(record)
                self.last_batch_rewards.append(reward)
                self._status_counts[outcome["status"]] += 1
                self._rewarded_count += 1
                self._tests_passed += outcome["tests_passed"]
                self._tests_total += total
                self._wall_seconds += outcome["wall_seconds"]
            self._check_integrity()
            return list(self.last_batch_rewards)

    def finish(self) -> dict:
        """Verify immutable inputs/ledger and close the session; no further calls."""
        with self._lock:
            self._check_integrity()
            if self._summary is not None:
                return copy.deepcopy(self._summary)
            self._finished = True
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            self._summary = {"schema_version": 1, "kind": "rl_reward_ledger", "ok": self._failed is None,
                             **self._identity(), **self.counters, "errors": [] if self._failed is None else [self._failed],
                             "sandbox_preflight": copy.deepcopy(self._preflight),
                             "backend_injected": self._injected,
                             "ledger": {"path": str(self.ledger_path), "sha256": self._ledger_hasher.hexdigest(),
                                        "records": self._ledger_records, "chain_head": self._chain_head}}
            self._summary["manifest_id"] = canonical_sha256(self._summary)
            return copy.deepcopy(self._summary)

    def __del__(self):
        descriptor = getattr(self, "_fd", None)
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
