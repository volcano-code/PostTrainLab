"""Compare saved LoRA artifacts with probes from the final training model.

Only the worker imports the optional ML stack. Public verification starts a
fresh Python interpreter, and never loads optimizer pickle files. Production
accepts successful immutable-base SFT/DPO/GRPO launches; the offline fixture is a
separate, explicitly labelled API.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .provenance import canonical_sha256, file_sha256
from .training_run import _constant, _contained, _input_changes, _object, _read_hashed


_PROCESS_INSTANCE = uuid.uuid4().hex
_MAX_PROBES = 2
_MAX_CONTEXT = 256
_MAX_LOGITS = 64
_MAX_VOCAB = 1_000_000
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_CAPTURE_SOURCE = "final_in_memory_trained_adapter_before_save"
_CONTEXT_POLICIES = {
    "sft": "first_min(sequence_length_minus_one,256)_training_tokens",
    "grpo": "first_min(sequence_length_minus_one,256)_consumed_rollout_tokens",
    "dpo": "first_min(sequence_length_minus_one,256)_consumed_chosen_preference_tokens",
}
_TOLERANCES = {
    "float32": {"rtol": 1e-5, "atol": 1e-6},
    "bfloat16": {"rtol": 0.02, "atol": 0.02},
}


def _new_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def artifact_inventory(root: Path) -> dict[str, str]:
    """Fingerprint every regular artifact; never follow symlinks."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("artifact inventory requires a regular directory")
    inventory = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("artifact symlinks are forbidden")
        if path.is_file():
            inventory[path.relative_to(root).as_posix()] = file_sha256(path)
        elif not path.is_dir():
            raise ValueError("artifact inventory contains a non-regular file")
    if not inventory:
        raise ValueError("artifact inventory must not be empty")
    return inventory


def _check_inventory(root: Path, expected: Any) -> dict[Path, str]:
    if not isinstance(expected, dict) or not expected or any(
        not isinstance(digest, str) or not _HASH.fullmatch(digest)
        for digest in expected.values()
    ):
        raise ValueError("artifact inventory needs SHA256 fingerprints")
    for relative in expected:
        _contained(root.resolve(), relative)
    if artifact_inventory(root) != expected:
        raise ValueError("artifact bytes or complete inventory changed")
    return {root / name: digest for name, digest in expected.items()}


def _tensor_sha256(tensor: Any) -> str:
    import torch

    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def reload_probe_prefix_sha256(input_ids: list[int]) -> str:
    """Bind the exact bounded context and its next token while a rollout is live."""
    if (not isinstance(input_ids, list) or len(input_ids) < 2
            or any(type(token) is not int or token < 0 for token in input_ids)):
        raise ValueError("a reload probe source requires at least two integer token IDs")
    return canonical_sha256(input_ids[:min(len(input_ids), _MAX_CONTEXT + 1)])


def _last_logits(model: Any, input_ids: list[int], device: str, dtype: str) -> Any:
    """Materialize only one output position, never context_length x vocabulary."""
    import torch

    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.inference_mode(), torch.autocast(
        device_type=device, dtype=torch.bfloat16,
        enabled=device == "cuda" and dtype == "bfloat16",
    ):
        logits = model(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            use_cache=False, logits_to_keep=1,
        ).logits
    if (logits.ndim != 3 or tuple(logits.shape[:2]) != (1, 1)
            or not 1 <= logits.shape[-1] <= _MAX_VOCAB):
        raise RuntimeError("probe requires one bounded final logit position")
    logits = logits[0, 0].detach().float().cpu()
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("reload probe contains nonfinite logits")
    return logits


def capture_reload_probe(
    model: Any, rows: Iterable[dict], output_dir: Path, *,
    consumed_train_ids: Iterable[str], config: dict, chat_template_sha256: str,
    evidence_level: str, trainable_parameter_sha256: dict[str, str],
    training_kind: str = "sft",
) -> dict:
    """Capture selected logits from the actual trained model BEFORE saving it.

    Contexts are explicit prefixes of actually consumed training sequences.
    Truncating a diagnostic prefix does not change the admitted training rows.
    This forward is inference, so it is separate from optimizer token counts.
    """
    import torch
    from safetensors.torch import save_file

    if training_kind not in _CONTEXT_POLICIES:
        raise ValueError("unsupported reload training kind")
    profile = config[training_kind]
    sft_variant = None
    if training_kind == "sft":
        sft_variant = config.get("sft_variant", "admitted_single_turn")
        if not isinstance(sft_variant, str) or sft_variant not in {"admitted_single_turn", "repair_final_assistant"}:
            raise ValueError("unsupported SFT variant for reload probe capture")
    consumed = set(consumed_train_ids)
    selected = []
    for row in rows:
        if (row["_posttrainlab_id"] in consumed
                and row["_posttrainlab_id"] not in {item["_posttrainlab_id"] for item in selected}):
            selected.append(row)
        if len(selected) == _MAX_PROBES:
            break
    if not selected:
        raise RuntimeError("reload probes require actually consumed training IDs")
    if model.use_kernels or model.config._attn_implementation != "sdpa":
        raise RuntimeError("reload probe requires the frozen SDPA/no-Hub-kernels runtime")
    parameters = dict(model.named_parameters())
    if not trainable_parameter_sha256 or any(
        name not in parameters or _tensor_sha256(parameters[name]) != digest
        for name, digest in trainable_parameter_sha256.items()
    ):
        raise RuntimeError("final trained parameter fingerprints changed before probe capture")
    root = Path(output_dir) / "reload_probe"
    root.mkdir(parents=True, exist_ok=False)
    metadata: dict[str, Any] = {
        "schema_version": 1, "kind": f"{training_kind}_reload_probe", "evidence_level": evidence_level,
        "capture_source": _CAPTURE_SOURCE, "capture_process_id": os.getpid(),
        "capture_process_instance": _PROCESS_INSTANCE,
        "model": dict(config["model"]), "config_sha256": canonical_sha256(config),
        "chat_template_sha256": chat_template_sha256,
        "enable_thinking": False, "test_data_consumed": False,
        "context_policy": _CONTEXT_POLICIES[training_kind],
        "runtime": {
            "device": profile["device"], "dtype": profile["dtype"],
            "attention_implementation": "sdpa", "hub_kernels": False,
            "use_cache": False, "logits_to_keep": 1,
            "autocast_bfloat16": profile["device"] == "cuda" and profile["dtype"] == "bfloat16",
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "trainable_parameter_sha256": trainable_parameter_sha256,
        "trainable_parameter_identity": canonical_sha256(trainable_parameter_sha256),
        "trainable_parameter_metadata": {
            name: {"shape": list(parameters[name].shape), "dtype": str(parameters[name].dtype)}
            for name in trainable_parameter_sha256
        },
        "probes": [],
    }
    if training_kind == "sft":
        metadata["sft_variant"] = sft_variant
    tensors = {}
    was_training = model.training
    model.eval()
    try:
        for index, row in enumerate(selected):
            context = row["input_ids"][:min(len(row["input_ids"]) - 1, _MAX_CONTEXT)]
            logits = _last_logits(model, context, profile["device"], profile["dtype"])
            vocabulary = len(logits)
            target = row["input_ids"][len(context)]
            # Cover the strongest logits, the actual next training token and a
            # deterministic spread across the entire vocabulary.
            token_ids = set(torch.topk(logits, min(8, vocabulary)).indices.tolist())
            token_ids.add(target)
            spread = min(32, vocabulary)
            token_ids.update(i * (vocabulary - 1) // max(1, spread - 1) for i in range(spread))
            token_ids = sorted(token_ids)
            if len(token_ids) > _MAX_LOGITS:
                raise RuntimeError("selected reload logits exceed the capture bound")
            key = f"probe_{index}"
            tensors[key] = logits[token_ids].contiguous()
            metadata["probes"].append({
                "tensor_key": key, "sample_id": row["_posttrainlab_id"], "split": "train",
                "input_ids": context, "attention_mask": [1] * len(context),
                "source_sequence_length": len(row["input_ids"]),
                "target_token_id": target, "vocab_size": vocabulary,
                "logit_token_ids": token_ids,
            })
            if training_kind == "grpo":
                metadata["probes"][-1].update(
                    rollout_id=row["rollout_id"],
                    source_sequence_sha256=canonical_sha256(row["input_ids"]),
                )
            elif sft_variant == "repair_final_assistant":
                if (row.get("episode_id") != row["_posttrainlab_id"]
                        or not isinstance(row.get("task_id"), str) or not row["task_id"]
                        or not isinstance(row.get("source_episode_sha256"), str)
                        or not _HASH.fullmatch(row["source_episode_sha256"])
                        or not isinstance(row.get("labels"), list)
                        or len(row["labels"]) != len(row["input_ids"])):
                    raise RuntimeError("repair SFT probes require consumed episode identities and final-assistant labels")
                metadata["probes"][-1].update(
                    episode_id=row["episode_id"], task_id=row["task_id"],
                    source_episode_sha256=row["source_episode_sha256"],
                    source_sequence_sha256=canonical_sha256(row["input_ids"]),
                    source_labels_sha256=canonical_sha256(row["labels"]),
                )
            elif training_kind == "dpo":
                if row.get("pair_id") != row["_posttrainlab_id"] or row.get("preference_branch") != "chosen":
                    raise RuntimeError("DPO probes require an actually consumed chosen preference sequence")
                metadata["probes"][-1].update(
                    pair_id=row["pair_id"], task_id=row["task_id"], preference_branch="chosen",
                    source_sequence_sha256=canonical_sha256(row["input_ids"]),
                )
    finally:
        model.train(was_training)
    _new_json(root / "inputs.json", metadata)
    save_file(tensors, str(root / "logits.safetensors"), metadata={"source": _CAPTURE_SOURCE})
    files = artifact_inventory(root)
    descriptor = {
        "schema_version": 1, "kind": f"{training_kind}_reload_probe",
        "capture_source": _CAPTURE_SOURCE, "files": files,
        "files_sha256": canonical_sha256(files),
        "config_sha256": metadata["config_sha256"],
        "trainable_parameter_identity": metadata["trainable_parameter_identity"],
        "probe_count": len(selected),
        "input_tokens": sum(len(probe["input_ids"]) for probe in metadata["probes"]),
        "selected_logits": sum(len(probe["logit_token_ids"]) for probe in metadata["probes"]),
        "test_data_consumed": False,
    }
    if training_kind == "sft":
        descriptor["sft_variant"] = sft_variant
    return descriptor


def bind_reload_probe(probe: dict, model_artifact_identity: str) -> dict:
    result = {**probe, "model_artifact_identity": model_artifact_identity}
    result["binding_sha256"] = canonical_sha256(result)
    return result


def _validate_probe(metadata: dict, trained: dict, descriptor: dict, training_kind: str = "sft") -> None:
    """Validate the bounded, train-only contract before importing tensor code."""
    sft_variant = None
    if training_kind == "sft":
        from .generation import _sft_variant

        sft_variant = _sft_variant(trained)
        if any(value.get("sft_variant", "admitted_single_turn") != sft_variant
               for value in (metadata, descriptor)):
            raise ValueError("SFT reload probe variant differs from the training result")
    if (type(metadata.get("schema_version")) is not int or metadata["schema_version"] != 1
            or metadata.get("kind") != f"{training_kind}_reload_probe"
            or metadata.get("capture_source") != _CAPTURE_SOURCE
            or metadata.get("evidence_level") != trained.get("evidence_level")
            or metadata.get("enable_thinking") is not False
            or metadata.get("test_data_consumed") is not False
            or metadata.get("context_policy") != _CONTEXT_POLICIES.get(training_kind)):
        raise ValueError("unsupported or non-training reload probe")
    if (not isinstance(metadata.get("capture_process_instance"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", metadata["capture_process_instance"])
            or type(metadata.get("capture_process_id")) is not int
            or metadata["capture_process_id"] <= 0):
        raise ValueError("reload probe needs the originating interpreter identity")
    config = trained["config"]
    if (metadata.get("model") != config["model"]
            or metadata.get("config_sha256") != canonical_sha256(config)
            or metadata.get("config_sha256") != trained.get("config_sha256")
            or metadata.get("chat_template_sha256") != trained.get("chat_template_sha256")):
        raise ValueError("reload probe differs from the recorded model/config/template")
    profile = config[training_kind]
    max_sequence_length = (profile["max_length"] if training_kind in {"sft", "dpo"}
                           else profile["max_prompt_tokens"] + profile["max_completion_length"])
    runtime = metadata.get("runtime", {})
    if (not isinstance(runtime, dict) or runtime.get("device") != profile["device"]
            or runtime.get("dtype") != profile["dtype"]
            or runtime.get("attention_implementation") != "sdpa"
            or runtime.get("hub_kernels") is not False or runtime.get("use_cache") is not False
            or type(runtime.get("logits_to_keep")) is not int or runtime["logits_to_keep"] != 1
            or runtime.get("autocast_bfloat16") is not (runtime.get("device") == "cuda"
                                                       and runtime.get("dtype") == "bfloat16")
            or runtime.get("float32_matmul_precision") not in {"highest", "high", "medium"}):
        raise ValueError("reload probe runtime differs from the frozen training profile")
    fingerprints = metadata.get("trainable_parameter_sha256")
    parameter_metadata = metadata.get("trainable_parameter_metadata")
    if (not isinstance(fingerprints, dict) or not fingerprints
            or not isinstance(parameter_metadata, dict) or set(parameter_metadata) != set(fingerprints)
            or any(not isinstance(name, str) or not name or not isinstance(digest, str)
                   or not _HASH.fullmatch(digest) for name, digest in fingerprints.items())
            or metadata.get("trainable_parameter_identity") != canonical_sha256(fingerprints)
            or metadata.get("trainable_parameter_identity") != descriptor.get("trainable_parameter_identity")
            or set(fingerprints) != set(trained.get("trainable_parameters", {}).get("tensor_names", []))):
        raise ValueError("reload probe trainable parameter identity is incomplete")
    for details in parameter_metadata.values():
        if (not isinstance(details, dict) or not isinstance(details.get("shape"), list)
                or not details["shape"] or any(type(n) is not int or n <= 0 for n in details["shape"])
                or details.get("dtype") not in {"torch.float32", "torch.bfloat16"}):
            raise ValueError("reload probe parameter shape/dtype is invalid")
    require_final_fingerprints = (training_kind in {"grpo", "dpo"} or sft_variant == "repair_final_assistant"
                                  or "after_sha256" in trained.get("trainable_parameters", {}))
    if require_final_fingerprints and fingerprints != trained.get("trainable_parameters", {}).get("after_sha256"):
        raise ValueError(f"{training_kind.upper()} probe parameter bytes differ from the final optimizer result")
    probes = metadata.get("probes")
    if not isinstance(probes, list) or not 1 <= len(probes) <= _MAX_PROBES:
        raise ValueError("reload probe count exceeds the bounded contract")
    consumed = set(trained.get("consumed_ids", {}).get("train", []))
    seen = set()
    for index, probe in enumerate(probes):
        if (not isinstance(probe, dict) or probe.get("split") != "train"
                or probe.get("tensor_key") != f"probe_{index}"
                or not isinstance(probe.get("sample_id"), str)
                or probe["sample_id"] not in consumed or probe["sample_id"] in seen):
            raise ValueError("reload probe must use distinct actually consumed train IDs")
        seen.add(probe["sample_id"])
        if training_kind == "grpo" and any(
            not isinstance(probe.get(field), str) or not _HASH.fullmatch(probe[field])
            for field in ("rollout_id", "source_sequence_sha256")
        ):
            raise ValueError("GRPO reload probe must bind its actually consumed rollout and token sequence")
        if training_kind == "dpo" and (
            probe.get("pair_id") != probe["sample_id"] or probe.get("preference_branch") != "chosen"
            or not isinstance(probe.get("task_id"), str) or not probe["task_id"]
            or any(not isinstance(probe.get(field), str) or not _HASH.fullmatch(probe[field])
                   for field in ("pair_id", "source_sequence_sha256"))
        ):
            raise ValueError("DPO reload probe must bind its consumed chosen pair and source sequence")
        if sft_variant == "repair_final_assistant" and (
            probe.get("episode_id") != probe["sample_id"]
            or not isinstance(probe.get("task_id"), str) or not probe["task_id"]
            or any(not isinstance(probe.get(field), str) or not _HASH.fullmatch(probe[field])
                   for field in ("source_episode_sha256", "source_sequence_sha256", "source_labels_sha256"))
        ):
            raise ValueError("repair SFT reload probes must bind the consumed episode, token sequence and labels")
        if sft_variant == "admitted_single_turn" and any(
            field in probe for field in ("episode_id", "source_episode_sha256", "source_labels_sha256")
        ):
            raise ValueError("repair SFT probe lineage cannot be downgraded to single-turn")
        vocabulary, ids, selected = probe.get("vocab_size"), probe.get("input_ids"), probe.get("logit_token_ids")
        if (type(vocabulary) is not int or not 1 <= vocabulary <= _MAX_VOCAB
                or not isinstance(ids, list) or not 1 <= len(ids) <= _MAX_CONTEXT
                or any(type(token) is not int or not 0 <= token < vocabulary for token in ids)
                or not isinstance(probe.get("attention_mask"), list)
                or len(probe["attention_mask"]) != len(ids)
                or any(type(value) is not int or value != 1 for value in probe["attention_mask"])
                or type(probe.get("source_sequence_length")) is not int
                or probe["source_sequence_length"] > max_sequence_length
                or len(ids) != min(probe["source_sequence_length"] - 1, _MAX_CONTEXT)
                or type(probe.get("target_token_id")) is not int
                or not 0 <= probe["target_token_id"] < vocabulary
                or not isinstance(selected, list) or not 1 <= len(selected) <= _MAX_LOGITS
                or any(type(token) is not int or not 0 <= token < vocabulary for token in selected)
                or selected != sorted(set(selected)) or probe["target_token_id"] not in selected):
            raise ValueError("reload probe tokens/positions exceed the bounded contract")
    if (type(descriptor.get("probe_count")) is not int or descriptor["probe_count"] != len(probes)
            or type(descriptor.get("input_tokens")) is not int
            or descriptor.get("input_tokens") != sum(len(p["input_ids"]) for p in probes)
            or type(descriptor.get("selected_logits")) is not int
            or descriptor.get("selected_logits") != sum(len(p["logit_token_ids"]) for p in probes)):
        raise ValueError("reload probe counts differ from the bound descriptor")


def _jsonl_records(path: Path) -> Iterable[dict]:
    """Read bounded ledger rows without importing tensors or training corpora."""
    with path.open("rb") as handle:
        while raw := handle.readline(2_000_001):
            if len(raw) > 2_000_000:
                raise ValueError("training evidence ledger row exceeds the verification bound")
            record = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_constant)
            if not isinstance(record, dict):
                raise ValueError("training evidence ledger rows must be objects")
            canonical_sha256(record)
            yield record


def _validate_grpo_lineage(trained: dict, launch_identity: dict | None = None) -> None:
    identity = trained.get("identity")
    if (not isinstance(identity, dict) or trained.get("run_identity") != canonical_sha256(identity)
            or identity.get("config_sha256") != trained.get("config_sha256")
            or identity.get("model") != trained["config"]["model"]
            or not isinstance(identity.get("code_revision"), str) or not _COMMIT.fullmatch(identity["code_revision"])
            or any(not isinstance(identity.get(name), str) or not _HASH.fullmatch(identity[name])
                   for name in ("rl_bundle_id", "rl_bundle_sha256"))
            or "initial_sft_adapter" not in identity or "initial_sft_adapter" not in trained
            or identity["initial_sft_adapter"] != trained["initial_sft_adapter"]):
        raise ValueError("GRPO trainer lineage differs from its captured config/base/data/initial adapter")
    if launch_identity is not None and any(
        name not in launch_identity or launch_identity[name] != identity[name]
        for name in ("model", "code_revision", "rl_bundle_id", "rl_bundle_sha256", "initial_sft_adapter")
    ):
        raise ValueError("GRPO launch and trainer lineage identities differ")
    adapter = trained["initial_sft_adapter"]
    if adapter is None:
        return
    if not isinstance(adapter, dict):
        raise ValueError("GRPO initial SFT adapter lineage must be an object")
    files, reload_identity = adapter.get("files"), adapter.get("reload_verification")
    if (not isinstance(files, dict) or not files
            or any(not isinstance(key, str) or not isinstance(value, str) or not _HASH.fullmatch(value)
                   for key, value in files.items())
            or adapter.get("sha256") != canonical_sha256(files)
            or not isinstance(reload_identity, dict)
            or reload_identity.get("model_artifact_identity") != adapter.get("sha256")
            or reload_identity.get("training_report_sha256") != adapter.get("sft_run_sha256")
            or any(not isinstance(reload_identity.get(name), str) or not _HASH.fullmatch(reload_identity[name])
                   for name in ("reload_report_sha256", "training_report_sha256", "probe_binding_sha256",
                                "trainable_parameter_identity"))):
        raise ValueError("GRPO initial SFT adapter/reload identity is inconsistent")


def _grpo_probe_sources(root: Path, trained: dict, metadata: dict) -> dict[Path, str]:
    """Check that each reference sequence participated in a successful policy loss."""
    names = {"rewards.jsonl", "rollouts.jsonl", "loss_forwards.jsonl"}
    files = trained.get("evidence_sha256")
    if not isinstance(files, dict) or set(files) != names:
        raise ValueError("GRPO reload requires its complete reward/rollout/loss evidence inventory")
    tracked = {}
    for name, digest in files.items():
        path = root / name
        if (path.is_symlink() or not path.is_file() or not isinstance(digest, str)
                or not _HASH.fullmatch(digest) or file_sha256(path) != digest):
            raise ValueError("GRPO reward/rollout/loss evidence bytes changed")
        tracked[path] = digest
    _validate_grpo_lineage(trained)
    exposures = trained.get("cost", {}).get("trained_task_exposures")
    if (not isinstance(exposures, dict) or not exposures
            or any(type(count) is not int or count < 1 for count in exposures.values())
            or set(exposures) != set(trained.get("consumed_ids", {}).get("train", []))):
        raise ValueError("GRPO consumed task IDs differ from actual policy-loss exposure counts")
    probes = {probe["rollout_id"]: probe for probe in metadata["probes"]}
    if len(probes) != len(metadata["probes"]):
        raise ValueError("GRPO reload probes must use distinct rollout IDs")
    found = set()
    for record in _jsonl_records(root / "rollouts.jsonl"):
        key = record.get("rollout_id")
        if key not in probes:
            continue
        probe = probes[key]
        payload = {name: value for name, value in record.items() if name != "rollout_id"}
        if (key in found or canonical_sha256({"run_identity": trained["run_identity"], **payload}) != key
                or record.get("task_id") != probe["sample_id"]
                or record.get("source_sequence_sha256") != probe["source_sequence_sha256"]
                or record.get("prefix_plus_next_token_sha256") != canonical_sha256(
                    probe["input_ids"] + [probe["target_token_id"]])
                or type(record.get("prompt_tokens")) is not int
                or type(record.get("completion_tokens")) is not int
                or record["prompt_tokens"] < 1 or record["completion_tokens"] < 1
                or record["prompt_tokens"] + record["completion_tokens"] != probe["source_sequence_length"]
                or type(record.get("active_loss_tokens")) is not int or record["active_loss_tokens"] < 1):
            raise ValueError("GRPO probe differs from its original active rollout record")
        found.add(key)
    consumed = set()
    for record in _jsonl_records(root / "loss_forwards.jsonl"):
        ids = record.get("rollout_ids")
        if not isinstance(ids, list) or any(not isinstance(value, str) for value in ids):
            raise ValueError("GRPO loss-forward rollout identities are invalid")
        consumed.update(probes.keys() & set(ids))
    if found != set(probes) or consumed != set(probes):
        raise ValueError("GRPO probe rollout did not participate in an actual policy-loss forward")
    return tracked


def _validate_dpo_lineage(trained: dict, launch_identity: dict | None = None) -> None:
    """DPO is a parallel branch from verified SFT with that same frozen reference."""
    identity = trained.get("identity")
    lineage_fields = ("model", "code_revision", "preference_bundle_id", "preference_bundle_sha256",
                      "initial_sft_adapter", "reference_identity")
    if (not isinstance(identity, dict) or trained.get("run_identity") != canonical_sha256(identity)
            or identity.get("config_sha256") != trained.get("config_sha256")
            or identity.get("model") != trained["config"]["model"]
            or not isinstance(identity.get("code_revision"), str) or not _COMMIT.fullmatch(identity["code_revision"])
            or any(not isinstance(identity.get(name), str) or not _HASH.fullmatch(identity[name])
                   for name in ("preference_bundle_id", "preference_bundle_sha256"))
            or any(name not in identity or identity[name] != trained.get(name)
                   for name in ("initial_sft_adapter", "reference_identity"))):
        raise ValueError("DPO trainer lineage differs from its config/base/preferences/initial SFT/reference")
    if launch_identity is not None and (any(
        name not in launch_identity or launch_identity[name] != identity[name] for name in lineage_fields
    ) or launch_identity.get("train_pair_ids") != trained.get("admitted_pair_ids")):
        raise ValueError("DPO launch and trainer lineage identities differ")
    adapter = trained["initial_sft_adapter"]
    if not isinstance(adapter, dict):
        raise ValueError("DPO requires the initial verified SFT adapter")
    files, reload_identity = adapter.get("files"), adapter.get("reload_verification")
    fixture = trained.get("evidence_level") == "software_fixture"
    runtime = trained["config"]["dpo"]
    if (not isinstance(files, dict) or not {"adapter_config.json", "adapter_model.safetensors"}.issubset(files)
            or any(not isinstance(name, str) or not isinstance(digest, str) or not _HASH.fullmatch(digest)
                   for name, digest in files.items())
            or adapter.get("sha256") != canonical_sha256(files)
            or adapter.get("training_method") != "sft"
            or adapter.get("source_kind") != ("sft_fixture_result" if fixture else "sft_launch")
            or adapter.get("chat_template_sha256") != trained.get("chat_template_sha256")
            or not isinstance(reload_identity, dict)
            or reload_identity.get("model_artifact_identity") != adapter["sha256"]
            or reload_identity.get("training_report_sha256") != adapter.get("sft_run_sha256")
            or any(not isinstance(reload_identity.get(name), str) or not _HASH.fullmatch(reload_identity[name])
                   for name in ("reload_report_sha256", "training_report_sha256", "probe_binding_sha256",
                                "trainable_parameter_identity"))
            or any(reload_identity.get("runtime", {}).get(name) != runtime[name] for name in ("device", "dtype"))):
        raise ValueError("DPO initial SFT adapter/reload identity is inconsistent")
    reference = trained["reference_identity"]
    if not isinstance(reference, dict):
        raise ValueError("DPO requires an explicit frozen initial-SFT reference")
    parameters = reference.get("parameter_sha256")
    checks = trained.get("reference_checks")
    if (reference.get("kind") != "frozen_initial_sft"
            or reference.get("reference_mode") != "trl_cloned_sft_adapter"
            or reference.get("initial_sft_adapter_sha256") != adapter["sha256"]
            or reference.get("frozen") is not True
            or not isinstance(parameters, dict) or not parameters
            or any(not isinstance(name, str) or not name or not isinstance(digest, str) or not _HASH.fullmatch(digest)
                   for name, digest in parameters.items())
            or reference.get("parameter_identity") != canonical_sha256(parameters)
            or not isinstance(checks, dict) or checks.get("before_parameter_sha256") != parameters
            or checks.get("after_parameter_sha256") != parameters
            or checks.get("initial_adapter_parameter_bytes_equal") is not True
            or checks.get("initial_policy_reference_logits_equal") is not True
            or checks.get("after_logits_unchanged") is not True):
        raise ValueError("DPO reference must remain the unchanged frozen initial SFT policy")
    before_logits = checks.get("before_logits_sha256")
    if (not isinstance(before_logits, list) or not 1 <= len(before_logits) <= _MAX_PROBES
            or any(not isinstance(digest, str) or not _HASH.fullmatch(digest) for digest in before_logits)
            or checks.get("after_logits_sha256") != before_logits):
        raise ValueError("DPO frozen-reference logit identities changed or are incomplete")


def _dpo_probe_sources(root: Path, trained: dict, metadata: dict) -> dict[Path, str]:
    """Cross-check every loss exposure and bind bounded probes to consumed chosen tokens."""
    files = trained.get("evidence_sha256")
    if not isinstance(files, dict) or set(files) != {"consumed_pairs.jsonl", "loss_forwards.jsonl"}:
        raise ValueError("DPO reload requires the complete consumed-pair/loss evidence inventory")
    tracked = {}
    for name, digest in files.items():
        path = root / name
        if (path.is_symlink() or not path.is_file() or not isinstance(digest, str)
                or not _HASH.fullmatch(digest) or file_sha256(path) != digest):
            raise ValueError("DPO consumed-pair/loss evidence bytes changed")
        tracked[path] = digest
    _validate_dpo_lineage(trained)
    admitted_pairs, admitted_tasks = trained.get("admitted_pair_ids"), trained.get("admitted_train_task_ids")
    if (not isinstance(admitted_pairs, list) or not admitted_pairs
            or any(not isinstance(key, str) or not _HASH.fullmatch(key) for key in admitted_pairs)
            or len(admitted_pairs) != len(set(admitted_pairs))
            or not isinstance(admitted_tasks, list) or not admitted_tasks
            or any(not isinstance(key, str) or not key.strip() for key in admitted_tasks)
            or len(admitted_tasks) != len(set(admitted_tasks))):
        raise ValueError("DPO requires complete distinct admitted pair and training-task identities")
    exposures = trained.get("cost", {}).get("trained_pair_exposures")
    consumed_ids = trained.get("consumed_ids", {}).get("train")
    if (not isinstance(exposures, dict) or not exposures
            or any(type(count) is not int or count < 1 for count in exposures.values())
            or not isinstance(consumed_ids, list) or len(consumed_ids) != len(set(consumed_ids))
            or set(exposures) != set(consumed_ids) or not set(exposures).issubset(admitted_pairs)):
        raise ValueError("DPO consumed pair IDs differ from admitted pairs or actual loss exposure counts")
    probes = {probe["pair_id"]: probe for probe in metadata["probes"]}
    found = set()
    actual_exposures = Counter()
    signatures = {}
    for record in _jsonl_records(root / "consumed_pairs.jsonl"):
        key = record.get("pair_id")
        if (not isinstance(key, str) or not _HASH.fullmatch(key) or key not in exposures
                or not isinstance(record.get("task_id"), str) or not record["task_id"]
                or record["task_id"] not in admitted_tasks
                or any(not isinstance(record.get(name), str) or not _HASH.fullmatch(record[name])
                       for name in ("chosen_sequence_sha256", "chosen_prefix_plus_next_token_sha256"))
                or type(record.get("chosen_sequence_length")) is not int
                or not 2 <= record["chosen_sequence_length"] <= trained["config"]["dpo"]["max_length"]):
            raise ValueError("DPO consumed preference record has unadmitted identities or invalid token bounds")
        signature = {name: record[name] for name in (
            "task_id", "chosen_sequence_sha256", "chosen_prefix_plus_next_token_sha256", "chosen_sequence_length",
        )}
        if key in signatures and signatures[key] != signature:
            raise ValueError("DPO repeated pair exposures changed the frozen source sequence")
        signatures[key] = signature
        actual_exposures[key] += 1
        if key not in probes:
            continue
        probe = probes[key]
        if (record["task_id"] != probe["task_id"]
                or record["chosen_sequence_sha256"] != probe["source_sequence_sha256"]
                or record["chosen_prefix_plus_next_token_sha256"] != canonical_sha256(
                    probe["input_ids"] + [probe["target_token_id"]])
                or record["chosen_sequence_length"] != probe["source_sequence_length"]):
            raise ValueError("DPO probe differs from its actually consumed chosen preference sequence")
        found.add(key)
    loss_exposures = Counter()
    for record in _jsonl_records(root / "loss_forwards.jsonl"):
        pair_ids = record.get("pair_ids")
        if not isinstance(pair_ids, list) or not pair_ids or any(
            not isinstance(key, str) or key not in exposures for key in pair_ids
        ):
            raise ValueError("DPO loss-forward pair identities are invalid")
        loss_exposures.update(pair_ids)
    if (found != set(probes) or actual_exposures != exposures or loss_exposures != exposures):
        raise ValueError("DPO preference probes/exposures did not participate in the recorded actual loss forwards")
    return tracked


def _preflight(path: Path, device: str, dtype: str, fixture_base: Path | None = None,
               training_kind: str = "sft") -> dict:
    if training_kind not in _CONTEXT_POLICIES:
        raise ValueError("unsupported reload training kind")
    if device not in {"cpu", "cuda"} or dtype not in _TOLERANCES:
        raise ValueError("reload runtime must use cpu/cuda and float32/bfloat16")
    if device == "cpu" and dtype != "float32":
        raise ValueError("CPU reload uses float32")
    if path.is_symlink():
        raise ValueError("training report symlinks are forbidden")
    run, run_hash = _read_hashed(path)
    fixture = fixture_base is not None
    trained = run if fixture else run.get("trainer_result")
    if not isinstance(trained, dict):
        raise ValueError("reload requires a completed training result")
    if training_kind == "sft":
        from .sft import validate_sft_config as validate_config
    elif training_kind == "grpo":
        from .grpo import validate_grpo_config as validate_config
    else:
        from .dpo import validate_dpo_config as validate_config

    config = trained.get("config")
    if validate_config(config):
        raise ValueError(f"reload requires the recorded valid immutable {training_kind.upper()} config")
    sft_variant = None
    if training_kind == "sft":
        from .generation import _sft_variant

        sft_variant = _sft_variant(trained, None if fixture else run.get("identity", {}))
        repair_snapshot = path.parent / "repair_inputs"
        if sft_variant == "admitted_single_turn" and (repair_snapshot.exists() or repair_snapshot.is_symlink()):
            raise ValueError("repair SFT snapshot cannot be downgraded to a single-turn artifact")
    if (trained.get("status") != "completed" or trained.get("training_executed") is not True
            or type(trained.get("global_step")) is not int or trained["global_step"] < 1
            or trained.get("test_data_consumed") is not False
            or trained.get("model", {}).get("hub_kernels") is not False
            or trained.get("model", {}).get("attention_implementation") != "sdpa"
            or config[training_kind]["device"] != device or config[training_kind]["dtype"] != dtype):
        raise ValueError("reload needs successful training with the same dtype/device/backend")
    model_root = path.parent / "model"
    tracked = {path: run_hash}
    if fixture:
        if (device != "cpu" or dtype != "float32"
                or trained.get("evidence_level") != "software_fixture"
                or trained.get("model", {}).get("injected_fixture") is not True):
            raise ValueError("local bases are restricted to explicit CPU software_fixture evidence")
        tracked.update(_check_inventory(model_root, trained.get("model_artifact_sha256")))
        base_descriptor = trained.get("fixture_base", {})
        if not isinstance(base_descriptor, dict) or base_descriptor.get("path") != str(fixture_base.resolve()):
            raise ValueError("fixture base differs from the pre-training recorded local base")
        tracked.update(_check_inventory(fixture_base, base_descriptor.get("files")))
        if base_descriptor.get("sha256") != canonical_sha256(base_descriptor["files"]):
            raise ValueError("fixture base identity mismatch")
        adapter, _ = _read_hashed(model_root / "adapter_config.json")
        if (adapter.get("peft_type") != "LORA" or adapter.get("base_model_name_or_path") != str(fixture_base)):
            raise ValueError("fixture adapter configuration names a different original base")
        if not {"adapter_model.safetensors", "adapter_config.json"}.issubset(trained["model_artifact_sha256"]):
            raise ValueError("fixture requires a safetensors LoRA adapter")
    else:
        if training_kind == "sft":
            from .generation import _adapter_from_run
        elif training_kind == "grpo":
            from .generation import _grpo_adapter_from_run as _adapter_from_run
        else:
            from .generation import _dpo_adapter_from_run as _adapter_from_run

        model_root, _, adapter_tracked = _adapter_from_run(path, config["model"])
        tracked.update(adapter_tracked)
        identity = run.get("identity")
        if (not isinstance(identity, dict) or run.get("run_identity") != canonical_sha256(identity)
                or identity.get("model") != config["model"]
                or not isinstance(identity.get("code_revision"), str)
                or not _COMMIT.fullmatch(identity["code_revision"])):
            raise ValueError(f"successful {training_kind.upper()} launch identity is missing or inconsistent")
        if training_kind == "grpo":
            _validate_grpo_lineage(trained, identity)
        elif training_kind == "dpo":
            _validate_dpo_lineage(trained, identity)
        result_path = path.parent / f"{training_kind}_result.json"
        if result_path.is_symlink():
            raise ValueError("saved training result symlinks are forbidden")
        result, result_hash = _read_hashed(result_path)
        if result != trained:
            raise ValueError("saved training result differs from the successful launch")
        tracked[result_path] = result_hash
        if any(not entry.is_file() and not entry.is_dir() for entry in model_root.rglob("*")):
            raise ValueError("model inventory contains a non-regular file")
    fingerprints = trained["model_artifact_sha256"]
    if trained.get("model_artifact_identity") != canonical_sha256(fingerprints):
        raise ValueError("saved model artifact identity mismatch")
    descriptor = trained.get("reload_probe")
    if not isinstance(descriptor, dict):
        raise ValueError("training did not capture pre-save numerical reload probes")
    binding = {key: value for key, value in descriptor.items() if key != "binding_sha256"}
    if (type(descriptor.get("schema_version")) is not int or descriptor["schema_version"] != 1
            or descriptor.get("kind") != f"{training_kind}_reload_probe"
            or descriptor.get("binding_sha256") != canonical_sha256(binding)
            or descriptor.get("model_artifact_identity") != trained["model_artifact_identity"]
            or descriptor.get("capture_source") != _CAPTURE_SOURCE
            or descriptor.get("config_sha256") != trained.get("config_sha256")
            or descriptor.get("test_data_consumed") is not False):
        raise ValueError("reload probe/model artifact binding mismatch")
    probe_root = path.parent / "reload_probe"
    files = descriptor.get("files")
    if not isinstance(files, dict) or set(files) != {"inputs.json", "logits.safetensors"}:
        raise ValueError("reload probe requires JSON inputs and safetensors logits only")
    if descriptor.get("files_sha256") != canonical_sha256(files):
        raise ValueError("reload probe file identity mismatch")
    if ((probe_root / "inputs.json").stat().st_size > 2_000_000
            or (probe_root / "logits.safetensors").stat().st_size > 65_536):
        raise ValueError("reload probe files exceed bounded sizes")
    tracked.update(_check_inventory(probe_root, files))
    metadata, _ = _read_hashed(probe_root / "inputs.json")
    _validate_probe(metadata, trained, descriptor, training_kind)
    repair_records = None
    if sft_variant == "repair_final_assistant":
        from .repair_training import validate_repair_training_lineage

        repair_records, repair_tracked = validate_repair_training_lineage(
            path.parent, trained, None if fixture else run["identity"],
        )
        tracked.update(repair_tracked)
        if not isinstance(repair_records, list) or not repair_records:
            raise ValueError("repair SFT reload requires the validated train examples")
        source_records = {record["episode_id"]: record for record in repair_records}
        if len(source_records) != len(repair_records):
            raise ValueError("repair SFT reload source contains duplicate episodes")
        for probe in metadata["probes"]:
            source = source_records.get(probe["episode_id"])
            if source is None or any(source.get(field) != probe[field]
                                     for field in ("episode_id", "task_id", "source_episode_sha256")):
                raise ValueError("repair SFT probe differs from its validated source episode")
    if training_kind == "grpo":
        tracked.update(_grpo_probe_sources(path.parent, trained, metadata))
    elif training_kind == "dpo":
        tracked.update(_dpo_probe_sources(path.parent, trained, metadata))
    return {"run": run, "trained": trained, "metadata": metadata, "tracked": tracked,
            "model_root": model_root, "probe_root": probe_root, "fixture_base": fixture_base,
            "run_sha256": run_hash, "sft_variant": sft_variant, "repair_records": repair_records}


def _verify_repair_probe_tokens(plan: dict, tokenizer: Any) -> None:
    """Rebuild full repair inputs and final-assistant masks with the saved tokenizer.

    The numerical probe remains a bounded persistence diagnostic. It need not
    reach the final target; full sequence and label hashes independently bind
    that diagnostic to the actual multi-turn supervised training example.
    """
    from .repair_sft import prepare_repair_sft_rows

    records = plan.get("repair_records")
    if not isinstance(records, list) or not records:
        raise ValueError("repair SFT tokenizer reconstruction requires validated train records")
    prepared, _ = prepare_repair_sft_rows(records, tokenizer, plan["trained"]["config"]["sft"]["max_length"])
    by_episode = {record["episode_id"]: row for record, row in zip(records, prepared, strict=True)}
    for probe in plan["metadata"]["probes"]:
        row = by_episode.get(probe["episode_id"])
        if row is None:
            raise ValueError("repair SFT probe episode is absent from reconstructed train records")
        sequence, labels = row["input_ids"], row["labels"]
        context = sequence[:min(len(sequence) - 1, _MAX_CONTEXT)]
        if (canonical_sha256(sequence) != probe["source_sequence_sha256"]
                or canonical_sha256(labels) != probe["source_labels_sha256"]
                or len(sequence) != probe["source_sequence_length"]
                or context != probe["input_ids"]
                or sequence[len(context)] != probe["target_token_id"]):
            raise ValueError("repair SFT probe full tokens, labels or bounded prefix differ from the saved tokenizer")


def _load_and_compare(plan: dict, device: str, dtype: str) -> dict:
    metadata, trained = plan["metadata"], plan["trained"]
    if metadata["capture_process_instance"] == _PROCESS_INSTANCE:
        raise RuntimeError("reload must run in a new interpreter, independent of training")
    # Set BEFORE the first Transformers import/load, including offline fixtures.
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    from .sft import _environment_versions

    environment = _environment_versions()
    if any(environment[name] != trained.get("environment_versions", {}).get(name)
           for name in environment):
        raise RuntimeError("reload package versions differ from the probe capture runtime")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise RuntimeError("reload supports one inference worker")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for reload but unavailable")
        if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bfloat16 requested but unsupported")
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(2)
    torch.set_float32_matmul_precision(metadata["runtime"]["float32_matmul_precision"])
    precision = torch.float32 if dtype == "float32" else torch.bfloat16
    model_config = trained["config"]["model"]
    source = str(plan["fixture_base"]) if plan["fixture_base"] is not None else model_config["id"]
    load_options = {"local_files_only": True} if plan["fixture_base"] is not None else {
        "revision": model_config["revision"],
    }
    started = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        source, **load_options, trust_remote_code=False, dtype=precision,
        use_safetensors=True, use_kernels=False, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(
        base, str(plan["model_root"]), local_files_only=True,
        is_trainable=False, use_safetensors=True,
    )
    # Preserve saved LoRA dtypes: .to(dtype=...) would silently round fp32 adapters
    # in a bf16 base and defeat a faithful persistence check.
    model.to(device=device)
    model.eval()
    if model.use_kernels or model.config._attn_implementation != "sdpa":
        raise RuntimeError("reloaded model enabled Hub kernels or changed attention backend")
    tokenizer_class = PreTrainedTokenizerFast if plan["fixture_base"] is not None else AutoTokenizer
    tokenizer = tokenizer_class.from_pretrained(
        str(plan["model_root"]), local_files_only=True, trust_remote_code=False,
    )
    template = tokenizer.get_chat_template()
    if (not isinstance(template, str)
            or hashlib.sha256(template.encode("utf-8")).hexdigest() != metadata["chat_template_sha256"]):
        raise RuntimeError("saved tokenizer chat template differs from training")
    if plan.get("sft_variant") == "repair_final_assistant":
        _verify_repair_probe_tokens(plan, tokenizer)
    parameters = dict(model.named_parameters())
    for name, digest in metadata["trainable_parameter_sha256"].items():
        if name not in parameters:
            raise RuntimeError("reloaded adapter is missing a trained parameter")
        parameter = parameters[name]
        details = metadata["trainable_parameter_metadata"][name]
        if (list(parameter.shape) != details["shape"] or str(parameter.dtype) != details["dtype"]
                or _tensor_sha256(parameter) != digest):
            raise RuntimeError("reloaded adapter parameter bytes/shape/dtype differ from final training")
    loading_seconds = time.perf_counter() - started
    saved = load_file(str(plan["probe_root"] / "logits.safetensors"), device="cpu")
    if set(saved) != {probe["tensor_key"] for probe in metadata["probes"]}:
        raise RuntimeError("saved probe tensor inventory differs from metadata")
    comparisons = []
    tolerance = _TOLERANCES[dtype]
    comparison_started = time.perf_counter()
    for probe in metadata["probes"]:
        reference = saved[probe["tensor_key"]]
        if (reference.dtype != torch.float32 or reference.shape != (len(probe["logit_token_ids"]),)
                or not torch.isfinite(reference).all().item()):
            raise RuntimeError("saved probe tensor shape/dtype/values are invalid")
        full = _last_logits(model, probe["input_ids"], device, dtype)
        if len(full) != probe["vocab_size"]:
            raise RuntimeError("reloaded vocabulary differs from the training probe")
        actual = full[probe["logit_token_ids"]]
        difference = (actual - reference).abs()
        allowed = tolerance["atol"] + tolerance["rtol"] * reference.abs()
        comparisons.append({
            "sample_id": probe["sample_id"], "split": "train",
            "input_tokens": len(probe["input_ids"]), "selected_logits": reference.numel(),
            "max_absolute_error": difference.max().item(),
            "max_relative_error": (difference / reference.abs().clamp_min(1e-12)).max().item(),
            "tolerance_violations": int((difference > allowed).sum().item()),
        })
    if device == "cuda":
        torch.cuda.synchronize()
    result = {
        "numerical_match": all(row["tolerance_violations"] == 0 for row in comparisons),
        "max_absolute_error": max(row["max_absolute_error"] for row in comparisons),
        "max_relative_error": max(row["max_relative_error"] for row in comparisons),
        "tolerances": tolerance, "comparison": comparisons,
        "trainable_parameter_bytes_match": True,
        "trainable_parameter_tensor_count": len(metadata["trainable_parameter_sha256"]),
        "trainable_parameter_count": sum(parameters[name].numel()
                                          for name in metadata["trainable_parameter_sha256"]),
        "trainable_parameter_identity": metadata["trainable_parameter_identity"],
        "model_artifact_identity": trained["model_artifact_identity"],
        "probe_binding_sha256": trained["reload_probe"]["binding_sha256"],
        "model": model_config, "runtime": metadata["runtime"], "environment_versions": environment,
        "independent_process": True, "capture_process_id": metadata["capture_process_id"],
        "verification_process_id": os.getpid(),
        "capture_process_instance": metadata["capture_process_instance"],
        "verification_process_instance": _PROCESS_INSTANCE,
        "wall_seconds": {"loading_and_parameter_check": loading_seconds,
                         "probe_comparison": time.perf_counter() - comparison_started},
        "gpu_memory": {"measured": device == "cuda",
                       "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
                       "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None},
    }
    if plan.get("sft_variant") is not None:
        result["sft_variant"] = plan["sft_variant"]
    if plan.get("sft_variant") == "repair_final_assistant":
        result["repair_token_reconstruction_verified"] = True
    return result


def _protect_output(path: Path, output: Path, fixture_base: Path | None) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError("reload output report must be a fresh path")
    for directory in (path.parent / "model", path.parent / "reload_probe", path.parent / "repair_inputs", fixture_base):
        if directory is not None and output.resolve().is_relative_to(directory.resolve()):
            raise ValueError("reload report must stay outside immutable input artifacts")


def _worker(path: Path, output: Path, device: str, dtype: str, fixture_base: Path | None,
            training_kind: str = "sft") -> dict:
    _protect_output(path, output, fixture_base)
    started = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": 1, "kind": f"{training_kind}_reload_verification", "ok": False,
        "status": "validation_failed", "errors": [],
        "evidence_level": "software_fixture" if fixture_base is not None else f"real_data_{training_kind}",
        "model_quality_evaluated": False, "test_data_consumed": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    plan = None
    code_revision = None
    try:
        plan = _preflight(path, device, dtype, fixture_base, training_kind)
        report["training_report_sha256"] = plan["run_sha256"]
        if training_kind == "sft":
            report["sft_variant"] = plan["sft_variant"]
        if fixture_base is None:
            from .cli import code_checkout

            code_revision, dirty = code_checkout()
            if dirty or not _COMMIT.fullmatch(code_revision):
                raise ValueError("production reload requires a clean committed source checkout")
            report["code_revision"] = code_revision
        report["status"] = "running"
        report.update(_load_and_compare(plan, device, dtype))
        if not report["numerical_match"]:
            report["errors"].append("pre-save trained-model logits and saved adapter reload differ")
        report["ok"] = not report["errors"]
        report["status"] = "passed" if report["ok"] else "failed"
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["ok"] = False
        report["status"] = "failed" if report["status"] == "running" else "validation_failed"
    finally:
        if plan is not None:
            changes = _input_changes(plan["tracked"])
            try:
                # Recheck complete inventories too: additions are not in tracked.
                _preflight(path, device, dtype, fixture_base, training_kind)
            except Exception as exc:
                changes.append(f"postflight artifact validation failed: {type(exc).__name__}: {exc}")
            if code_revision is not None:
                try:
                    from .cli import code_checkout

                    head, dirty = code_checkout()
                    if head != code_revision or dirty:
                        changes.append("source checkout changed during reload verification")
                except Exception as exc:
                    changes.append(f"cannot recheck source checkout: {type(exc).__name__}")
            if changes:
                report["errors"].extend(changes)
                report.update(ok=False, status="invalidated")
            report["artifact_inputs_unchanged"] = not changes
        report["total_wall_seconds"] = time.perf_counter() - started
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        _new_json(output, report)
    return report


def _launch(path: Path, output: Path, device: str, dtype: str, fixture_base: Path | None,
            training_kind: str = "sft") -> dict:
    path, output = Path(path).absolute(), Path(output).absolute()
    _protect_output(path, output, fixture_base)
    command = [sys.executable, "-m", "posttrainlab.reload", "--worker", "--input", str(path),
               "--output", str(output), "--device", device, "--dtype", dtype,
               "--training-kind", training_kind]
    if fixture_base is not None:
        command += ["--software-fixture-base", str(Path(fixture_base).absolute())]
    environment = dict(os.environ)
    environment["USE_HUB_KERNELS"] = "NO"
    # Use the same loaded source tree in the new interpreter, independent of CWD.
    source = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = source + (os.pathsep + environment["PYTHONPATH"]
                                          if environment.get("PYTHONPATH") else "")
    if fixture_base is not None:
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    completed = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    if not output.is_file():
        report = {"schema_version": 1, "kind": f"{training_kind}_reload_verification", "ok": False,
                  "status": "failed", "model_quality_evaluated": False, "test_data_consumed": False,
                  "evidence_level": "software_fixture" if fixture_base is not None else f"real_data_{training_kind}",
                  "errors": [f"reload worker exited {completed.returncode} without a report"],
                  "worker_stderr_tail": completed.stderr[-4096:]}
        _new_json(output, report)
        return report
    report, _ = _read_hashed(output)
    if completed.returncode != (0 if report.get("ok") is True else 1):
        raise RuntimeError("reload worker exit code contradicts its persisted report")
    return report


def verify_sft_reload(training_run_path: str | Path, output_path: str | Path, *,
                      device: str = "cuda", dtype: str = "bfloat16") -> dict:
    """Verify successful real SFT in a new interpreter and persist a new report."""
    return _launch(Path(training_run_path), Path(output_path), device, dtype, None)


def verify_fixture_sft_reload(sft_result_path: str | Path, fixture_base_path: str | Path,
                              output_path: str | Path, *, evidence_level: str) -> dict:
    """Offline CPU integration only; this cannot produce real-model evidence."""
    if evidence_level != "software_fixture":
        raise ValueError("the local-base wrapper requires explicit software_fixture evidence")
    return _launch(Path(sft_result_path), Path(output_path), "cpu", "float32", Path(fixture_base_path))


def verify_grpo_reload(training_run_path: str | Path, output_path: str | Path, *,
                       device: str = "cuda", dtype: str = "bfloat16") -> dict:
    """Verify successful real GRPO in a new interpreter against its pre-save model."""
    return _launch(Path(training_run_path), Path(output_path), device, dtype, None, "grpo")


def verify_fixture_grpo_reload(grpo_result_path: str | Path, fixture_base_path: str | Path,
                               output_path: str | Path, *, evidence_level: str) -> dict:
    """Explicit offline CPU integration; never an admission path for production."""
    if evidence_level != "software_fixture":
        raise ValueError("the local-base wrapper requires explicit software_fixture evidence")
    return _launch(Path(grpo_result_path), Path(output_path), "cpu", "float32", Path(fixture_base_path), "grpo")


def verify_dpo_reload(training_run_path: str | Path, output_path: str | Path, *,
                      device: str = "cuda", dtype: str = "bfloat16") -> dict:
    """Verify a real DPO adapter against probes from its actual preference loss inputs."""
    return _launch(Path(training_run_path), Path(output_path), device, dtype, None, "dpo")


def verify_fixture_dpo_reload(dpo_result_path: str | Path, fixture_base_path: str | Path,
                              output_path: str | Path, *, evidence_level: str) -> dict:
    """Start an independent CPU worker for an explicitly labelled saved DPO fixture."""
    if evidence_level != "software_fixture":
        raise ValueError("the local-base wrapper requires explicit software_fixture evidence")
    return _launch(Path(dpo_result_path), Path(output_path), "cpu", "float32", Path(fixture_base_path), "dpo")


def validate_sft_reload_evidence(training_run_path: str | Path,
                                 report_path: str | Path) -> tuple[dict, dict[Path, str]]:
    """Bind a downstream stage to successful, still-current production evidence.

    This does not load a model or execute a numerical check again. It validates
    the original check's report and all recorded model/probe bytes. The caller
    must retain/recheck the returned tracked hashes after its own invocation,
    and rerun this helper to detect files added to complete artifact inventories.
    """
    return _validate_reload_evidence(training_run_path, report_path, "sft")


def validate_grpo_reload_evidence(training_run_path: str | Path,
                                  report_path: str | Path) -> tuple[dict, dict[Path, str]]:
    """Validate a real GRPO reload report and all current model/probe/rollout bytes."""
    return _validate_reload_evidence(training_run_path, report_path, "grpo")


def validate_dpo_reload_evidence(training_run_path: str | Path,
                                 report_path: str | Path) -> tuple[dict, dict[Path, str]]:
    """Validate real DPO reload evidence, including consumed-pair and frozen-SFT lineage."""
    return _validate_reload_evidence(training_run_path, report_path, "dpo")


def validate_fixture_sft_reload_evidence(sft_result_path: str | Path, fixture_base_path: str | Path,
                                         report_path: str | Path, *, evidence_level: str) -> tuple[dict, dict[Path, str]]:
    """Admit actual saved CPU SFT into an explicitly labelled fixture integration only."""
    if evidence_level != "software_fixture":
        raise ValueError("the local-base wrapper requires explicit software_fixture evidence")
    return _validate_reload_evidence(sft_result_path, report_path, "sft", Path(fixture_base_path).absolute())


def validate_fixture_dpo_reload_evidence(dpo_result_path: str | Path, fixture_base_path: str | Path,
                                         report_path: str | Path, *, evidence_level: str) -> tuple[dict, dict[Path, str]]:
    """CPU DPO integration only; cannot relabel fixture artifacts as pretrained evidence."""
    if evidence_level != "software_fixture":
        raise ValueError("the local-base wrapper requires explicit software_fixture evidence")
    return _validate_reload_evidence(dpo_result_path, report_path, "dpo", Path(fixture_base_path).absolute())


def validate_fixture_grpo_reload_evidence(grpo_result_path: str | Path, fixture_base_path: str | Path,
                                          report_path: str | Path, *, evidence_level: str) -> tuple[dict, dict[Path, str]]:
    """CPU software integration only; preserve explicit fixture provenance downstream."""
    if evidence_level != "software_fixture":
        raise ValueError("the local-base wrapper requires explicit software_fixture evidence")
    return _validate_reload_evidence(grpo_result_path, report_path, "grpo", Path(fixture_base_path).absolute())


def _validate_reload_evidence(training_run_path: str | Path, report_path: str | Path,
                              training_kind: str, fixture_base: Path | None = None) -> tuple[dict, dict[Path, str]]:
    path, report_path = Path(training_run_path).absolute(), Path(report_path).absolute()
    if report_path.is_symlink():
        raise ValueError("reload evidence report symlinks are forbidden")
    report, report_hash = _read_hashed(report_path)
    if (type(report.get("schema_version")) is not int or report["schema_version"] != 1
            or report.get("kind") != f"{training_kind}_reload_verification"
            or report.get("ok") is not True or report.get("status") != "passed"
            or report.get("evidence_level") != ("software_fixture" if fixture_base is not None else f"real_data_{training_kind}")
            or report.get("errors") != [] or report.get("model_quality_evaluated") is not False
            or report.get("test_data_consumed") is not False
            or any(report.get(field) is not True for field in (
                "independent_process", "numerical_match", "trainable_parameter_bytes_match",
                "artifact_inputs_unchanged"))
            or (fixture_base is None and (not isinstance(report.get("code_revision"), str)
                                         or not _COMMIT.fullmatch(report["code_revision"])))):
        raise ValueError("downstream initialization requires passed independent reload evidence of the correct kind")
    runtime = report.get("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("reload evidence lacks its numerical runtime")
    plan = _preflight(path, runtime.get("device"), runtime.get("dtype"), fixture_base, training_kind)
    trained, metadata = plan["trained"], plan["metadata"]
    if training_kind == "sft":
        if report.get("sft_variant", "admitted_single_turn") != plan["sft_variant"]:
            raise ValueError("SFT reload report variant differs from its current training artifact")
        if (plan["sft_variant"] == "repair_final_assistant"
                and report.get("repair_token_reconstruction_verified") is not True):
            raise ValueError("repair SFT reload requires saved-tokenizer reconstruction evidence")
    if (report.get("training_report_sha256") != plan["run_sha256"]
            or report.get("model_artifact_identity") != trained["model_artifact_identity"]
            or report.get("probe_binding_sha256") != trained["reload_probe"]["binding_sha256"]
            or report.get("trainable_parameter_identity") != metadata["trainable_parameter_identity"]
            or report.get("model") != trained["config"]["model"]
            or runtime != metadata["runtime"]
            or report.get("tolerances") != _TOLERANCES[runtime["dtype"]]
            or report.get("environment_versions") != trained.get("environment_versions")
            or report.get("capture_process_instance") != metadata["capture_process_instance"]
            or report.get("capture_process_id") != metadata["capture_process_id"]
            or report.get("verification_process_instance") == metadata["capture_process_instance"]
            or not isinstance(report.get("verification_process_instance"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", report["verification_process_instance"])):
        raise ValueError("reload evidence differs from the current training artifact/probe/runtime identity")
    comparisons = report.get("comparison")
    if not isinstance(comparisons, list) or len(comparisons) != len(metadata["probes"]):
        raise ValueError("reload evidence has incomplete numerical comparisons")
    for probe, comparison in zip(metadata["probes"], comparisons):
        if (not isinstance(comparison, dict) or comparison.get("sample_id") != probe["sample_id"]
                or comparison.get("split") != "train"
                or comparison.get("input_tokens") != len(probe["input_ids"])
                or comparison.get("selected_logits") != len(probe["logit_token_ids"])
                or type(comparison.get("tolerance_violations")) is not int
                or comparison["tolerance_violations"] != 0):
            raise ValueError("reload evidence does not cover every original train probe")
        for field in ("max_absolute_error", "max_relative_error"):
            value = comparison.get(field)
            try:
                valid = type(value) in (int, float) and value >= 0 and math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("reload evidence contains an invalid numerical error")
    for field in ("max_absolute_error", "max_relative_error"):
        if report.get(field) != max(item[field] for item in comparisons):
            raise ValueError("reload evidence numerical summary differs from its probes")
    tracked = {**plan["tracked"], report_path: report_hash}
    if _input_changes(tracked):
        raise ValueError("reload evidence changed during downstream validation")
    identity = {
        "reload_report_sha256": report_hash,
        "training_report_sha256": plan["run_sha256"],
        "model_artifact_identity": trained["model_artifact_identity"],
        "probe_binding_sha256": trained["reload_probe"]["binding_sha256"],
        "trainable_parameter_identity": metadata["trainable_parameter_identity"],
        "verification_code_revision": report.get("code_revision"),
        "runtime": dict(runtime),
    }
    if training_kind == "sft":
        identity["sft_variant"] = plan["sft_variant"]
        if plan["sft_variant"] == "repair_final_assistant":
            identity["repair_token_reconstruction_verified"] = True
    return identity, tracked


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), required=True)
    parser.add_argument("--software-fixture-base", type=Path)
    parser.add_argument("--training-kind", choices=("sft", "grpo", "dpo"), default="sft")
    args = parser.parse_args()
    report = _worker(args.input, args.output, args.device, args.dtype, args.software_fixture_base, args.training_kind)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
