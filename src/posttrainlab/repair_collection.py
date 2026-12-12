"""Bind a loaded TRAIN repair run to the frozen corpus and verified Phase 3.2 SFT."""

from __future__ import annotations

import tempfile
from pathlib import Path

from .generation import _generation_adapter
from .phase32 import _load_inputs
from .provenance import canonical_sha256
from .rl_data import prepare_rl_tasks
from .training_run import _input_changes, _read_hashed

_ROOT = Path(__file__).resolve().parents[2]
_ADMISSION = "evidence/mbpp-admission-2026-12-03.json"


def _rebuild_source(admission: Path, protocol: Path, snapshot: Path) -> tuple[dict, dict[Path, str]]:
    """Reproduce both prompts and private TRAIN verifiers, not just task IDs."""
    with tempfile.TemporaryDirectory(prefix="repair-collection-") as folder:
        source = prepare_rl_tasks(admission, protocol, Path(folder) / "source")
    if source.get("ok") is not True:
        raise ValueError("cannot rebuild admitted TRAIN inputs")
    saved, digest = _read_hashed(snapshot)
    if canonical_sha256(saved) != canonical_sha256(source):
        raise ValueError("collector snapshot differs from rebuilt TRAIN tasks or verifiers")
    tracked = {
        admission: source["admission_sha256"],
        admission.parent / "train.jsonl": source["source_split_sha256"],
        admission.parent / "verifiers/train.jsonl": source["source_verifiers_sha256"],
        snapshot: digest,
        **{snapshot.parent / name: info["sha256"] for name, info in source["files"].items()},
    }
    return source, tracked


def _exposures(trainer: dict, task_ids: list[str], schedule: dict) -> dict[str, int]:
    steps = schedule["max_steps"]
    batches = steps * schedule["gradient_accumulation_steps"]
    examples = batches * schedule["batch_size"]
    counts = trainer["cost"]["example_exposures"]["train"]
    consumed = trainer["consumed_ids"]["train"]
    forwards = trainer["cost"]["forwards"]["train"]
    if (type(trainer["global_step"]) is not int or trainer["global_step"] != steps
            or trainer["admitted_ids"]["train"] != task_ids
            or not isinstance(counts, dict) or len(counts) != examples
            or not all(type(n) is int and n == 1 for n in counts.values())
            or not isinstance(consumed, list) or len(consumed) != examples
            or set(consumed) != counts.keys() or not counts.keys() <= set(task_ids)
            or any(type(forwards[k]) is not int for k in
                   ("examples", "batches", "input_tokens", "supervised_tokens"))
            or forwards["examples"] != examples or forwards["batches"] != batches
            or not 0 < forwards["supervised_tokens"] <= forwards["input_tokens"]):
        raise ValueError("SFT TRAIN exposures do not match the pinned optimizer schedule or task set")
    return dict(counts)


def _check_policy(policy: dict, config: dict, digest: str, adapter: dict) -> None:
    expected = {
        "kind": "huggingface", "training_stage": "sft", "config_sha256": digest,
        "model_id": config["model"]["id"], "model_revision": config["model"]["revision"],
        "runtime": config["runtime"], "generation_config": config["generation"],
        "adapter": adapter, "chat_template_sha256": adapter["chat_template_sha256"],
    }
    if canonical_sha256({k: policy.get(k) for k in expected}) != canonical_sha256(expected):
        raise ValueError("collector policy differs from the verified SFT adapter or generation config")


def validate_collector(
    run: dict, config_path: Path, admission_path: Path, run_path: Path,
) -> tuple[dict[str, int], dict[Path, str]]:
    """Return positive TRAIN exposures and file hashes for the caller's postflight.

    The caller first validates the complete run with load_repair_run. Only the
    pinned admission declaration is needed for held-out split identities.
    """
    _, inputs, hashes = _load_inputs(_ROOT)
    tracked = {_ROOT / name: sha for name, sha in hashes.items()}
    admission_path, config_path, run_path = (
        Path(p).absolute() for p in (admission_path, config_path, run_path))
    if _read_hashed(admission_path)[1] != hashes[_ADMISSION]:
        raise ValueError("TRAIN admission differs from the frozen Phase 3.2 study")
    if (run.get("split") != "train" or run.get("train_only") is not True
            or run.get("fixture") is not False or run.get("task_count") != 119
            or run.get("protocol_sha256") != canonical_sha256(inputs["mbpp_repair_v1.json"])):
        raise ValueError("expected the complete real TRAIN population and frozen repair protocol")
    source, data_files = _rebuild_source(
        admission_path, _ROOT / "configs/mbpp_code_eval_v1.json",
        run_path.parent / "bundle/source/rl_manifest.json")
    if (source["admission_sha256"] != hashes[_ADMISSION]
            or source["task_ids"] != run["task_ids"]):
        raise ValueError("collector task order or admission differs from original TRAIN")
    tracked.update(data_files)

    config, tracked[config_path] = _read_hashed(config_path)
    template = {**inputs["qwen35_2b_repair_generation.json"],
                "sft_run": config.get("sft_run"), "sft_reload": config.get("sft_reload")}
    if (not all(isinstance(config.get(k), str) and config[k] for k in ("sft_run", "sft_reload"))
            or canonical_sha256(config) != canonical_sha256(template)):
        raise ValueError("collector requires the pinned repair configuration and SFT reload")
    _, adapter, artifacts = _generation_adapter(config, config_path)
    if (not adapter or adapter.get("training_method") != "sft"
            or adapter.get("sft_variant") != "admitted_single_turn"):
        raise ValueError("collector requires a verified single-turn SFT adapter")
    tracked.update(artifacts)
    _check_policy(run["policy_identity"], config, tracked[config_path], adapter)

    training_path = config_path.parent / config["sft_run"]
    launch, digest = _read_hashed(training_path)
    snapshot = training_path.parent.parent / "configs/sft_config.json"
    saved, tracked[snapshot] = _read_hashed(snapshot)
    pilot_hash = canonical_sha256(inputs["qwen35_2b_sft_pilot.json"])
    identity, trainer = launch["identity"], launch["trainer_result"]
    if (digest != adapter["sft_run_sha256"] or launch["run_identity"] != canonical_sha256(identity)
            or identity["code_revision"] != adapter["reload_verification"]["verification_code_revision"]
            or identity["config_sha256"] != tracked[snapshot] or canonical_sha256(saved) != pilot_hash
            or canonical_sha256(trainer["config"]) != pilot_hash or trainer["config_sha256"] != pilot_hash
            or identity["admission_id"] != source["admission_id"]
            or identity["admission_sha256"] != source["admission_sha256"]
            or identity["data"]["train"] != {"sha256": source["source_split_sha256"], "records": 119}
            or launch.get("test_contents_opened") is not False or trainer.get("test_data_consumed") is not False
            or trainer.get("gpu_validated") is not True or trainer.get("train_objective") != "admitted_single_turn"):
        raise ValueError("collector SFT differs from the pinned training evidence")
    exposures = _exposures(trainer, source["task_ids"], saved["sft"])
    if _input_changes(tracked):
        raise ValueError("collector inputs changed during verification")
    return exposures, tracked
