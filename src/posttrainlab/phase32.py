"""Offline preregistration for the pinned single-device Phase 3.2 study.

No dataset rows, model weights, hardware probes or training dependencies are
needed. The input set is locked before following any paths in the study.
"""

from __future__ import annotations

from pathlib import Path

from .code_eval import validate_eval_protocol
from .dpo import validate_dpo_config
from .experiment import validate_experiment_config
from .generation import validate_generation_config
from .gpu_canary import canary_config
from .grpo import validate_grpo_config
from .preferences import validate_preference_config
from .provenance import canonical_sha256, file_sha256
from .repair_data import validate_repair_protocol
from .training_run import _admitted_splits, _read_hashed


STUDY_PATH = "configs/phase32_study.json"
# A changed hypothesis, arm, dataset or configuration needs a reviewed new study ID.
STUDY_ID = "08c920dfff496265aacd5f0dd4f2bf0f12d5f3164307f8bcd7f3d8d61d1887ee"


def _load_inputs(root: Path) -> tuple[dict, dict, dict]:
    def checked(relative: str) -> Path:
        path = root / relative
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"{relative} must be a regular file without symlinks")
        return path

    study, study_hash = _read_hashed(checked(STUDY_PATH))
    if canonical_sha256(study) != STUDY_ID:
        raise ValueError("Phase 3.2 study differs from its frozen identity")
    inputs = {}
    hashes = {STUDY_PATH: study_hash}
    for relative, expected in study["inputs_sha256"].items():
        path = checked(relative)
        if path.suffix == ".json":
            inputs[path.name], digest = _read_hashed(path)
        else:
            digest = file_sha256(path)
        if digest != expected:
            raise ValueError(f"{relative} differs from the frozen study")
        hashes[relative] = digest
    return study, inputs, hashes


def build_plan(root: Path) -> dict:
    """Estimate sequence and output-token ceilings, excluding the canary."""
    root = root.resolve()
    study, inputs, hashes = _load_inputs(root)
    admission = inputs["mbpp-admission-2026-12-03.json"]
    # Checks only the declaration, internal hash and distinct split paths.
    splits = _admitted_splits(admission, root / "datasets/mbpp_sanitized_v1")
    counts = {name: split["records"] for name, split in splits.items()}
    train, dev, test = counts["train"], counts["dev"], counts["test"]
    pilot = inputs["qwen35_2b_posttrain_experiment.json"]
    baseline = inputs["qwen35_2b_sft_experiment.json"]
    evaluation = inputs[pilot["eval_protocol"]]
    generation = inputs[pilot["generation_config"]]
    preference = inputs[pilot["preference_config"]]
    dpo = inputs[pilot["dpo_config"]]
    grpo = inputs[pilot["grpo_config"]]
    repair = inputs["mbpp_repair_v1.json"]
    repair_generation = inputs["qwen35_2b_repair_generation.json"]
    canary = canary_config(inputs[pilot["sft_config"]])
    for validate, config in (
        (validate_experiment_config, baseline), (validate_experiment_config, pilot),
        (validate_eval_protocol, evaluation), (validate_repair_protocol, repair),
        (validate_generation_config, generation), (validate_generation_config, repair_generation),
        (validate_preference_config, preference), (validate_dpo_config, dpo),
        (validate_grpo_config, grpo),
    ):
        errors = validate(config)
        if errors:
            raise ValueError("; ".join(errors))
    if (pilot["split"] != study["pilot_split"] or
            any(pilot[k] != baseline[k] for k in baseline if k != "name")):
        raise ValueError("both dev pilots must share the same base and SFT inputs")
    if any(config["model"] != generation["model"] for config in (preference, dpo, grpo, repair_generation)):
        raise ValueError("the policy checkpoints differ")
    if any(canary["model"][k] != v for k, v in generation["model"].items()):
        raise ValueError("the canary checkpoint differs from the pilot")
    if generation["generation"] != evaluation["generation"]:
        raise ValueError("the frozen single-turn decoding protocol differs")
    if (repair_generation["generation"]["max_new_tokens"] != repair["max_new_tokens_per_turn"]
            or repair_generation["generation"]["max_prompt_tokens"] != repair["max_prompt_tokens"]
            or repair["feedback_policy"] != study["primary"]["B"]):
        raise ValueError("the repair protocol differs from the declared comparison")

    def bound(sequences: int, cap: int) -> dict:
        return {"sequences": sequences, "output_tokens": sequences * cap}

    sample, rl = preference["sampling"], grpo["grpo"]
    single_cap = generation["generation"]["max_new_tokens"]
    turns, turn_cap = repair["max_turns"], repair["max_new_tokens_per_turn"]
    if turns * turn_cap != repair["max_generated_tokens"]:
        raise ValueError("this study requires a full per-turn token budget")
    rl_batch = rl["batch_size"] * rl["gradient_accumulation_steps"]
    groups = rl_batch // rl["num_generations"]
    if train % groups:
        raise ValueError("the GRPO sampler would drop a partial train batch")
    policies = len(study["single_turn"]["policies"])
    bounds = {
        "base_sft_dev": bound(dev * 2, single_cap),
        "base_sft_test": bound(test * 2, single_cap),
        "four_policy_dev": bound(dev * policies, single_cap),
        "preference_collection": bound(train * sample["samples_per_task"], sample["max_new_tokens"]),
        "grpo_sampling": bound(rl["max_steps"] * rl_batch, rl["max_completion_length"]),
        "repair_train": bound(train * turns, turn_cap),
        "paired_dev": bound(dev * (1 + 2 * (turns - 1)), turn_cap),
        "paired_test": bound(test * (1 + 2 * (turns - 1)), turn_cap),
    }
    # The four-policy run includes its own base and SFT. Do not add base_sft_dev again.
    stages = ("four_policy_dev", "preference_collection", "grpo_sampling")
    bounds["four_policy_pilot"] = {
        key: sum(bounds[name][key] for name in stages) for key in ("sequences", "output_tokens")
    }
    report = {
        "schema_version": 1, "kind": "phase32_study_plan", "status": "planned", "ok": True,
        "study_id": STUDY_ID, "inputs_sha256": hashes, "admission_id": admission["manifest_id"],
        "split_counts": counts, "model": canary["model"], "primary": study["primary"],
        "single_turn": study["single_turn"], "stop_rules": study["stop_rules"],
        "canary": {"max_steps": canary["sft"]["max_steps"], "reuse_adapter": False,
                   "config_sha256": canonical_sha256(canary)},
        "training_steps": {name: inputs[pilot[f"{name}_config"]][name]["max_steps"]
                           for name in ("sft", "dpo", "grpo")},
        "grpo_groups": groups * rl["max_steps"], "max_preference_pairs": train,
        "generation_upper_bounds": bounds,
        "scope": "Single GPU. Excludes canary, retries, prompts, grading and optimizer compute. "
                 "Shared first actions counted once. No claim of equal training cost or model fit.",
        "test_contents_opened": False, "gpu_compatibility_verified": False,
        "training_executed": False, "model_quality_evaluated": False,
    }
    report["plan_id"] = canonical_sha256(report)
    return report
