"""Freeze the two matched designs before starting any optimization."""

import argparse
import datetime
from pathlib import Path
from posttrainlab.provenance import file_sha256
from posttrainlab.cli import code_checkout
from posttrainlab.code_eval import _write_json
from scripts.check_phase36_precision import profile, require


def initialize(r, old, admission):
    revision, dirty = code_checkout()
    require(revision and not dirty, "dirty revision")
    p = dict(
        created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        sft_revision=revision,
        sft_seeds=[20261203, 20261213, 20261223],
        sft_rates=dict(standard=1e-4, lower=2.5e-5),
        grpo_seeds=[20261204, 20261214],
        sft="Three matched seeds from checkpoint, 16 steps each, change only peak learning rate. New runs in both arms. Record exposure order, target count, missing imports and runtime errors.",
        grpo="Phase 3.6 SFT origin, uniform TRAIN vs 49 TRAIN tasks with mixed rewards from frozen 119x4, 16 x 8 online per seed. Reuse Phase 3.6 first uniform seed. Primary signal = nonzero gradient steps, also report active advantage tokens per 1k generated and actual cost including screening separately.",
        preference="Replay four sequential draws per TRAIN prompt, stop at first mixed reward, spend up to savings on one additional draw per constant-reward prompt in bundle order, seed 20261205. Total cap 476. Never use DEV. Record token budget separately.",
        dev="Same 42 DEV once per final adapter, greedy 512, frozen Base from 3.6, no TEST. SFT endpoint mean paired change in pass@1, per-seed wins, losses and paired task bootstrap with seeds kept together. GRPO DEV secondary. No checkpoint search or promotion.",
        sources={
            name: file_sha256(old / name)
            for name in [
                "sft/training_run.json",
                "preferences/preference_manifest.json",
                "dev/bundle_manifest.json",
                "rl_bundle/rl_manifest.json",
                "grpo/training_run.json",
                "base_evaluation/evaluation_manifest.json",
            ]
        },
        admission=file_sha256(admission),
        configs={},
    )
    for family, seeds, arms in [
        ("sft", p["sft_seeds"], p["sft_rates"]),
        ("grpo", p["grpo_seeds"], ["uniform", "mixed"]),
    ]:
        for seed in seeds:
            for name in arms:
                sub = r / f"{name}_{seed}"
                sub.mkdir(parents=True)
                config = profile("sft_pilot" if family == "sft" else "grpo_train")
                config[family]["seed"] = seed
                if family == "sft":
                    config["sft"]["learning_rate"] = p["sft_rates"][name]
                if name == "mixed":
                    config["mixed_train_preferences"] = {
                        "manifest": str(old / "preferences/preference_manifest.json"),
                        "sha256": p["sources"]["preferences/preference_manifest.json"],
                    }
                _write_json(sub / "train.json", config)
                gen = profile("generation")
                gen[family + "_run"] = str(sub / family / "training_run.json")
                gen[family + "_reload"] = str(sub / family / "reload_verification.json")
                _write_json(sub / "generate.json", gen)
                p["configs"][sub.name] = file_sha256(sub / "train.json")
    _write_json(r / "plan.json", p)
    print(file_sha256(r / "plan.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "admission"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    initialize(a.root.resolve(), a.previous.resolve(), a.admission)
