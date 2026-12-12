"""Independently recount the published Phase 3.7 table and token budgets."""

import csv
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "evidence/phase3_7-ablation-2026-12-13"


class CountsTests(unittest.TestCase):
    def setUp(self):
        self.stats = json.loads((ROOT / "summary.json").read_text())
        with (ROOT / "dev.csv").open(encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

    def test_recount_development_without_counting_seeds_as_new_tasks(self):
        self.assertEqual(len(self.rows), 42)
        self.assertEqual(len({r["task_id"] for r in self.rows}), 42)
        self.assertEqual(len(self.stats["dev"]), 11)
        for name, stat in self.stats["dev"].items():
            self.assertEqual(sum(r[name] == "passed" for r in self.rows), stat["correct"])
            self.assertEqual(sum(int(r[name + "_tokens"]) for r in self.rows), stat["tokens"])
        for method, left, right, seeds in [
            ("sft", "standard", "lower", [20261203, 20261213, 20261223]),
            ("grpo", "uniform", "mixed", [20261204, 20261214]),
        ]:
            c = self.stats["comparisons"][method]
            self.assertEqual(c["n_tasks"], 42)
            delta = 0
            for seed, item in zip(seeds, c["per_seed"], strict=True):
                a, b = f"{left}_{seed}", f"{right}_{seed}"
                wins = [r["task_id"] for r in self.rows if r[b] == "passed" and r[a] != "passed"]
                losses = [r["task_id"] for r in self.rows if r[a] == "passed" and r[b] != "passed"]
                self.assertEqual((item["wins"], item["losses"]), (wins, losses))
                delta += len(wins) - len(losses)
            self.assertAlmostEqual(delta / (42 * len(seeds)), c["delta"])

    def test_separate_candidate_and_token_limits(self):
        p = self.stats["preferences"]
        self.assertEqual(p["fixed_draws"], 476)
        self.assertEqual(p["physical_draws_including_prior"], 476 + p["extra_draws"])
        self.assertLessEqual(p["adaptive_draws"], 476)
        self.assertEqual(p["adaptive_tokens"], p["kept_tokens"] + p["extra_tokens"])
        self.assertLessEqual(p["token_cap_tokens"], p["fixed_tokens"])
        self.assertLessEqual(p["token_cap_pairs"], p["adaptive_pairs"])
        self.assertEqual(p["adaptive_pairs"], p["fixed_pairs"] + len(set(p["new_train_tasks"])))

    def test_recount_mixed_groups_and_weighted_efficiency(self):
        for arm, n in [("mixed", 49), ("uniform", 119)]:
            total = self.stats["online_totals"][arm]
            runs = [self.stats["training"][f"{arm}_{seed}"] for seed in [20261204, 20261214]]
            for t in runs:
                self.assertEqual(len(set(t["tasks"])), 16)
                self.assertEqual(t["pool_size"], n)
                self.assertEqual(t["mixed_groups"], sum(0 < x < 8 for x in t["passes_by_batch"]))
                self.assertEqual(t["online_rewards"], sum(t["passes_by_batch"]))
                self.assertLessEqual(t["nonzero_gradient_steps"], t["mixed_groups"])
            self.assertEqual(total["verified_rollouts"], 256)
            self.assertEqual(
                sum(t["nonzero_gradient_steps"] for t in runs), total["nonzero_gradient_steps"]
            )
            rate = (
                1000
                * sum(t["active_advantage_tokens"] for t in runs)
                / sum(t["generated_tokens"] for t in runs)
            )
            self.assertAlmostEqual(total["per_1000"], rate)
