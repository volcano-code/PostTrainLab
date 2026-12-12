"""Recount the published counts using only the Python standard library."""

import csv
import json
import math
from pathlib import Path
import unittest

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence/phase3_6-fp32-2026-12-13"


class PublishedCounts(unittest.TestCase):
    def setUp(self):
        self.summary = json.loads((EVIDENCE / "summary.json").read_bytes())

    def test_dev_costs_and_matched_changes(self):
        with (EVIDENCE / "dev.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 42)
        self.assertEqual(len({r["task_id"] for r in rows}), 42)
        for name in ("base", "sft", "dpo", "grpo"):
            info = self.summary["dev"][name]
            hits = sum(r[name] == "passed" for r in rows)
            self.assertEqual(hits, info["correct"])
            self.assertEqual(hits / 42, info["rate"])
            self.assertEqual(sum(int(r[name + "_tokens"]) for r in rows), info["tokens"])
        for name in ("base_vs_sft", "sft_vs_dpo", "sft_vs_grpo"):
            a, b = name.split("_vs_")
            v = self.summary["contrasts"][name]
            gains = sum(r[a] != "passed" and r[b] == "passed" for r in rows)
            losses = sum(r[a] == "passed" and r[b] != "passed" for r in rows)
            self.assertEqual((gains, losses), (v["right_wins"], v["right_losses"]))
            n = gains + losses
            prob = min(1, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / (2**n))
            self.assertEqual(prob, v["mcnemar_exact_two_sided_p"])
            self.assertGreaterEqual(v["holm_p"], prob)
            self.assertLessEqual(v["holm_p"], 1.0)

    def test_training_counts_stay_separate(self):
        p = self.summary["preferences"]
        hist = p["passed_histogram"]
        self.assertEqual(119, sum(hist))
        self.assertEqual(476, p["candidate_count"])
        self.assertEqual(p["sampled_passes"], sum(i * n for i, n in enumerate(hist)))
        self.assertEqual(p["pair_count"], sum(hist[1:-1]))
        self.assertFalse(p["fixture"] or p["on_policy_grpo_evaluated"])
        dpo = self.summary["training"]["dpo"]
        self.assertLessEqual(dpo["unique_pairs"], p["pair_count"])
        self.assertEqual(dpo["pair_exposures"], dpo["recomputed_sigmoid_losses"])
        g = self.summary["training"]["grpo"]
        self.assertEqual(len(g["passes_by_batch"]), g["steps"])
        self.assertEqual(g["mixed_groups"], sum(0 < x < 8 for x in g["passes_by_batch"]))
        self.assertEqual(g["verified_rollouts"], g["steps"] * 8)
        self.assertEqual(sum(g["passes_by_batch"]), g["online_rewards"])
        self.assertLessEqual(g["active_advantage_tokens"], g["active_loss_tokens"])
