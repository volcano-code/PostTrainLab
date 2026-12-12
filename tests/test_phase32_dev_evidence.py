"""Recount the published paired outcomes, without model outputs or reserved assertions."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from posttrainlab.code_eval import _self_hash
from posttrainlab.comparison import _mcnemar_exact
from posttrainlab.phase32 import build_plan


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/phase3_2-dev-2026-12-12"


class PublishedDevTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((EVIDENCE / "replay.json").read_text())
        cls.analysis = json.loads((EVIDENCE / "analysis.json").read_text())
        with (EVIDENCE / "outcomes.csv").open(encoding="utf-8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_fixed_inputs_and_complete_coverage(self):
        _self_hash(self.analysis, "manifest_id")
        plan = build_plan(ROOT)
        self.assertEqual(self.summary["study_id"], plan["study_id"])
        self.assertEqual(self.analysis["study_id"], plan["study_id"])
        self.assertEqual(self.summary["split"], "dev")
        self.assertEqual(self.summary["task_count"], plan["split_counts"]["dev"])
        self.assertEqual(len(self.rows), self.summary["task_count"])
        self.assertEqual(len({r["task_id"] for r in self.rows}), len(self.rows))
        for policy in ("base", "sft"):
            actual = self.analysis["policies"][policy]
            self.assertEqual(Counter(row[policy] for row in self.rows), actual["status_counts"])
            self.assertEqual(sum(int(r[policy + "_tokens"]) for r in self.rows),
                             actual["completion_tokens_including_eos"])

    def test_paired_contingency_tables(self):
        for key, a, b, delta in (("single_turn", "base", "sft", "pass_at_1_difference"),
                                 ("paired_repair", "A", "B", "success_rate_difference")):
            summary = self.summary[key]
            cells = Counter((row[a] == "passed", row[b] == "passed") for row in self.rows)
            wins, losses = cells[False, True], cells[True, False]
            self.assertEqual((wins, losses, cells[True, True], cells[False, False]), tuple(
                summary[k] for k in ("right_wins", "right_losses", "both_pass", "both_fail")))
            self.assertAlmostEqual((wins - losses) / len(self.rows), summary[delta])
            self.assertAlmostEqual(_mcnemar_exact(wins, losses), summary["mcnemar_exact_two_sided_p"])

    def test_branching_recovery_and_shared_cost(self):
        summary = self.summary["paired_repair"]
        failed = [r for r in self.rows if r["first_public"] not in ("passed", "unscored")]
        self.assertEqual(len(failed), summary["first_public_failures"])
        self.assertEqual(Counter(r["first_public"] for r in self.rows), summary["first_public_status_counts"])
        for k, arm in (("left", "A"), ("right", "B")):
            self.assertEqual(summary[k]["recovered"], sum(r[arm] == "passed" for r in failed))
            self.assertEqual(summary[k]["successful_episodes"], sum(r[arm] == "passed" for r in self.rows))
            self.assertEqual(summary[k]["public_pass_final_fail"], sum(r[arm] == "final_failed" for r in self.rows))
        for r in self.rows:
            if r not in failed:
                self.assertEqual(r["A"], r["B"])
        for field in ("generated_tokens", "model_generate_calls", "public_tool_calls", "final_grader_calls"):
            self.assertEqual(sum(int(r[field]) for r in self.rows), summary["physical_cost"][field])
