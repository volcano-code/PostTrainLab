"""Recompute the public TRAIN contrasts and verify the numerical diagnostic artifact."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from posttrainlab.code_eval import _self_hash
from posttrainlab.provenance import file_sha256
from posttrainlab.repair_interventions import branches

ROOT = Path(__file__).resolve().parents[1]/"evidence"
FOLDER = ROOT/"phase3_4-train-2026-12-12"


def flag(row, key):
    return {"True": True, "False": False}[row[key]]


class PublishedTests(unittest.TestCase):
    def test_precision(self):
        p = FOLDER/"precision"
        report = json.loads((p/"cpu-precision.json").read_text())
        self.assertEqual(report["script_sha256"], file_sha256(p/"diagnose.py"))
        self.assertFalse(report["sampling_validated"] or report["gpu_gate_modified"] or report["benchmark_tasks"])
        self.assertEqual(report["cache_tolerances"], dict(rtol=.02, atol=.02))
        for name, rows in report["cases"].items():
            self.assertEqual([row["prefix_length"] for row in rows], [23,24,25])
            for row, decision in zip(rows, report["decisions"], strict=True):
                self.assertEqual(row["logits"]["top1"], [decision, decision])
                self.assertEqual(row["logits"]["n_errors"] == 0, name == "fp32")
                delta = row["layer0_same_input_rule_replay"]
                if name == "bf16_autocast":
                    self.assertEqual(delta["replay_vs_observed_full"]["changed"], 0)
                    self.assertEqual(delta["replay_vs_observed_cached"]["changed"], 0)
                    self.assertGreater(delta["full_vs_cached"]["max_abs"],
                                       delta["disable_autocast_full_vs_cached"]["max_abs"])

    def test_public_report(self):
        report = json.loads((FOLDER/"summary.json").read_text())
        source = ROOT/"phase3_3-train-2026-12-12"
        prev = json.loads((source/"analysis.json").read_text())
        scope, model, rules = (report[k] for k in ("scope", "model", "rules"))
        self.assertEqual(scope["source_run_id"], prev["run_id"])
        self.assertEqual(scope["adapter_sha256"], prev["adapter_sha256"])
        self.assertEqual(scope["split"], "train")
        self.assertFalse(scope["training_executed"] or scope["gpu_sampling_validated"])
        for part, key in ((model,"comparison_id"), (rules,"replay_id")):
            _self_hash(part, key)
            self.assertEqual(part["source_run_id"], scope["source_run_id"])
            self.assertEqual(part["capture_id"], scope["capture_id"])
        with (source/"outcomes.csv").open(encoding="utf-8") as stream:
            old = [r for r in csv.DictReader(stream) if r["first_public"] != "passed"]
        with (FOLDER/"outcomes.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["task_id"] for r in rows], [r["task_id"] for r in old])
        self.assertEqual(Counter(r["first_status"] for r in rows), scope["first_statuses"])
        self.assertEqual(len(rows), scope["failures"])
        for row, src in zip(rows, old, strict=True):
            self.assertEqual(row["first_status"], src["first_public"])
            self.assertEqual(flag(row, "baseline_public_and_terminal_pass"), src["outcome"]=="recovered")
            self.assertEqual(flag(row, "eligible"), bool(row["exception_type"] or
                             row["observed"] and row["expected"] and row["observed"]!=row["expected"]))
            self.assertEqual(flag(row, "eligible"), bool(row["A_input_sha256"] and row["B_input_sha256"]))
            if row["edit"]:
                self.assertTrue(flag(row, "repeated"))
        selected = [r for r in rows if flag(r, "eligible")]
        self.assertEqual([r["task_id"] for r in selected], model["task_ids"])
        self.assertTrue(all(r["A_input_sha256"] != r["B_input_sha256"] for r in selected))
        self.assertEqual(sum(r["A_output_sha256"]==r["B_output_sha256"] for r in selected),
                         model["identical_outputs"])
        self.assertEqual(sum(r["A_output_sha256"] == r["source_retry_output_sha256"] for r in selected),
                         scope["same_control_output"])
        for k in ("changed","public","success"):
            self.assertEqual(branches([(flag(r, "A_"+k), flag(r, "B_"+k)) for r in selected]), model[k])
        for arm in "AB":
            for k in ("prompt_tokens","completion_tokens"):
                self.assertEqual(sum(int(r[arm+"_"+k]) for r in selected), model[arm][k])
        for cohort, group in (("all", rows), ("repeated",[r for r in rows if flag(r,"repeated")]),
                              ("replaced",[r for r in rows if r["edit"]])):
            for k in ("changed_valid_program","public_pass","public_and_terminal_pass"):
                pairs = [(flag(r, "baseline_"+k), flag(r, "rule_"+k)) for r in group]
                self.assertEqual(branches(pairs), rules[cohort][k])
