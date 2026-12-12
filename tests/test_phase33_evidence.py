"""Recount published outcomes and paired token fingerprints without model dependencies."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from posttrainlab.code_eval import _self_hash

ROOT = Path(__file__).resolve().parents[1] / "evidence"
AUDIT = ROOT / "phase3_3-train-2026-12-12"


def records(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class EvidenceTests(unittest.TestCase):
    def test_train_rows_and_supervision(self):
        report = read(AUDIT / "analysis.json")
        pilot = read(ROOT / "phase3_2-dev-2026-12-12/replay.json")
        self.assertEqual(report["adapter_sha256"], pilot["sft_adapter_sha256"])
        rows = records("outcomes.csv")
        self.assertEqual(len({r["task_id"] for r in rows}), len(rows))
        self.assertEqual(len(rows), 119)
        self.assertEqual(sum(int(r["sft_exposures"]) for r in rows), 64)
        for name, value in [("overall", None), ("sft_exposed", "1"), ("not_exposed", "0")]:
            group = [r for r in rows if value is None or r["sft_exposures"] == value]
            m = report[name]
            self.assertEqual(len(group), m["task_count"])
            self.assertEqual(Counter(r["outcome"] for r in group),
                             Counter(initial_success=m["initial_success"], recovered=m["recovered"],
                                     truncated=m["truncated"], final_failed=m["public_pass_final_fail"]))
            self.assertEqual(Counter(r["first_public"] for r in group), m["first_public_status_counts"])
            fails = len(group) - m["first_public_passes"]
            self.assertEqual(m["first_public_failures"], fails)
            self.assertEqual(m["recovery_rate"], m["recovered"]/fails)
            self.assertEqual(sum(r["unchanged_task"] == "True" for r in group), m["unchanged_tasks"])
            self.assertEqual(sum(bool(r["unchanged_task"]) for r in group), m["comparable_retried_tasks"])
            for k in ("retries", "comparable_retries", "unchanged_retries", "length_stops"):
                self.assertEqual(m[k], sum(int(r[k]) for r in group))
            for k in ("prompt_tokens", "generated_tokens", "public_tool_calls", "final_grader_calls"):
                self.assertEqual(m["cost"][k], sum(int(r[k]) for r in group))
        evidence = read(AUDIT / "tokens.json")
        self.assertEqual(evidence["source_run_id"], report["run_id"])
        self.assertEqual(evidence["verified_collector_generations"], len(rows) + report["overall"]["retries"])
        self.assertEqual(len(evidence["targets"]), report["history"]["pair_count"])
        self.assertEqual([x["task_id"] for x in evidence["targets"]],
                         [r["task_id"] for r in rows if r["outcome"] == "recovered"])
        for t in evidence["targets"]:
            self.assertGreater(t["H1"]["masked"], t["H0"]["masked"])
            self.assertEqual(t["H0"]["target_sha256"], t["H1"]["target_sha256"])
            self.assertEqual(t["H0"]["supervised"], t["H1"]["supervised"])
        self.assertFalse(report["training_executed"] or report["held_out_evaluation"])

    def test_probe_contrasts(self):
        probe = read(AUDIT / "probe.json")
        _self_hash(probe, "probe_id")
        evidence = read(AUDIT / "tokens.json")
        self.assertEqual(probe["probe_id"], evidence["probe_id"])
        self.assertEqual(probe["source_run_id"], evidence["source_run_id"])
        rows = records("probe.csv")
        self.assertEqual([r["task_id"] for r in rows], probe["task_ids"])
        self.assertEqual(len(rows), evidence["verified_probe_generations"])
        self.assertEqual(len(rows), len(set(probe["task_ids"])))
        self.assertLessEqual(set(probe["task_ids"]), {r["task_id"] for r in records("outcomes.csv")
                                                        if r["retries"] == "2" and r["first_public"] != "passed"})
        for arm in ("original", "hint"):
            for field in ("public_pass", "code_changed", "prompt_tokens", "completion_tokens"):
                self.assertEqual(sum(int(r[arm+"_"+field]) for r in rows), probe[arm][field])
        self.assertEqual(evidence["token_contrast"], dict(
            paired=len(rows),
            distinct_prompts=sum(r["original_input"] != r["hint_input"] for r in rows),
            identical_completions=sum(r["original_output"] == r["hint_output"] for r in rows)))
        self.assertFalse(probe["training_executed"] or probe["final_grading_executed"])
