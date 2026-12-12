"""Recompute public counts without access to the private training bundle or any model."""

import csv
from pathlib import Path
import json
import unittest
from posttrainlab.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[1] / "evidence/phase3_5-train-2026-12-12"


def read(file):
    return json.loads((ROOT / file).read_bytes())


class TrainEvidenceTest(unittest.TestCase):
    def test_aggregate_rows_and_pairs(self):
        with (ROOT / "outcomes.csv").open() as f:
            rows = list(csv.DictReader(f))
        counts = read("summary.json")
        self.assertEqual(len(rows), len({r["task_id"] for r in rows}))
        self.assertEqual(len(rows), counts["failures"])
        self.assertEqual(sum(bool(r["order"]) for r in rows), counts["structured"])
        selected = [r for r in rows if r["selected"] == "1"]
        self.assertEqual(len(selected), counts["selected"])
        for a in "ABCDE":
            for r in rows:
                if r not in selected:
                    self.assertEqual(r[a + "_success"], "")
                    continue
                self.assertEqual(
                    int(r[a + "_success"]), r[a + "_public"] == r[a + "_final"] == "passed"
                )
            self.assertEqual(
                sum(int(r[a + "_success"]) for r in selected), counts["arms"][a]["success"]
            )
            self.assertEqual(
                sum(int(r[a + "_changed"]) for r in selected), counts["arms"][a]["changed"]
            )
        for (a, b), pairs in counts["paired"].items():
            outcomes = [(r[a + "_success"], r[b + "_success"]) for r in selected]
            self.assertEqual(
                pairs,
                dict(
                    gained=outcomes.count(("0", "1")),
                    lost=outcomes.count(("1", "0")),
                    both=outcomes.count(("1", "1")),
                    neither=outcomes.count(("0", "0")),
                ),
            )
        self.assertEqual(counts["docker_calls"], 2 * (4 * len(selected) + counts["edits"]))

    def test_sampling_check_never_counts_unobserved_pairs(self):
        check = read("input_check.json")
        self.assertTrue(check["input_check_passed"])
        self.assertEqual(check["candidate_slots"], 119 * check["sampling"]["samples_per_task"])
        self.assertEqual(check["candidates_collected"], 0)
        for k in ("usable_preference_pairs", "nonconstant_reward_groups"):
            self.assertIsNone(check[k])
        self.assertFalse(check["sampling_authorized_by_check"])

    def test_diagnostics_bind_to_profiles_and_preserve_thresholds(self):
        check = read("input_check.json")
        base = read("precision/precision.json")
        stream = read("precision/stream.json")
        self.assertEqual(file_sha256(ROOT / "precision/compare.py"), base["script_sha256"])
        self.assertEqual(file_sha256(ROOT / "precision/stream.py"), stream["script_sha256"])
        self.assertEqual(stream["compare_sha256"], base["script_sha256"])
        for result in (base, stream):
            self.assertFalse(result["gpu_gate_modified"])
            self.assertEqual(result["benchmark_tasks"], 0)
            self.assertEqual(result["tolerance"], dict(atol=0.02, rtol=0.02))
        self.assertEqual(set(stream["cases"]), {"canary", "pilot"})
        for k, case in stream["cases"].items():
            self.assertEqual(
                case["adapter_sha256"],
                check[("canary_" if k == "canary" else "") + "adapter_sha256"],
            )
            for profile in ("stock", "tiled"):
                self.assertEqual(
                    [r["length"] for r in case[profile]],
                    [23, 24, 25, 62, 63, 64, 65, 66, 126, 127, 128, 129, 130],
                )
                self.assertTrue(all(r["vocab_size"] == 248320 for r in case[profile]))
