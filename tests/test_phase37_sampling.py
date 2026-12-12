"""Budget and TRAIN isolation of the continuation sampler."""

import unittest
from scripts.sample_phase37 import allocate, recount


def draws(task, sequence):
    return [
        dict(
            task_id=task,
            split="train",
            sample_index=i,
            reward=float(v),
            completion_tokens=i + 1,
            candidate_id=f"{task}{i}",
            completion=f"{task}{i}",
            completion_input_ids=[i + 9],
        )
        for i, v in enumerate(sequence)
    ]


class BudgetTests(unittest.TestCase):
    def test_stop_at_first_real_pair_and_preserve_order(self):
        rows = draws("z", "0100") + draws("b", "0000") + draws("a", "1111")
        keep, target = allocate(rows, ["z", "b", "a"])
        self.assertEqual([r["candidate_id"] for r in keep[:3]], ["z0", "z1", "b0"])
        self.assertEqual(len(keep), 10)
        self.assertEqual(target, ["b", "a"])
        extra = [draws("b", "00001")[4], draws("a", "11111")[4]]
        report, pairs = recount(rows, ["z", "b", "a"], extra)
        self.assertEqual(report["fixed_tokens"], 30)
        self.assertEqual(report["adaptive_tokens"], 33)
        self.assertEqual(report["extra_pairs"], 1)
        self.assertEqual([p["chosen"] for p in pairs], ["z1", "b4"])
        self.assertEqual(pairs[1]["rejected"], "b0")

    def test_never_exceed_saved_budget(self):
        rows = draws("z", "0010") + draws("b", "0000") + draws("a", "1111")
        self.assertEqual(allocate(rows, ["z", "b", "a"])[1], ["b"])
        with self.assertRaises(ValueError):
            recount(rows, ["z", "b", "a"], [draws("a", "11110")[4]])
        self.assertEqual(allocate(draws("a", "0000"), ["a"])[1], [])

    def test_missing_swapped_or_heldout_rows(self):
        rows = draws("z", "0101")
        for bad in [
            rows[:-1],
            rows[::-1],
            rows + [rows[0]],
            rows[:-1] + [dict(rows[-1], split="dev")],
            rows[:-1] + [dict(rows[-1], reward=0.5)],
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                allocate(bad, ["z"])

    def test_reject_conflicting_labels(self):
        rows = draws("z", "0100") + draws("b", "0000")
        for field in ("completion_input_ids", "completion"):
            bad = dict(draws("b", "00001")[4], **{field: rows[4][field]})
            with self.assertRaises(ValueError):
                recount(rows, ["z", "b"], [bad])
