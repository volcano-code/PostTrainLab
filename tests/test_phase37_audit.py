"""Regression cases for matched-seed and matched-task reporting."""

import unittest
from scripts.audit_phase37 import summarize_pairs, unbound_stdlib, match_training, check_extra


class PairedTests(unittest.TestCase):
    def test_keep_seed_repetitions_on_the_same_task_together(self):
        a = {"x": False, "y": True}
        b = {"x": True, "y": False}
        result = summarize_pairs([(a, b), (b, a)])
        self.assertEqual(result["n_tasks"], 2)
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["paired_interval"], [0, 0])
        self.assertEqual(result["per_seed"][0]["wins"], ["x"])
        self.assertEqual(result["per_seed"][0]["losses"], ["y"])
        positive = summarize_pairs([(a, {"x": True, "y": True})])
        self.assertEqual(positive["delta"], 0.5)
        self.assertEqual(positive["paired_interval"], [0, 1])

    def test_no_selection_on_successful_subset(self):
        a = {"x": False, "y": True}
        for items in [
            [],
            [(a, {"x": True})],
            [(a, a), ({"y": False}, {"y": True})],
            [(a, dict(a, x=1))],
        ]:
            with self.subTest(items=items), self.assertRaises(ValueError):
                summarize_pairs(items)

    def test_binding_scope_fences_and_aliases(self):
        self.assertEqual(unbound_stdlib("def f():\n return math.pi"), ["math"])
        self.assertEqual(unbound_stdlib("import math as m\ndef f():\n return m.pi"), [])
        self.assertEqual(unbound_stdlib("def f(math):\n return math.pi"), [])
        self.assertEqual(
            unbound_stdlib("def g():\n import math\ndef f():\n return math.pi"), ["math"]
        )
        self.assertEqual(unbound_stdlib("```python\nimport math\nprint(math.pi)\n```"), [])
        self.assertIsNone(unbound_stdlib("def ???"))

    def test_equal_gradients_do_not_make_different_exposure_orders_comparable(self):
        a = {"tasks": ["x", "y"], "forwards": {"input_tokens": 5, "supervised_tokens": 3}}
        match_training(a, a)
        for b in [
            dict(a, tasks=["y", "x"]),
            dict(a, forwards={"input_tokens": 5, "supervised_tokens": 2}),
        ]:
            with self.assertRaises(ValueError):
                match_training(a, b)

    def test_extra_ledger_rejects_wrong_labels_or_reward_scope(self):
        import hashlib
        from posttrainlab.provenance import canonical_sha256

        row = dict(
            task_id="a",
            completion="pass",
            completion_input_ids=[1],
            prompt_input_ids=[0],
            reward=1.0,
            reward_record_sha256="event",
            status="passed",
            completion_tokens=1,
        )
        row["candidate_id"] = canonical_sha256(row)
        event = dict(
            task_id="a",
            completion_sha256=hashlib.sha256(b"pass").hexdigest(),
            completion_token_ids_sha256=canonical_sha256([1]),
            record_sha256="event",
            reward=1.0,
            policy_sha256="policy",
            status="passed",
            split="train",
            train_only=True,
            test_content_consumed=False,
            dev_content_consumed=False,
            success=True,
            completion_tokens=1,
        )
        check_extra(row, event, "policy", [0])
        for kw in [
            dict(reward=0),
            dict(split="dev"),
            dict(status="runtime_error"),
            dict(policy_sha256="other"),
        ]:
            with self.assertRaises(ValueError):
                check_extra(row, {**event, **kw}, "policy", [0])
        with self.assertRaises(ValueError):
            check_extra(dict(row, completion_input_ids=[2]), event, "policy", [0])


class ReserveTests(unittest.TestCase):
    def test_reserve_before_drawing_never_peek_at_next_length(self):
        from scripts.audit_phase37 import capped_prefix

        rows = [dict(completion_tokens=t) for t in [100, 15, 1]]
        self.assertEqual(capped_prefix(rows, 600), rows[:1])
        self.assertEqual(capped_prefix(rows, 612), rows[:2])
        self.assertEqual(capped_prefix(rows, 511), [])
