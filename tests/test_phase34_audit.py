import unittest

from posttrainlab.provenance import canonical_sha256
from scripts.audit_phase34 import inspect_retry, outcome_codes


class Phase34AuditTests(unittest.TestCase):
    def test_result_must_consume_both_public_and_terminal(self):
        r = dict(arm="A", action={"completion":"x=1", "completion_token_ids":[5, 6], "prompt_token_ids":[4],
                                  "completion_tokens":2, "prompt_tokens":1},
                 code_sha256=canonical_sha256("x=1"), changed=True, success=False,
                 public={"success":False}, final={"success":True})
        item = inspect_retry(r, "0"*64)
        self.assertFalse(item["success"])
        for key, value in (("changed", False), ("success", True), ("code_sha256", "b"*64)):
            with self.assertRaises(ValueError):
                inspect_retry({**r, key:value}, "0"*64)
        r["action"]["completion_tokens"] = 22
        with self.assertRaises(ValueError):
            inspect_retry(r, "0"*64)

    def test_syntax_failure_is_never_a_valid_edit(self):
        self.assertIsNone(outcome_codes("bad!"))
        self.assertEqual(outcome_codes("  x=2 "), canonical_sha256("x=2"))
