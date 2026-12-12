import unittest

from posttrainlab.repair_interventions import (
    branches, direct_target, evidence, eligible, render, repeat,
)


def outcome(name="list", error=None):
    status = "runtime_error" if error else "assertion_failed"
    return dict(ok=True, success=False, status=status, tests_total=1, tests_passed=0,
                diagnostic=dict(projection="value", return_type=name, exception_type=error),
                errors=["PRIVATE"], hidden="PRIVATE")


def task(test):
    return dict(candidate_names=["f"], public_tests=[test], final_tests=["PRIVATE"])


class InterventionTests(unittest.TestCase):
    def test_only_simple_public_literal_targets(self):
        for statement, target in [
                ("assert f(2) == 'ab'", "str"), ("assert [3,1] == f(2)", "list"),
                ("assert f(2) == -9", "int"), ("assert f(2) == (1,)", "tuple")]:
            self.assertEqual(direct_target(task(statement)), ("f", target))
        for s in ["assert len(f()) == 1", "assert not f()", "assert f() < 3",
                  "assert f() == f()", "assert f() == 1 == 3", "assert f(f()) == 2",
                  "assert f() == x", "assert f() == [g()]", "assert g() == 2"]:
            self.assertEqual(direct_target(task(s)), ("f", None))

    def test_diagnostic_allowlist_and_selection(self):
        t = task("assert f(2) == 'ab'")
        meta = evidence(t, outcome())
        self.assertTrue(eligible(meta))
        self.assertFalse(eligible(evidence(t, outcome("str"))))
        self.assertTrue(eligible(evidence(t, outcome(None, "NameError"))))
        self.assertNotIn("PRIVATE", str(meta))
        for invalid in (outcome("PRIVATE"), outcome(None, "PRIVATE")):
            with self.assertRaises(ValueError):
                evidence(t, invalid)

    def test_arms_receive_only_the_first_public_inputs(self):
        e = {"initial_messages": [{"role": "user", "content": "prompt"}],
             "turns": [{"action": {"completion": "first"}, "public_result": outcome()},
                       {"action": {"completion": "PRIVATE"}}], "final_result": "PRIVATE"}
        meta = evidence(task("assert f(2) == 'ab'"), outcome())
        a, b = render(e, meta, "A"), render(e, meta, "B")
        self.assertEqual(a[:-1], b[:-1])
        self.assertTrue(b[-1]["content"].startswith(a[-1]["content"]))
        self.assertNotIn("PRIVATE", str([a, b]))
        self.assertIn("list", b[-1]["content"])
        self.assertIn("str", b[-1]["content"])

    def test_repeated_must_be_two_valid_failed_actions(self):
        t = dict(code_sha256="a", public_result={"success": False})
        self.assertTrue(repeat([t, t]))
        self.assertFalse(repeat([t, dict(t, code_sha256="b")]))
        self.assertFalse(repeat([dict(t, code_sha256=None)] * 2))
        self.assertFalse(repeat([t, dict(t, public_result={"success": True})]))
        self.assertFalse(repeat([t]))

    def test_exact_comparison_includes_losses(self):
        self.assertEqual(branches([])["delta"], None)
        s = branches([(True, False), (False, True), (False, True), (True, True)])
        self.assertEqual([s["both"], s["a_only"], s["b_only"], s["neither"]], [1,1,2,0])
        self.assertEqual(s["delta"], .25)
        self.assertEqual(s["mcnemar_exact"], 1)
