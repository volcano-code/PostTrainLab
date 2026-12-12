import unittest

from posttrainlab.structure_feedback import (
    eligible,
    observation,
    prompts,
    allowed_edit,
    choose_edit,
)


def compare(value, assertion):
    return observation(value, assertion, ["f"])


def sample(n=32):
    return dict(
        initial_messages=[{"role": "user", "content": "Q"}],
        turns=[
            dict(
                action=dict(completion="failed", completion_tokens=n, finish_reason="eos"),
                public_result=dict(
                    status="assertion_failed", success=False, tests_passed=0, tests_total=1
                ),
            ),
            dict(private="NEVER"),
        ],
        final_result="NEVER",
    )


class StructureTests(unittest.TestCase):
    def test_structure_has_no_raw_values(self):
        result = compare(["HIDDEN", "DATA"], "assert f() == 'HIDDEN DATA'")
        self.assertEqual(result["join"], "space")
        self.assertNotIn("HIDDEN", str(result))
        self.assertEqual(compare([1, 2, 3], "assert [3,2,1] == f()")["order"], "reversed")
        self.assertEqual(compare([1, 1, 2], "assert f() == [1,2]")["length"], "longer")
        self.assertEqual(compare([1, 2], "assert f() == [1,1]")["order"], "different_values")
        self.assertIsNone(compare(2, "assert f() == 3"))
        self.assertIsNone(compare([1], "assert g() == [2]"))
        self.assertIsNone(compare([1], "assert f(g()) == [2]"))
        self.assertIsNone(compare([1], "assert f() == g()"))
        self.assertIsNone(compare([1], "assert f() != [2]"))
        self.assertIsNone(compare([1], "assert f() == [2] == [3]"))
        self.assertIsNone(compare([1], "assert f() == {'abc': 2}"))

    def test_four_arms_differ_only_in_the_two_factors(self):
        meta = compare(["a", "b"], "assert f() == 'a b'")
        arms = prompts(sample(), meta)
        self.assertEqual(set(arms), set("ABCD"))
        self.assertNotIn("NEVER", str(arms))
        a, b, c, d = [arms[k][-1]["content"] for k in "ABCD"]
        self.assertEqual(d, c + b[len(a) :])
        self.assertIn("space", c)
        self.assertNotIn("space", b)
        self.assertTrue(eligible(sample(64), meta))
        self.assertFalse(eligible(sample(65), meta))
        self.assertFalse(eligible(sample(), None))
        with self.assertRaises(ValueError):
            prompts(sample(), {**meta, "join": "SECRET"})

    def test_alternative_preserves_interface_and_rejects_cosmetic_edits(self):
        original = "def f(x): return x + 1"
        for bad in (
            "def g(x): return x + 1",
            "def f(y): return y",
            original + " # text",
            "def f(x): pass",
            "def f(x): return z",
            "import os\n" + original,
            "def f(x): return 123",
            "def f(x): return missing(x)",
            "def f(x): return (x + 1",
        ):
            self.assertFalse(allowed_edit(original, bad, "f"), bad)
        self.assertTrue(allowed_edit(original, "def f(x): return x - 1", "f"))

    def test_best_legal_alternate_with_eos_kept(self):
        original = "def f(x): return x + 1"
        table = {1: original, 2: "invalid", 3: "def f(x): return x - 1", 4: original + " "}

        def decode(ids):
            return table[ids[0]]

        scores = [[[1, 0.0], [2, -0.1], [4, -0.2], [3, -0.6]], [[5, 0.0], [3, -0.01]]]
        chosen = choose_edit([1, 5], scores, decode, {5}, "f")
        self.assertEqual(chosen["ids"], [3, 5])
        self.assertEqual(chosen["index"], 0)
        self.assertIsNone(choose_edit([1, 5], scores, decode, {3, 5}, "f"))
