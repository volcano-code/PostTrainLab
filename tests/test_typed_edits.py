"""Inspect generated syntax without executing any candidate."""

import ast
import unittest

from posttrainlab.typed_edits import propose_edits


def edits(code, observed="list", expected="str", error=None):
    return propose_edits(code, "convert", observed, expected, error)


class TypedEditsTests(unittest.TestCase):
    def test_two_independent_join_proposals_preserve_helpers(self):
        src = ("def convert(xs):\n"
               "    def helper(x):\n"
               "        return [x]\n"
               "    return [helper(x) for x in xs]\n"
               "def other(x): return [x]\n")
        original = ast.parse(src).body
        results = edits(src)
        self.assertEqual(results, edits(src))
        self.assertEqual(len({candidate["code"] for candidate in results}), 2)
        separators = []
        for candidate in results:
            self.assertEqual(set(candidate), {"rule", "code"})
            functions = ast.parse(candidate["code"]).body
            self.assertEqual(ast.dump(original[1]), ast.dump(functions[1]))
            self.assertEqual(ast.dump(original[0].body[0]), ast.dump(functions[0].body[0]))
            expr = functions[0].body[-1].value
            self.assertEqual(expr.func.attr, "join")
            self.assertEqual(ast.dump(expr.args[0].args[1]), ast.dump(original[0].body[-1].value))
            separators.append(expr.func.value.value)
        self.assertEqual(separators, [" ", ""])

    def test_type_adaptation_skips_already_correct_branches(self):
        src = "def convert(x):\n    if x: return tuple(x)\n    return [x]"
        [proposal] = edits(src, "list", "tuple")
        self.assertIn("return tuple([x])", proposal["code"])
        self.assertNotIn("tuple(tuple", proposal["code"])
        for src_type, dst in (("list", "set"), ("tuple", "list"), ("set", "tuple"), ("int", "str")):
            [p] = edits("def convert(value): return value", src_type, dst)
            self.assertIn(f"return {dst}(value)", p["code"])

    def test_no_unsafe_guessing_or_shadowed_builtins(self):
        src = "def convert(x): return x"
        for facts in (("list", "list"), ("list", None), (None, "list"), ("object", "str"),
                      ("list", "__import__"), ("str", "int", "TypeError")):
            self.assertFalse(edits(src, *facts))
        for text in ("def invalid", "def other(x): return x", "def convert(xs): return str(xs)",
                     "def convert(x, map): return [x]", "def convert(x): yield x",
                     "str = custom\ndef convert(x): return [x]", "def convert(x): return None",
                     "def convert(x): return [x]\nreturn x"):
            self.assertFalse(edits(text))

    def test_name_error_only_for_unbound_pure_stdlib_references(self):
        def missing(src):
            return edits(src, None, None, "NameError")

        src = '"""doc"""\nfrom __future__ import annotations\ndef convert(x): return math.sqrt(x)'
        [proposal] = missing(src)
        self.assertEqual(ast.parse(proposal["code"]).body[2].names[0].name, "math")
        self.assertFalse(missing(proposal["code"]))
        for src in ("def convert(math): return math.sqrt(1)", "def convert(x): return os.getenv(x)",
                    "def convert(x): return math.unsupported(x)", "def convert(x): return (lambda: math.sqrt(x))()",
                    "def convert(x):\n    def helper(y): return math.sqrt(y)\n    return helper(x)",
                    "import math\ndef convert(x): return math.sqrt(x)"):
            self.assertFalse(missing(src))

    def test_ambiguous_return_or_conflicting_type_evidence_is_skipped(self):
        for src in ("def convert(xs): return xs if xs else ''",
                    "def convert(xs): return xs or ''",
                    "def convert(xs):\n    if xs: return xs\n    return other()"):
            self.assertEqual(edits(src), [])
        self.assertFalse(edits("def convert(x): return math.sqrt(x)", "float", "float", "NameError"))
