"""Public-only observations and interventions on retained TRAIN answers."""
from __future__ import annotations

import ast
from collections import Counter

from .comparison import _mcnemar_exact
from .repair import public_feedback
from .sandbox import _PUBLIC_EXCEPTIONS, _RETURN_TYPES

_TYPES = frozenset(t.__name__ for t in _RETURN_TYPES)


def direct_target(task: dict) -> tuple[str | None, str | None]:
    """A literal's type is a clue, never a requirement of Python equality."""
    names = task["candidate_names"]
    [text] = task["public_tests"]
    fallback = (names[0] if len(names) == 1 else None, None)
    [node] = ast.parse(text).body
    if not isinstance(node, ast.Assert):
        raise ValueError("expected a public assertion")
    expr = node.test
    if not (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)):
        return fallback
    sides = (expr.left, expr.comparators[0])
    if sum(isinstance(v, ast.Call) for v in ast.walk(expr)) != 1:
        return fallback
    for call, literal in (sides, sides[::-1]):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in names):
            continue
        # Never execute an expression, import, or evaluate the candidate here.
        try:
            kind = type(ast.literal_eval(literal)).__name__
        except (TypeError, ValueError, SyntaxError, RecursionError):
            return fallback
        if kind in _TYPES:
            return call.func.id, kind
    return fallback


def evidence(task: dict, result: dict) -> dict:
    if result.get("ok") is not True or result.get("success") is not False:
        raise ValueError("only scored public failures are eligible")
    if result["status"] == "invalid_source":
        return dict(function=None, observed=None, expected=None, exception_type=None)
    function, expected = direct_target(task)
    diag = result["diagnostic"]
    observed, error = diag["return_type"], diag["exception_type"]
    if (observed is not None and observed not in _TYPES or
            error is not None and error not in _PUBLIC_EXCEPTIONS or
            diag["projection"] not in ("value", "truth", None) or
            observed is not None and diag["projection"] != "value"):
        raise ValueError("unknown public diagnostic")
    # Only a single direct comparison can bind a return to an expected literal type.
    if expected is None or diag["projection"] != "value":
        expected = observed = None
    return dict(function=function, observed=observed, expected=expected, exception_type=error)


def eligible(meta: dict) -> bool:
    return bool(meta["exception_type"] or
                (meta["observed"] and meta["expected"] and meta["observed"] != meta["expected"]))


def render(episode: dict, meta: dict, arm: str) -> list[dict]:
    first = episode["turns"][0]
    feedback = public_feedback(first["public_result"])
    if arm == "B":
        if meta["exception_type"] in _PUBLIC_EXCEPTIONS:
            detail = "The public check reported " + meta["exception_type"] + "."
        elif (eligible(meta) and meta["expected"] in _TYPES and meta["observed"] in _TYPES):
            detail = ("Your function returned a value of type " + meta["observed"] +
                      ". The expected literal in the public equality has type " + meta["expected"] + ".")
        else:
            raise ValueError("no specific public diagnostic")
        feedback += "\n" + detail + " Repair the cause and return the complete replacement program."
    elif arm != "A":
        raise ValueError("unknown arm")
    return [*episode["initial_messages"], {"role": "assistant", "content": first["action"]["completion"]},
            {"role": "user", "content": feedback}]


def repeat(turns: list[dict]) -> bool:
    return (len(turns) >= 2 and bool(turns[0]["code_sha256"])
            and turns[0]["code_sha256"] == turns[1]["code_sha256"]
            and all((t["public_result"] or {}).get("success") is False for t in turns[:2]))


def branches(results: list[tuple[bool, bool]]) -> dict:
    if not all(type(v) is bool for x in results for v in x):
        raise ValueError("missing or invalid outcome")
    n = len(results)
    counts = Counter(results)
    a_only, b_only = counts[True, False], counts[False, True]
    return dict(n=n, a=sum(a for a, _ in results), b=sum(b for _, b in results),
                both=counts[True, True], a_only=a_only, b_only=b_only, neither=counts[False, False],
                delta=(b_only-a_only)/n if n else None,
                mcnemar_exact=_mcnemar_exact(b_only, a_only) if n else None)
