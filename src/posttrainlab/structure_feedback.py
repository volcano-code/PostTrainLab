"""Fixed public shape signals and a constrained one-token alternative for copied drafts."""

import ast
import json
import math
import warnings
from collections import Counter

from .code_eval import extract_code
from .repair import public_feedback

SEQUENCE = {"str", "tuple", "list"}
VOCAB = {
    "observed": SEQUENCE,
    "expected": SEQUENCE,
    "order": {"different_values", "reversed", "permutation", "same", "unknown"},
    "length": {"shorter", "longer", "equal", "not_comparable"},
    "join": {"empty", "space", "comma", "comma_space", "newline", "none"},
}
INSTRUCTION = "\nCorrect the implementation. Return the complete replacement program."


def observation(value, statement, names):
    """Only compare a decoded sequence with a literal in a direct public equality."""
    if type(value) not in (str, tuple, list) or len(value) > 4096:
        return None
    tree = ast.parse(statement)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    expr = tree.body[0].test
    if not (
        isinstance(expr, ast.Compare)
        and len(expr.ops) == 1
        and isinstance(expr.ops[0], ast.Eq)
        and sum(isinstance(n, ast.Call) for n in ast.walk(expr)) == 1
    ):
        return None
    call, literal = expr.left, expr.comparators[0]
    if not isinstance(call, ast.Call):
        literal, call = call, literal
    if not (
        isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in names
    ):
        return None
    try:
        target = ast.literal_eval(literal)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    if type(target) not in (str, tuple, list) or len(target) > 4096:
        return None
    order, length, join = "unknown", "not_comparable", "none"
    if isinstance(value, str) == isinstance(target, str):
        length = (
            "shorter"
            if len(value) < len(target)
            else "longer"
            if len(value) > len(target)
            else "equal"
        )
        if len(value) == len(target):
            if list(value) == list(target):
                order = "same"
            elif list(value)[::-1] == list(target):
                order = "reversed"
            else:
                try:
                    order = (
                        "permutation" if Counter(value) == Counter(target) else "different_values"
                    )
                except TypeError:
                    pass  # Nested unhashable elements. No construction or evaluation of candidate objects.
    elif isinstance(target, str) and len(value) > 1 and all(type(x) is str for x in value):
        for name, sep in (
            ("empty", ""),
            ("space", " "),
            ("comma", ","),
            ("comma_space", ", "),
            ("newline", "\n"),
        ):
            if sep.join(value) == target:
                join = name
                break
    return dict(
        observed=type(value).__name__,
        expected=type(target).__name__,
        order=order,
        length=length,
        join=join,
    )


def eligible(ep, meta):
    turn = ep["turns"][0]
    a = turn["action"]
    return (
        meta is not None
        and turn["public_result"]["status"] == "assertion_failed"
        and a["finish_reason"] == "eos"
        and 1 <= a["completion_tokens"] <= 64
    )


def prompts(episode, meta):
    if (
        not isinstance(meta, dict)
        or meta.keys() != VOCAB.keys()
        or not all(type(meta[k]) is str and meta[k] in values for k, values in VOCAB.items())
    ):
        raise ValueError("non-allowlisted public structure")
    first = episode["turns"][0]
    status = public_feedback(first["public_result"])
    detail = "\nPublic comparison of actual vs expected: " + json.dumps(meta, sort_keys=True)
    if meta["join"] != "none":
        detail += "\nJoining the returned strings with the indicated separator matches the public example."
    history = [
        *episode["initial_messages"],
        {"role": "assistant", "content": first["action"]["completion"]},
    ]
    return {
        arm: [
            *history,
            {
                "role": "user",
                "content": status
                + (detail if arm in "CD" else "")
                + (INSTRUCTION if arm in "BD" else ""),
            },
        ]
        for arm in "ABCD"
    }


def _signature(code, function):
    """Reject new bindings, calls, module-level changes and trivial textual differences."""
    mod = ast.parse(code)
    compile(mod, "<candidate>", "exec", dont_inherit=True)
    [fn] = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == function]
    tree = ast.dump(mod)
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
    calls = {ast.dump(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}
    if any(
        isinstance(
            n, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.Lambda)
        )
        or (isinstance(n, ast.FunctionDef) and n is not fn)
        for n in ast.walk(fn)
    ):
        return None
    returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    arguments = {n.arg for n in ast.walk(fn.args) if isinstance(n, ast.arg)}
    loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    if (
        not returns
        or not (arguments & loaded)
        or not any(isinstance(n, ast.Name) for ret in returns for n in ast.walk(ret))
    ):
        return None
    fn.body = []
    return tree, ast.dump(mod), names, attrs, calls


def allowed_edit(original, candidate, function):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            x, y = (_signature(c, function) for c in (original, candidate))
            return bool(
                x
                and y
                and x[1] == y[1]
                and x[0] != y[0]
                and all(b <= a for a, b in zip(x[2:], y[2:], strict=True))
            )
    except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
        return False


def choose_edit(ids, scores, decode, special, function):
    """Pick a local alternative by smallest logit penalty. All suffix tokens stay fixed."""
    if len(ids) != len(scores) or any(not row or row[0][0] != t for t, row in zip(ids, scores)):
        raise ValueError("requires exact greedy copy and aligned logits")
    original = extract_code(decode(ids))
    options = []
    for i, row in enumerate(scores[:-1]):
        for token, gap in row[1:]:
            if token in special or token == ids[i]:
                continue
            if not math.isfinite(gap) or gap > 0:
                raise ValueError("invalid local score")
            options.append((-gap, i, token))
    for penalty, index, token in sorted(options):
        proposal = ids[:index] + [token] + ids[index + 1 :]
        try:
            code = extract_code(decode(proposal))
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            continue
        if allowed_edit(original, code, function):
            return dict(ids=proposal, index=index, penalty=penalty)
    return None
