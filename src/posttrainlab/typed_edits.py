"""Conservative, deterministic source edits from public type evidence only.

This is a syntax transform, never a runner or correctness check. All proposals
must still be evaluated by the isolated controller.
"""

import ast
from copy import deepcopy


_SEQUENCES = {"list", "tuple", "set"}
_MODULES = {
    "math": "ceil floor trunc sqrt isqrt pow exp log log2 log10 factorial comb perm gcd lcm prod fsum "
            "sin cos tan radians degrees hypot dist fabs isclose isfinite inf pi e",
    "collections": "Counter defaultdict deque OrderedDict",
    "itertools": "chain combinations combinations_with_replacement permutations product accumulate "
                 "groupby islice pairwise repeat zip_longest",
    "functools": "reduce partial",
    "statistics": "mean median mode stdev variance",
    "heapq": "nlargest nsmallest merge",
    "bisect": "bisect bisect_left bisect_right",
    "re": "match fullmatch search findall finditer sub split escape compile",
}


def _body_nodes(function):
    """Only the target's own statements and expressions, excluding nested scopes."""
    pending = list(reversed(function.body))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        yield node
        pending.extend(reversed(list(ast.iter_child_nodes(node))))


def _bound_names(tree):
    # Over-approximate across scopes. Skipping a proposal is preferable to
    # invoking a local function when a builtin conversion was intended.
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                               ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping):
            names.add(node.rest)
    return names


def _static_type(expr):
    if expr is None:
        return "NoneType"
    if isinstance(expr, ast.Constant):
        return type(expr.value).__name__
    if isinstance(expr, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(expr, ast.Tuple):
        return "tuple"
    if isinstance(expr, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(expr, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(expr, ast.JoinedStr):
        return "str"
    if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id in _SEQUENCES | {"str", "int", "float", "dict", "bool"}):
        return expr.func.id
    return None


def _edits(tree, fn, observed, expected, exception_type):
    bound = _bound_names(tree)
    if "*" in bound or (observed is not None and observed == expected):
        return
    nodes = list(_body_nodes(fn))
    if exception_type == "NameError":
        missing = set()
        for node in nodes:
            if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
                    and isinstance(node.value, ast.Name)):
                name = node.value.id
                if name not in bound and node.attr in _MODULES.get(name, "").split():
                    missing.add(name)
        index = int(ast.get_docstring(tree) is not None)
        while (index < len(tree.body) and isinstance(tree.body[index], ast.ImportFrom)
               and tree.body[index].module == "__future__"):
            index += 1
        for name in sorted(missing):
            candidate = deepcopy(tree)
            candidate.body.insert(index, ast.Import(names=[ast.alias(name=name)]))
            yield "import_" + name, candidate
        return
    if (exception_type is not None or not observed or not expected
            or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in nodes)):
        return
    if observed in {"list", "tuple"} and expected == "str" and not bound.intersection({"map", "str"}):
        variants = [("join_space", " "), ("join_empty", "")]
    elif expected not in bound and (
        (observed in _SEQUENCES and expected in _SEQUENCES)
        or (observed, expected) in {("int", "str"), ("float", "str"), ("str", "int"), ("str", "float")}
    ):
        variants = [("cast_" + expected, None)]
    else:
        return
    returns = [n for n in nodes if isinstance(n, ast.Return)]
    for rule, separator in variants:
        candidate, target = deepcopy((tree, fn))
        changed = False
        for node in _body_nodes(target):
            if not isinstance(node, ast.Return):
                continue
            if isinstance(node.value, (ast.IfExp, ast.BoolOp)):
                continue  # Alternative branches can already yield the expected type.
            known = _static_type(node.value)
            if known != observed and not (known is None and len(returns) == 1):
                continue
            if separator is None:
                node.value = ast.Call(ast.Name(expected, ast.Load()), [node.value], [])
            else:
                mapped = ast.Call(ast.Name("map", ast.Load()), [ast.Name("str", ast.Load()), node.value], [])
                node.value = ast.Call(ast.Attribute(ast.Constant(separator), "join", ast.Load()), [mapped], [])
            changed = True
        if changed:
            yield rule, candidate


def propose_edits(code: str, function: str, observed: str | None, expected: str | None,
                  exception_type: str | None) -> list[dict]:
    """Return at most two full programs independently derived from the first answer."""
    if not isinstance(code, str) or any(x is not None and not isinstance(x, str)
                                        for x in (function, observed, expected, exception_type)):
        return []
    proposals = []
    try:
        if len(code.encode()) > 131072:
            return []
        tree = ast.parse(code)
        compile(tree, "<candidate>", "exec", dont_inherit=True)  # Syntax validation only.
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function]
        if len(functions) != 1 or functions[0].decorator_list:
            return []
        for rule, candidate in _edits(tree, functions[0], observed, expected, exception_type):
            text = ast.unparse(ast.fix_missing_locations(candidate))
            if len(text.encode()) > 131072 or text == code or any(p["code"] == text for p in proposals):
                continue
            compile(text, "<proposal>", "exec", dont_inherit=True)
            proposals.append({"rule": rule, "code": text})
            if len(proposals) == 2:
                break
    except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
        return []
    return proposals
