"""Restricted MBPP assertions evaluated outside candidate-code processes.

No source string is passed to eval/exec on the host. Only typed function-call
arguments cross into the container; assertion source and expected values stay
here. The intentionally small language rejects unsupported verifiers up front.
"""

from __future__ import annotations

import ast
import keyword
import math
import operator
import sys
from dataclasses import dataclass
from typing import Any, Callable


MAX_NODES = 8192
MAX_TEXT = 65536
MAX_DEPTH = 32
MAX_INTEGER_BITS = 4096
WIRE_VERSION = "typed-json-v1"


class UnsupportedVerifier(ValueError):
    """The declared assertion language cannot represent this verifier."""


class WireValueError(ValueError):
    """A candidate value exceeds the deliberately bounded wire language."""


def encode_value(value: Any, _depth: int = 0, _budget: list[int] | None = None) -> dict:
    budget = [0, 0] if _budget is None else _budget
    budget[0] += 1
    if _depth > MAX_DEPTH or budget[0] > MAX_NODES:
        raise WireValueError("value exceeds depth or node limit")
    kind = type(value)
    if value is None:
        return {"t": "none"}
    if kind is bool:
        return {"t": "bool", "v": value}
    if kind is int:
        if value.bit_length() > MAX_INTEGER_BITS:
            raise WireValueError("integer exceeds bit limit")
        return {"t": "int", "v": str(value)}
    if kind is float:
        if not math.isfinite(value):
            raise WireValueError("nonfinite floats are unsupported")
        return {"t": "float", "v": value}
    if kind is complex:
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise WireValueError("nonfinite complex components are unsupported")
        return {"t": "complex", "r": value.real, "i": value.imag}
    if kind is str:
        budget[1] += len(value)
        if budget[1] > MAX_TEXT:
            raise WireValueError("text exceeds aggregate limit")
        value.encode("utf-8")
        return {"t": "str", "v": value}
    if kind in (list, tuple, set, frozenset):
        if len(value) > MAX_NODES:
            raise WireValueError("sequence exceeds node limit")
        return {"t": kind.__name__, "v": [encode_value(v, _depth + 1, budget) for v in value]}
    if kind is dict:
        if len(value) > MAX_NODES:
            raise WireValueError("mapping exceeds node limit")
        return {"t": "dict", "v": [[encode_value(k, _depth + 1, budget),
                                      encode_value(v, _depth + 1, budget)] for k, v in value.items()]}
    raise WireValueError("only exact builtin primitive/container types are supported")


def decode_value(value: Any, _depth: int = 0, _budget: list[int] | None = None) -> Any:
    budget = [0, 0] if _budget is None else _budget
    budget[0] += 1
    if _depth > MAX_DEPTH or budget[0] > MAX_NODES or type(value) is not dict:
        raise WireValueError("invalid typed value or value limit")
    tag = value.get("t")
    if tag == "none" and set(value) == {"t"}:
        return None
    if tag == "complex" and set(value) == {"t", "r", "i"}:
        if all(type(value[key]) is float and math.isfinite(value[key]) for key in ("r", "i")):
            return complex(value["r"], value["i"])
        raise WireValueError("invalid complex components")
    if set(value) != {"t", "v"}:
        raise WireValueError("typed value fields do not match the schema")
    item = value["v"]
    if tag == "bool" and type(item) is bool:
        return item
    if tag == "int" and type(item) is str and len(item) <= 1300:
        try:
            result = int(item)
        except ValueError as exc:
            raise WireValueError("invalid integer") from exc
        if str(result) != item or result.bit_length() > MAX_INTEGER_BITS:
            raise WireValueError("noncanonical or oversized integer")
        return result
    if tag == "float" and type(item) is float and math.isfinite(item):
        return item
    if tag == "str" and type(item) is str:
        budget[1] += len(item)
        if budget[1] > MAX_TEXT:
            raise WireValueError("text exceeds aggregate limit")
        item.encode("utf-8")
        return item
    constructors = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}
    if tag in constructors and type(item) is list and len(item) <= MAX_NODES:
        try:
            return constructors[tag](decode_value(v, _depth + 1, budget) for v in item)
        except (TypeError, ValueError) as exc:
            raise WireValueError("invalid collection value") from exc
    if tag == "dict" and type(item) is list and len(item) <= MAX_NODES:
        result = {}
        for pair in item:
            if type(pair) is not list or len(pair) != 2:
                raise WireValueError("invalid mapping pair")
            key, val = (decode_value(v, _depth + 1, budget) for v in pair)
            try:
                if key in result:
                    raise WireValueError("duplicate decoded mapping key")
                result[key] = val
            except TypeError as exc:
                raise WireValueError("unhashable mapping key") from exc
        return result
    raise WireValueError("unsupported typed value")


_MATH_FUNCTIONS = {
    name: getattr(math, name) for name in (
        "isclose", "isfinite", "isinf", "isnan", "sqrt", "fabs", "ceil", "floor",
        "trunc", "gcd", "lcm", "log", "log2", "log10", "sin", "cos", "tan",
        "radians", "degrees", "exp", "fmod", "remainder", "copysign", "hypot",
    )
}
_MATH_CONSTANTS = {name: getattr(math, name) for name in ("pi", "e", "tau")}
_PURE_CALLS = {("math", name): function for name, function in _MATH_FUNCTIONS.items()}
_PURE_CALLS[("sys", "getsizeof")] = sys.getsizeof
_IMPORTS = {
    "math", "cmath", "re", "collections", "itertools", "functools", "operator",
    "heapq", "bisect", "copy", "string", "statistics", "typing", "decimal",
    "fractions", "random", "sys", "os", "array", "datetime", "calendar",
}
_BUILTINS = {
    "len": len, "abs": abs, "round": round, "sum": sum, "min": min, "max": max,
    "sorted": sorted, "list": list, "tuple": tuple, "set": set, "dict": dict,
    "str": str, "int": int, "float": float, "bool": bool, "all": all, "any": any,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_,
          ast.Invert: operator.invert}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
           ast.Pow: operator.pow, ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
           ast.BitXor: operator.xor, ast.LShift: operator.lshift, ast.RShift: operator.rshift}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
            ast.Is: operator.is_, ast.IsNot: operator.is_not}


def _identifier(name: Any) -> bool:
    return (isinstance(name, str) and name.isidentifier()
            and not keyword.iskeyword(name) and not name.startswith("__"))


def _declared_candidate_names(names: list[str] | None) -> frozenset[str] | None:
    if names is None:
        return None
    if (not isinstance(names, list) or len(names) > 128
            or any(not _identifier(name) for name in names)):
        raise UnsupportedVerifier("candidate_names must be a bounded list of valid function names")
    if len(set(names)) != len(names):
        raise UnsupportedVerifier("candidate_names must be unique")
    return frozenset(names)


def _imports(imports: list[str]) -> dict[str, tuple[str, str | None]]:
    if not isinstance(imports, list) or len(imports) > 32:
        raise UnsupportedVerifier("imports must be a short list of import statements")
    bindings = {}
    for text in imports:
        if not isinstance(text, str) or len(text) > 4096:
            raise UnsupportedVerifier("invalid import declaration")
        try:
            statements = ast.parse(text).body
        except (SyntaxError, ValueError) as exc:
            raise UnsupportedVerifier("invalid import declaration syntax") from exc
        for statement in statements:
            if isinstance(statement, ast.Import):
                for item in statement.names:
                    if item.name not in _IMPORTS or not _identifier(item.asname or item.name):
                        raise UnsupportedVerifier("import module or alias is outside the protocol")
                    alias = item.asname or item.name
                    if alias in bindings or alias in _BUILTINS:
                        raise UnsupportedVerifier("duplicate or protected import binding")
                    bindings[alias] = (item.name, None)
            elif isinstance(statement, ast.ImportFrom) and statement.level == 0:
                if statement.module not in _IMPORTS:
                    raise UnsupportedVerifier("import module is outside the protocol")
                for item in statement.names:
                    alias = item.asname or item.name
                    if not _identifier(item.name) or not _identifier(alias):
                        raise UnsupportedVerifier("star, private, or invalid import name")
                    if alias in bindings or alias in _BUILTINS:
                        raise UnsupportedVerifier("duplicate or protected import binding")
                    bindings[alias] = (statement.module, item.name)
            else:
                raise UnsupportedVerifier("only absolute stdlib import declarations are supported")
    # Original MBPP task 596 calls sys.getsizeof while its import is in the
    # reference solution. This one pure primitive-only intrinsic is explicit;
    # arbitrary sys attributes are never made available to the evaluator.
    bindings.setdefault("sys", ("sys", None))
    return bindings


def _validate(node: ast.AST, bindings: dict, candidate_names: frozenset[str] | None,
              depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise UnsupportedVerifier("assertion AST exceeds depth limit")
    def recurse(child):
        return _validate(child, bindings, candidate_names, depth + 1)
    if isinstance(node, ast.Constant):
        try:
            encode_value(node.value)
        except (WireValueError, UnicodeError) as exc:
            raise UnsupportedVerifier("unsupported or oversized assertion literal") from exc
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for child in node.elts:
            recurse(child)
    elif isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if key is None:
                raise UnsupportedVerifier("dictionary unpacking is unsupported")
            recurse(key)
            recurse(value)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        recurse(node.operand)
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        recurse(node.left)
        recurse(node.right)
    elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        for value in node.values:
            recurse(value)
    elif isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        recurse(node.left)
        for value in node.comparators:
            recurse(value)
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and _identifier(node.func.id):
            if candidate_names is not None and node.func.id in candidate_names:
                pass
            elif node.func.id in bindings:
                module, symbol = bindings[node.func.id]
                if (module, symbol) not in _PURE_CALLS:
                    raise UnsupportedVerifier("imported host call is not allowlisted")
            elif candidate_names is not None and node.func.id not in _BUILTINS:
                raise UnsupportedVerifier("candidate call is absent from the frozen public interface")
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            module, symbol = bindings.get(node.func.value.id, (None, None))
            if symbol is not None or (module, node.func.attr) not in _PURE_CALLS:
                raise UnsupportedVerifier("attribute host call is not allowlisted")
        else:
            raise UnsupportedVerifier("only named candidate or allowlisted pure calls are supported")
        for arg in node.args:
            recurse(arg)
        names = set()
        for keyword in node.keywords:
            if not _identifier(keyword.arg) or keyword.arg in names:
                raise UnsupportedVerifier("keyword unpacking or duplicate keywords are unsupported")
            names.add(keyword.arg)
            recurse(keyword.value)
    elif isinstance(node, ast.Name):
        module, symbol = bindings.get(node.id, (None, None))
        if module != "math" or symbol not in _MATH_CONSTANTS:
            raise UnsupportedVerifier("free names are unsupported outside candidate calls")
    elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        module, symbol = bindings.get(node.value.id, (None, None))
        if module != "math" or symbol is not None or node.attr not in _MATH_CONSTANTS:
            raise UnsupportedVerifier("attribute access is not allowlisted")
    elif isinstance(node, ast.Subscript):
        recurse(node.value)
        recurse(node.slice)
    elif isinstance(node, ast.Slice):
        for child in (node.lower, node.upper, node.step):
            if child is not None:
                recurse(child)
    else:
        raise UnsupportedVerifier(f"unsupported assertion node: {type(node).__name__}")


@dataclass(frozen=True)
class VerifierPlan:
    expressions: tuple[ast.AST, ...]
    imports: tuple[str, ...]
    bindings: dict[str, tuple[str, str | None]]
    candidate_names: frozenset[str] | None

    def check(self, call: Callable[[str, list, dict], Any], *, truth_call=None, progress=None) -> dict:
        """Evaluate assertions; request candidate truthiness only in boolean contexts.

        ``truth_call`` performs the truth conversion inside the container. This
        supports truthy opaque returns such as re.Match without reconstructing
        candidate objects or invoking their __bool__ on the controller. Value
        comparisons, arithmetic, call arguments and subscripts still use the
        original strict primitive-value RPC. The optional callback keeps pure
        primitive test callers compatible.
        """
        calls = [0]

        def bounded(value):
            encode_value(value)
            return value

        def invoke_candidate(name, args, kwargs, *, truth_context=False):
            calls[0] += 1
            if calls[0] > 128:
                raise WireValueError("candidate call count exceeds evaluator budget")
            if truth_context and truth_call is not None:
                value = truth_call(name, args, kwargs)
                if type(value) is not bool:
                    raise WireValueError("candidate truth projection must return an exact boolean")
                return bounded(value)
            return bounded(call(name, args, kwargs))

        def evaluate(node, *, truth_context=False):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                constructor = {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)]
                return constructor(evaluate(value) for value in node.elts)
            if isinstance(node, ast.Dict):
                return {evaluate(key): evaluate(val) for key, val in zip(node.keys, node.values)}
            if isinstance(node, ast.UnaryOp):
                return bounded(_UNARY[type(node.op)](evaluate(node.operand, truth_context=isinstance(node.op, ast.Not))))
            if isinstance(node, ast.BinOp):
                left, right = evaluate(node.left), evaluate(node.right)
                if isinstance(node.op, ast.Pow):
                    if type(right) not in (int, float) or abs(right) > 1024:
                        raise WireValueError("power exponent exceeds evaluator budget")
                    if type(left) is int and type(right) is int and right > 0 and left.bit_length() * right > MAX_INTEGER_BITS:
                        raise WireValueError("power result exceeds evaluator budget")
                if isinstance(node.op, (ast.LShift, ast.RShift)) and (type(right) is not int or not 0 <= right <= MAX_INTEGER_BITS):
                    raise WireValueError("shift exceeds evaluator budget")
                if isinstance(node.op, ast.Mod) and type(left) is str:
                    raise WireValueError("string formatting is outside the evaluator language")
                if isinstance(node.op, ast.Mult):
                    sequence, amount = (left, right) if type(left) in (list, tuple, str) else (right, left)
                    if type(sequence) in (list, tuple, str) and type(amount) is int and len(sequence) * max(0, amount) > MAX_NODES:
                        raise WireValueError("sequence repetition exceeds evaluator budget")
                return bounded(_BINARY[type(node.op)](left, right))
            if isinstance(node, ast.BoolOp):
                result = evaluate(node.values[0], truth_context=truth_context)
                for value in node.values[1:]:
                    if isinstance(node.op, ast.And) and not result:
                        break
                    if isinstance(node.op, ast.Or) and result:
                        break
                    result = evaluate(value, truth_context=truth_context)
                return result
            if isinstance(node, ast.Compare):
                left = evaluate(node.left)
                for op, right_node in zip(node.ops, node.comparators):
                    right = evaluate(right_node)
                    if not _COMPARE[type(op)](left, right):
                        return False
                    left = right
                return True
            if isinstance(node, ast.Call):
                args = [evaluate(arg) for arg in node.args]
                kwargs = {kw.arg: evaluate(kw.value) for kw in node.keywords}
                if isinstance(node.func, ast.Attribute):
                    function = _PURE_CALLS[(self.bindings[node.func.value.id][0], node.func.attr)]
                elif self.candidate_names is not None and node.func.id in self.candidate_names:
                    return invoke_candidate(node.func.id, args, kwargs, truth_context=truth_context)
                elif node.func.id in self.bindings:
                    function = _PURE_CALLS[self.bindings[node.func.id]]
                elif node.func.id in _BUILTINS:
                    function = _BUILTINS[node.func.id]
                else:
                    return invoke_candidate(node.func.id, args, kwargs, truth_context=truth_context)
                return bounded(function(*args, **kwargs))
            if isinstance(node, ast.Name):
                return _MATH_CONSTANTS[self.bindings[node.id][1]]
            if isinstance(node, ast.Attribute):
                return _MATH_CONSTANTS[node.attr]
            if isinstance(node, ast.Subscript):
                return bounded(evaluate(node.value)[evaluate(node.slice)])
            if isinstance(node, ast.Slice):
                return slice(*(None if child is None else evaluate(child)
                               for child in (node.lower, node.upper, node.step)))
            raise UnsupportedVerifier("unreachable unsupported assertion node")

        passed = 0
        for expression in self.expressions:
            if not evaluate(expression, truth_context=True):
                return {"success": False, "tests_passed": passed,
                        "tests_total": len(self.expressions), "candidate_calls": calls[0]}
            passed += 1
            if progress is not None:
                progress(passed)
        return {"success": True, "tests_passed": passed,
                "tests_total": len(self.expressions), "candidate_calls": calls[0]}


def compile_verifier(tests: list[str], imports: list[str], *,
                     candidate_names: list[str] | None = None) -> VerifierPlan:
    """Resolve declared public candidate names before trusted host intrinsics.

    A frozen name list also rejects undeclared candidate calls. The low-level
    None default retains implicit non-builtin targets for standalone callers.
    Never derive these declarations from untrusted candidate source.
    """
    declared_names = _declared_candidate_names(candidate_names)
    bindings = _imports(imports)
    if not isinstance(tests, list) or not 1 <= len(tests) <= 128:
        raise UnsupportedVerifier("tests must be a nonempty bounded list")
    if any(not isinstance(text, str) for text in tests) or sum(map(len, tests)) > 131072:
        raise UnsupportedVerifier("assertion sources exceed the text budget")
    expressions = []
    for index, text in enumerate(tests, 1):
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise UnsupportedVerifier(f"assertion {index} cannot be parsed") from exc
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
            raise UnsupportedVerifier("each test must contain exactly one assert statement")
        assertion = tree.body[0]
        if assertion.msg is not None and not (isinstance(assertion.msg, ast.Constant) and type(assertion.msg.value) is str):
            raise UnsupportedVerifier("only a literal assertion message is supported")
        if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
            raise UnsupportedVerifier("assertion AST exceeds node budget")
        _validate(assertion.test, bindings, declared_names)
        expressions.append(assertion.test)
    return VerifierPlan(tuple(expressions), tuple(imports), bindings, declared_names)


def validate_verifier(tests: list[str], imports: list[str], *,
                      candidate_names: list[str] | None = None) -> list[str]:
    try:
        compile_verifier(tests, imports, candidate_names=candidate_names)
    except (UnsupportedVerifier, ValueError, TypeError, RecursionError, OverflowError) as exc:
        return [str(exc)]
    return []
