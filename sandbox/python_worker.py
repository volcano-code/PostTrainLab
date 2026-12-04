"""Candidate-only container worker. Never run this file on the host for grading.

The controller sends source and typed function arguments, never test assertions
or expected outputs. Responses are untrusted values, not a pass/fail authority.
"""

from __future__ import annotations

import contextlib
from collections import Counter
import io
import json
import math
import sys


MAX_NODES = 8192
MAX_TEXT = 65536
MAX_DEPTH = 32
MAX_INTEGER_BITS = 4096


def encode_value(value, depth=0, budget=None):
    budget = [0, 0] if budget is None else budget
    budget[0] += 1
    if depth > MAX_DEPTH or budget[0] > MAX_NODES:
        raise ValueError("value limit")
    kind = type(value)
    if value is None:
        return {"t": "none"}
    if kind is bool:
        return {"t": "bool", "v": value}
    if kind is int:
        if value.bit_length() > MAX_INTEGER_BITS:
            raise ValueError("integer limit")
        return {"t": "int", "v": str(value)}
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("nonfinite value")
        return {"t": "float", "v": value}
    if kind is complex:
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("nonfinite value")
        return {"t": "complex", "r": value.real, "i": value.imag}
    if kind is str:
        budget[1] += len(value)
        if budget[1] > MAX_TEXT:
            raise ValueError("text limit")
        value.encode("utf-8")
        return {"t": "str", "v": value}
    if kind in (list, tuple, set, frozenset):
        if len(value) > MAX_NODES:
            raise ValueError("sequence limit")
        return {"t": kind.__name__, "v": [encode_value(v, depth + 1, budget) for v in value]}
    if kind in (dict, Counter):
        if len(value) > MAX_NODES:
            raise ValueError("mapping limit")
        # Exact stdlib Counter values (MBPP task 88) cross as plain mapping
        # entries. No custom objects/classes are reconstructed on the host.
        return {"t": "dict", "v": [[encode_value(k, depth + 1, budget),
                                      encode_value(v, depth + 1, budget)] for k, v in dict.items(value)]}
    raise ValueError("unsupported return type")


def decode_value(value, depth=0):
    if depth > MAX_DEPTH or type(value) is not dict:
        raise ValueError("invalid typed argument")
    tag = value.get("t")
    if tag == "none" and set(value) == {"t"}:
        return None
    if tag == "complex" and set(value) == {"t", "r", "i"}:
        return complex(value["r"], value["i"])
    if set(value) != {"t", "v"}:
        raise ValueError("invalid typed argument schema")
    item = value["v"]
    if tag in ("bool", "float", "str"):
        return item
    if tag == "int":
        return int(item)
    constructors = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}
    if tag in constructors:
        return constructors[tag](decode_value(v, depth + 1) for v in item)
    if tag == "dict":
        return {decode_value(k, depth + 1): decode_value(v, depth + 1) for k, v in item}
    raise ValueError("unsupported typed argument")


class BoundedDiscard(io.TextIOBase):
    def __init__(self, limit):
        self.count = 0
        self.limit = limit

    def writable(self):
        return True

    def write(self, text):
        self.count += len(text.encode("utf-8", errors="replace"))
        if self.count > self.limit:
            raise OverflowError("candidate output limit")
        return len(text)


def main():
    # Keep the transport references outside redirected Python stdout. A candidate
    # can still write raw fd 1; the host therefore bounds and validates all bytes.
    transport_in, transport_out = sys.stdin.buffer, sys.stdout.buffer
    namespace = {"__name__": "__candidate__"}
    loaded = False
    output = BoundedDiscard(65536)
    # Bootstrap acknowledgement happens before the controller sends any source.
    # Its absence distinguishes image/runtime startup failures from candidate errors.
    transport_out.write(b'{"event":"ready","protocol":"posttrainlab-function-rpc-v1"}\n')
    transport_out.flush()
    for raw in transport_in:
        request = json.loads(raw)
        identifier = request["id"]
        response = {"id": identifier, "ok": False}
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                if request["op"] == "load" and not loaded:
                    output.limit = request["output_bytes"]
                    # All of this execution happens only inside the container.
                    for declaration in request["imports"]:
                        exec(compile(declaration, "<declared-import>", "exec"), namespace)
                    exec(compile(request["code"], "<candidate>", "exec"), namespace)
                    loaded = True
                    response.update(ok=True, value={"t": "none"})
                elif request["op"] == "call" and loaded:
                    projection = request.get("return_projection", "value")
                    if projection not in ("value", "truth"):
                        raise ValueError("unsupported return projection")
                    function = namespace[request["name"]]
                    if not callable(function):
                        raise TypeError("target is not callable")
                    args = decode_value(request["args"])
                    kwargs = decode_value(request["kwargs"])
                    value = function(*args, **kwargs)
                    if projection == "truth":
                        # Python's truth test (not a replaceable builtins.bool
                        # lookup). Any candidate __bool__/__len__ runs only in
                        # this container, under the same deadline/output caps.
                        value = True if value else False
                    response.update(ok=True, value=encode_value(value))
                else:
                    raise ValueError("invalid worker state")
        except BaseException as exc:
            response.update(error_type=type(exc).__name__)
        transport_out.write(json.dumps(response, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        transport_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
