"""CPU-only end-to-end checks using benign synthetic candidates and the real Docker worker."""
import argparse
import json
from pathlib import Path

from posttrainlab.cli import code_checkout
from posttrainlab.code_eval import _write_json
from posttrainlab.repair import _check_execution
from posttrainlab.repair_interventions import evidence
from posttrainlab.sandbox import DockerSandbox
from posttrainlab.typed_edits import propose_edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = Path(__file__).resolve().parents[1] / "configs/mbpp_code_eval_v1.json"
    revision, dirty = code_checkout()
    sandbox = DockerSandbox(json.loads(config.read_text(encoding="utf-8"))["sandbox"])
    flight = sandbox.preflight()
    if not flight["ok"] or dirty:
        raise RuntimeError("clean committed Docker checkout required")
    cases = [
        ("container", "def f(x): return list(x)", "assert f('abc') == ('a','b','c')", "list", None, True),
        ("module", "def f(x): return math.isqrt(x)", "assert f(9) == 3", None, "NameError", True),
        ("runtime", "def f(x): raise TypeError('private-data')", "assert f(9) == 3", None, "TypeError", False),
        ("join", "def f(x): return x.split()", "assert f('red gold') == 'red gold'", "list", None, True),
        ("reverse", "def f(x): return x[::-1]", "assert f('abc') == 'abc'", "str", None, False),
        ("predicate", "def f(x): return []", "assert f(9)", None, None, False),
    ]
    checked = []
    for name, code, equation, observed, error, can_fix in cases:
        task = {"candidate_names": ["f"], "public_tests": [equation]}
        base, enriched = [sandbox.run(code, [equation], [], candidate_names=["f"], public_diagnostics=enabled, public_structure=enabled)
                          for enabled in (False, True)]
        for result in (base, enriched):
            _check_execution(result, 1)
        if ("diagnostic" in base or "private-data" in json.dumps(enriched) or
                any(base[k] != enriched[k] for k in ("status", "success", "tests_passed", "candidate_calls"))):
            raise RuntimeError("feedback changed grading or leaked an error")
        shape = enriched["structure"]
        if ("structure" in base or (name == "join" and shape["join"] != "space")
                or (name == "reverse" and shape["order"] != "reversed")
                or (name in {"module", "runtime", "predicate"} and shape is not None)
                or "red gold" in json.dumps(enriched)):
            raise RuntimeError("structure metadata invalid or leaked values")
        meta = evidence(task, enriched)
        edits = propose_edits(code, **meta)
        if (meta["observed"], meta["exception_type"], bool(edits)) != (observed, error, can_fix):
            raise RuntimeError("unexpected diagnostic or proposal")
        if can_fix:
            fixed = sandbox.run(edits[0]["code"], [equation], [], candidate_names=["f"])
            _check_execution(fixed, 1)
            if not fixed["success"] or "diagnostic" in fixed:
                raise RuntimeError("fixture repair failed")
        checked.append(dict(name=name, structure=shape, observation=meta, status=base["status"],
                            proposal=edits[0]["rule"] if can_fix else None))
    if sandbox.preflight() != flight or code_checkout() != (revision, False):
        raise RuntimeError("preflight drift")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, dict(checks=checked, code_revision=revision, preflight=flight, ok=True,
                                  evidence_level="software_fixture", model_quality_evaluated=False))


if __name__ == "__main__":
    main()
