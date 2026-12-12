#!/usr/bin/env python3
"""Check the frozen Phase 3.2 study and estimate generation ceilings offline."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from posttrainlab.phase32 import build_plan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        plan = build_plan(ROOT)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(plan, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
    except (OSError, ValueError, KeyError) as exc:
        print(f"Phase 3.2 preflight failed: {exc}", file=sys.stderr)
        return 2
    print(f"Validated plan {plan['plan_id']} (no execution): {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
