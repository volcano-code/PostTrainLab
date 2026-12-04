#!/usr/bin/env python3
"""Independently reload a completed real GRPO adapter and compare pre-save probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttrainlab.reload import verify_grpo_reload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    args = parser.parse_args()
    report = verify_grpo_reload(args.training_run, args.output, device=args.device, dtype=args.dtype)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
