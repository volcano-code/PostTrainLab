#!/usr/bin/env python3
"""Run the locked environment, CUDA kernel and real Qwen3.5 one-update gate."""

from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path

from posttrainlab.gpu_canary import run_gpu_canary


def main() -> int:
    def terminate(signum, frame):
        raise KeyboardInterrupt("GPU canary received SIGTERM")
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qwen35_2b_sft_pilot.json"))
    parser.add_argument("--greedy-dev", action="store_true",
                        help="Separate three-token greedy DEV diagnostic. Cannot certify the strict BF16 gate.")
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_gpu_canary(args.config, args.admission, args.output_dir, greedy_dev=args.greedy_dev)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
