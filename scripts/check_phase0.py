"""Run CPU acceptance only; never download weights or report model quality."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/phase0-report.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    steps = [
        ("contract_tests", ["-m", "unittest", "discover", "-s", "tests", "-v"]),
        ("cpu_doctor", ["-m", "posttrainlab", "doctor"]),
        ("pilot_config", ["-m", "posttrainlab", "check-config", "configs/qwen35_2b_grpo_pilot.json"]),
        ("preference_config", ["-m", "posttrainlab", "check-preference-config", "configs/qwen35_2b_preferences.json"]),
        ("dpo_config", ["-m", "posttrainlab", "check-dpo-config", "configs/qwen35_2b_dpo_train.json"]),
        ("source_snapshot", ["-m", "posttrainlab", "check-evidence", "evidence/upstreams-2026-12-01.json", "--as-of", "2026-12-01"]),
        ("fixture_admission", ["-m", "posttrainlab", "data-audit", "examples/fixtures/admission.jsonl", "--allowed-license", "Apache-2.0"]),
    ]
    results = []
    for name, command in steps:
        started = time.monotonic()
        proc = subprocess.run([sys.executable, *command], cwd=root, env=env,
                              text=True, capture_output=True, timeout=180)
        result = {"name": name, "passed": proc.returncode == 0,
                  "returncode": proc.returncode, "seconds": round(time.monotonic() - started, 4),
                  "stdout": proc.stdout, "stderr": proc.stderr}
        results.append(result)
        print(f"{name}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
        if not result["passed"]:
            print(proc.stdout + proc.stderr)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
    except subprocess.CalledProcessError:
        revision, dirty = None, True
    report = {
        "schema_version": 1, "scope": "phase0_software_only",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "commit": revision, "dirty": dirty,
        "ok": all(x["passed"] for x in results), "checks": results,
        "training_executed": False, "model_evaluation_executed": False,
        "gpu_compatibility_verified": False,
    }
    output = args.output if args.output.is_absolute() else root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {output}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

