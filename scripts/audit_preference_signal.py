"""Reconcile a full TRAIN sampling ledger, including a completed zero-pair collection."""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from posttrainlab.code_eval import _write_json
from posttrainlab.preferences import preference_signal

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-fixture", action="store_true")
    args = parser.parse_args()
    report = preference_signal(args.manifest, allow_fixture=args.allow_fixture)
    _write_json(args.output, report)
    print(report)
