"""Small offline-first CLI for experiment integrity, with machine-readable outcomes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .data import audit_dataset
from .doctor import doctor
from .evaluation import summarize_results
from .provenance import build_run_manifest, inspect_upstream_snapshot, validate_config
from .trajectory import audit_trajectories


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def code_checkout() -> tuple[str, bool]:
    """Bind identity to this loaded source package, never to an unrelated CWD."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "pyproject.toml").is_file():
        raise ValueError("plan requires an editable PostTrainLab source checkout")
    git = ["git", "-C", str(root)]
    top = Path(subprocess.check_output([*git, "rev-parse", "--show-toplevel"], text=True).strip()).resolve()
    if top != root:
        raise ValueError("loaded package is not at the root of its own Git checkout")
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output([*git, "status", "--porcelain"], text=True).strip())
    return head, dirty


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PostTrainLab experiment integrity tools")
    parser.add_argument("--output", type=Path, help="create a new report file (never overwrite)")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("doctor")
    check.add_argument("--training", action="store_true")
    check.add_argument("--require-gpu", action="store_true")
    data = commands.add_parser("data-audit")
    data.add_argument("paths", nargs="+", type=Path)
    data.add_argument("--allowed-license", action="append", default=[])
    trajectories = commands.add_parser("trajectory-audit")
    trajectories.add_argument("path", type=Path)
    evaluation = commands.add_parser("summarize-eval")
    evaluation.add_argument("path", type=Path)
    config = commands.add_parser("check-config")
    config.add_argument("path", type=Path)
    sources = commands.add_parser("check-evidence")
    sources.add_argument("path", type=Path)
    sources.add_argument("--as-of", required=True, help="YYYY-MM-DD, explicit to make CI deterministic")
    sources.add_argument("--max-age-days", type=int, default=30)
    manifest = commands.add_parser("plan")
    manifest.add_argument("--config", type=Path, required=True)
    manifest.add_argument("--protocol", type=Path, required=True)
    manifest.add_argument("--data", type=Path, nargs="+", required=True)
    manifest.add_argument("--allow-fixture", action="store_true")
    fetch = commands.add_parser("fetch-data", help="download a pinned public source with SHA256 verification")
    fetch.add_argument("--source", type=Path, required=True)
    fetch.add_argument("--destination", type=Path, required=True)
    prepare = commands.add_parser("prepare-data", help="admit MBPP with deterministic leakage quarantine")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--raw", type=Path, required=True)
    prepare.add_argument("--destination", type=Path, required=True)
    sft_check = commands.add_parser("check-sft-config")
    sft_check.add_argument("path", type=Path)
    sft = commands.add_parser("sft", help="run supervised training on admitted train/dev files")
    sft.add_argument("--config", type=Path, required=True)
    sft.add_argument("--admission", type=Path, required=True)
    sft.add_argument("--run-dir", type=Path, required=True)
    sft.add_argument("--check-only", action="store_true")
    sandbox_check = commands.add_parser("sandbox-doctor", help="verify the isolated Docker execution backend")
    sandbox_check.add_argument("--protocol", type=Path, required=True)
    eval_prepare = commands.add_parser("prepare-code-eval", help="freeze public tasks and separate verifiers")
    eval_prepare.add_argument("--admission", type=Path, required=True)
    eval_prepare.add_argument("--protocol", type=Path, required=True)
    eval_prepare.add_argument("--output-dir", type=Path, required=True)
    eval_prepare.add_argument("--split", choices=("test", "dev"), default="test")
    gen_check = commands.add_parser("check-generation-config")
    gen_check.add_argument("path", type=Path)
    generate = commands.add_parser("generate-code", help="generate one immutable-budget candidate per public task")
    generate.add_argument("--config", type=Path, required=True)
    generate.add_argument("--bundle", type=Path, required=True)
    generate.add_argument("--run-dir", type=Path, required=True)
    code_eval = commands.add_parser("evaluate-code", help="evaluate the complete frozen split in isolated containers")
    code_eval.add_argument("--bundle", type=Path, required=True)
    code_eval.add_argument("--predictions", type=Path, required=True)
    code_eval.add_argument("--generation-manifest", type=Path, required=True)
    code_eval.add_argument("--output-dir", type=Path, required=True)
    code_eval.add_argument("--allow-fixture", action="store_true")
    compare = commands.add_parser("compare-code-eval", help="paired comparison under matching tasks and budgets")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            result = doctor(training=args.training, require_gpu=args.require_gpu)
        elif args.command == "data-audit":
            result = audit_dataset(args.paths, set(args.allowed_license) or None)
        elif args.command == "trajectory-audit":
            result = audit_trajectories(args.path)
        elif args.command == "summarize-eval":
            result = summarize_results(args.path)
        elif args.command == "check-config":
            errors = validate_config(_read(args.path))
            result = {"ok": not errors, "errors": errors, "training_executed": False}
        elif args.command == "check-evidence":
            result = inspect_upstream_snapshot(args.path, args.as_of, args.max_age_days)
        elif args.command == "fetch-data":
            from .ingestion import fetch_mbpp
            result = fetch_mbpp(_read(args.source), args.destination)
        elif args.command == "prepare-data":
            from .ingestion import import_mbpp
            result = import_mbpp(args.raw, args.destination, _read(args.source))
        elif args.command == "check-sft-config":
            from .sft import validate_sft_config
            errors = validate_sft_config(_read(args.path))
            result = {"ok": not errors, "errors": errors, "training_executed": False}
        elif args.command == "sft":
            from .training_run import launch_sft
            result = launch_sft(args.config, args.admission, args.run_dir, check_only=args.check_only)
        elif args.command == "sandbox-doctor":
            from .sandbox import DockerSandbox
            result = DockerSandbox(_read(args.protocol)["sandbox"]).preflight()
        elif args.command == "prepare-code-eval":
            from .code_eval import prepare_eval_bundle
            result = prepare_eval_bundle(args.admission, args.protocol, args.output_dir, split=args.split)
        elif args.command == "check-generation-config":
            from .generation import validate_generation_config
            errors = validate_generation_config(_read(args.path))
            result = {"ok": not errors, "errors": errors, "model_execution_verified": False}
        elif args.command == "generate-code":
            from .generation import generate_candidates
            result = generate_candidates(args.config, args.bundle, args.run_dir)
        elif args.command == "evaluate-code":
            from .code_eval import evaluate_candidates
            result = evaluate_candidates(args.bundle, args.predictions, args.generation_manifest,
                                         args.output_dir, allow_fixture=args.allow_fixture)
        elif args.command == "compare-code-eval":
            from .comparison import compare_evaluations
            result = compare_evaluations(args.left, args.right)
        elif args.command == "plan":
            head, dirty = code_checkout()
            result = build_run_manifest(_read(args.config), args.data, _read(args.protocol),
                                        head, dirty=dirty, allow_fixture=args.allow_fixture)
        rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(rendered)
        print(rendered, end="")
        return 0 if result["ok"] else 2
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"ok": False, "errors": [str(exc)]}, ensure_ascii=False), file=sys.stderr)
        return 2

