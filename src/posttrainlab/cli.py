"""Small offline-first CLI for experiment integrity, with machine-readable outcomes."""

from __future__ import annotations

import argparse
import json
import os
import signal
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
    if os.environ.get("POSTTRAINLAB_MANAGED_STAGE") == "1":
        def terminate_stage(signum, frame):
            # Let DockerSandbox finally blocks run before the parent resorts
            # to a bounded forced kill. A cancelled stage cannot be successful.
            raise KeyboardInterrupt("managed experiment stage received SIGTERM")
        signal.signal(signal.SIGTERM, terminate_stage)
    parser = argparse.ArgumentParser(description="PostTrainLab experiment integrity tools")
    parser.add_argument("--output", type=Path, help="create a new report file (never overwrite)")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("doctor")
    check.add_argument("--training", action="store_true")
    check.add_argument("--require-gpu", action="store_true")
    commands.add_parser("gpu-doctor", help="check the pinned CUDA environment and backend policy; no model download")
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
    repair_sft = commands.add_parser("repair-sft", help="train final-assistant SFT from admitted TRAIN repair episodes")
    repair_sft.add_argument("--config", type=Path, required=True)
    repair_sft.add_argument("--admission", type=Path, required=True)
    repair_sft.add_argument("--export", type=Path, required=True)
    repair_sft.add_argument("--source-run", type=Path, required=True)
    repair_sft.add_argument("--run-dir", type=Path, required=True)
    repair_sft.add_argument("--check-only", action="store_true")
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
    rl_prepare = commands.add_parser("prepare-rl-tasks", help="freeze train-only tasks and isolated verifiers")
    rl_prepare.add_argument("--admission", type=Path, required=True)
    rl_prepare.add_argument("--protocol", type=Path, required=True)
    rl_prepare.add_argument("--output-dir", type=Path, required=True)
    grpo_check = commands.add_parser("check-grpo-config")
    grpo_check.add_argument("path", type=Path)
    grpo = commands.add_parser("grpo", help="run synchronous GRPO with fail-closed Docker rewards")
    grpo.add_argument("--config", type=Path, required=True)
    grpo.add_argument("--bundle", type=Path, required=True)
    grpo.add_argument("--run-dir", type=Path, required=True)
    grpo.add_argument("--sft-run", type=Path)
    grpo.add_argument("--sft-reload", type=Path)
    grpo.add_argument("--check-only", action="store_true")
    preference_check = commands.add_parser("check-preference-config")
    preference_check.add_argument("path", type=Path)
    preferences = commands.add_parser("collect-preferences", help="sample fixed verified SFT and score train-only candidates in Docker")
    preferences.add_argument("--config", type=Path, required=True)
    preferences.add_argument("--bundle", type=Path, required=True)
    preferences.add_argument("--run-dir", type=Path, required=True)
    preferences.add_argument("--sft-run", type=Path, required=True)
    preferences.add_argument("--sft-reload", type=Path, required=True)
    preferences.add_argument("--check-only", action="store_true")
    dpo_check = commands.add_parser("check-dpo-config")
    dpo_check.add_argument("path", type=Path)
    dpo = commands.add_parser("dpo", help="continue verified SFT with completion-only DPO and a frozen SFT reference")
    dpo.add_argument("--config", type=Path, required=True)
    dpo.add_argument("--bundle", type=Path, required=True)
    dpo.add_argument("--run-dir", type=Path, required=True)
    dpo.add_argument("--sft-run", type=Path, required=True)
    dpo.add_argument("--sft-reload", type=Path, required=True)
    dpo.add_argument("--check-only", action="store_true")
    for method in ("sft", "grpo", "dpo"):
        reload_check = commands.add_parser(
            f"verify-{method}-reload",
            help=f"compare a fresh-process reload to pre-save {method.upper()} probes",
        )
        reload_check.add_argument("--training-run", type=Path, required=True)
        reload_check.add_argument("--report", type=Path, required=True)
        reload_check.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        reload_check.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    experiment = commands.add_parser("experiment", help="run base/SFT with optional parallel DPO and GRPO branches")
    experiment.add_argument("--config", type=Path, required=True)
    experiment.add_argument("--run-dir", type=Path, required=True)
    experiment.add_argument("--check-only", action="store_true")
    repair_prepare = commands.add_parser("prepare-code-repair", help="freeze public feedback and terminal-only assertions")
    repair_prepare.add_argument("--source-bundle", type=Path, required=True)
    repair_prepare.add_argument("--protocol", type=Path, required=True)
    repair_prepare.add_argument("--output-dir", type=Path, required=True)
    repair_prepare.add_argument("--allow-fixture", action="store_true")
    repair_run = commands.add_parser("repair-code", help="run bounded full-program model repair with terminal-only grading")
    repair_run.add_argument("--config", type=Path, required=True)
    repair_run.add_argument("--bundle", type=Path, required=True)
    repair_run.add_argument("--run-dir", type=Path, required=True)
    paired = commands.add_parser("repair-paired", help="compare two feedback policies from one shared first attempt")
    paired.add_argument("--config", type=Path, required=True)
    paired.add_argument("--bundle", type=Path, required=True)
    paired.add_argument("--run-dir", type=Path, required=True)
    paired_audit = commands.add_parser("compare-repair", help="verify and recompute a complete paired repair comparison")
    paired_audit.add_argument("--run", type=Path, required=True)
    paired_audit.add_argument("--allow-fixture", action="store_true")
    repair_audit = commands.add_parser("audit-code-repair", help="recheck complete repair evidence and semantic accounting")
    repair_audit.add_argument("--run", type=Path, required=True)
    repair_audit.add_argument("--allow-fixture", action="store_true")
    repair_export = commands.add_parser("export-repair-sft", help="export one successful final assistant target per TRAIN episode")
    repair_export.add_argument("--run", type=Path, required=True)
    repair_export.add_argument("--output-dir", type=Path, required=True)
    repair_export.add_argument("--allow-fixture", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            result = doctor(training=args.training, require_gpu=args.require_gpu)
        elif args.command == "gpu-doctor":
            from .gpu_runtime import gpu_doctor
            result = gpu_doctor()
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
        elif args.command == "repair-sft":
            from .repair_training import launch_repair_sft
            result = launch_repair_sft(args.config, args.admission, args.export, args.source_run,
                                      args.run_dir, check_only=args.check_only)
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
        elif args.command == "prepare-rl-tasks":
            from .rl_data import prepare_rl_tasks
            result = prepare_rl_tasks(args.admission, args.protocol, args.output_dir)
        elif args.command == "check-grpo-config":
            from .grpo import validate_grpo_config
            errors = validate_grpo_config(_read(args.path))
            result = {"ok": not errors, "errors": errors, "training_executed": False}
        elif args.command == "grpo":
            from .grpo import launch_grpo
            result = launch_grpo(args.config, args.bundle, args.run_dir,
                                 check_only=args.check_only, sft_run=args.sft_run,
                                 sft_reload=args.sft_reload)
        elif args.command == "check-preference-config":
            from .preferences import validate_preference_config
            errors = validate_preference_config(_read(args.path))
            result = {"ok": not errors, "errors": errors, "model_execution_verified": False}
        elif args.command == "collect-preferences":
            from .preferences import collect_preferences
            result = collect_preferences(args.config, args.bundle, args.run_dir,
                                         sft_run=args.sft_run, sft_reload=args.sft_reload,
                                         check_only=args.check_only)
        elif args.command == "check-dpo-config":
            from .dpo import validate_dpo_config
            errors = validate_dpo_config(_read(args.path))
            result = {"ok": not errors, "errors": errors, "training_executed": False}
        elif args.command == "dpo":
            from .dpo import launch_dpo
            result = launch_dpo(args.config, args.bundle, args.run_dir,
                                sft_run=args.sft_run, sft_reload=args.sft_reload,
                                check_only=args.check_only)
        elif args.command == "verify-sft-reload":
            from .reload import verify_sft_reload
            result = verify_sft_reload(args.training_run, args.report,
                                       device=args.device, dtype=args.dtype)
        elif args.command == "verify-grpo-reload":
            from .reload import verify_grpo_reload
            result = verify_grpo_reload(args.training_run, args.report,
                                       device=args.device, dtype=args.dtype)
        elif args.command == "verify-dpo-reload":
            from .reload import verify_dpo_reload
            result = verify_dpo_reload(args.training_run, args.report,
                                      device=args.device, dtype=args.dtype)
        elif args.command == "experiment":
            from .experiment import run_experiment
            result = run_experiment(args.config, args.run_dir, check_only=args.check_only)
        elif args.command == "prepare-code-repair":
            from .repair_data import prepare_repair_bundle
            result = prepare_repair_bundle(args.source_bundle, args.protocol, args.output_dir,
                                           allow_fixture=args.allow_fixture)
        elif args.command in {"repair-code", "repair-paired"}:
            from .repair import run_repair
            result = run_repair(args.config, args.bundle, args.run_dir, paired=args.command == "repair-paired")
        elif args.command == "compare-repair":
            from .repair import compare_repair_run
            result = compare_repair_run(args.run, allow_fixture=args.allow_fixture)
        elif args.command == "audit-code-repair":
            from .repair import load_repair_run
            result, _ = load_repair_run(args.run, allow_fixture=args.allow_fixture)
        elif args.command == "export-repair-sft":
            from .repair_sft import export_repair_sft
            result = export_repair_sft(args.run, args.output_dir, allow_fixture=args.allow_fixture)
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

