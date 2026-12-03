"""Check a pinned tokenizer against admitted train/dev without loading weights.

Example: PYTHONPATH=src python scripts/check_sft_tokenizer.py \
    --config configs/qwen35_2b_sft_pilot.json \
    --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
    --output-dir outputs/qwen35-tokenizer-check

A clean committed checkout and a new output directory are required. This check
downloads tokenizer assets only, prepares the actual train/dev responses, and
never reads held-out test contents or invokes a model or trainer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def check_tokenizer(config_path: Path, admission_path: Path, output_dir: Path) -> dict[str, Any]:
    """Persist tokenizer-only evidence, or an explicit failed report, in a new directory."""
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "sft_tokenizer_check",
        "status": "validation_failed",
        "ok": False,
        "scope": "pinned tokenizer template and response-only train/dev preparation",
        "training_executed": False,
        "model_weights_loaded": False,
        "model_forward_executed": False,
        "model_quality_evaluated": False,
        "gpu_compatibility_verified": False,
        "test_contents_opened": False,
        "held_out_fingerprint_verified": False,
        "row_preparation": {},
        "errors": [],
        "created_at": datetime.now(UTC).isoformat(),
    }
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        report["errors"].append("output directory already exists; use a new directory")
        return report
    owned_output = False
    tracked: dict[Path, str] = {}
    code_revision = None
    stage = "launcher validation"
    try:
        from posttrainlab.cli import code_checkout
        from posttrainlab.sft import SFTPreparationError, prepare_sft_rows
        from posttrainlab.training_run import (
            _admitted_splits,
            _input_changes,
            _read_hashed,
            launch_sft,
        )

        config_path = Path(config_path).resolve()
        admission_path = Path(admission_path).resolve()
        output = output.resolve()
        preflight = launch_sft(config_path, admission_path, output, check_only=True)
        # check_only never creates a run directory. Creation remains exclusive.
        output.mkdir(parents=True, exist_ok=False)
        owned_output = True
        report["launch_validation"] = {
            "ok": preflight["ok"],
            "status": preflight["status"],
            "check_only": True,
        }
        if not preflight["ok"]:
            raise ValueError("launcher validation failed: " + "; ".join(preflight["errors"]))
        report["identity"] = preflight["identity"]
        report["run_identity"] = preflight["run_identity"]
        identity = preflight["identity"]
        code_revision = identity["code_revision"]
        tracked = {
            config_path: identity["config_sha256"],
            admission_path: identity["admission_sha256"],
        }
        stage = "binding validated input bytes"
        config, config_hash = _read_hashed(config_path)
        manifest, manifest_hash = _read_hashed(admission_path)
        if config_hash != tracked[config_path] or manifest_hash != tracked[admission_path]:
            raise ValueError("config or admission changed after launcher validation")
        selected = _admitted_splits(manifest, admission_path.parent)
        report["source"] = manifest["source"]
        partitions = {}
        for split in ("train", "dev"):
            entry = selected[split]
            tracked[entry["path"]] = entry["sha256"]
            payload = entry["path"].read_bytes()
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError(f"{split} bytes changed after launcher validation")
            # These exact bytes already passed strict JSON/schema validation.
            # Only byte newline delimiters are JSONL boundaries (not U+2028).
            partitions[split] = [json.loads(line) for line in payload.split(b"\n") if line]
            if len(partitions[split]) != entry["records"]:
                raise ValueError(f"{split} count differs from admitted metadata")

        stage = "loading pinned tokenizer"
        report["status"] = "checking"
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["id"],
            revision=config["model"]["revision"],
            trust_remote_code=False,
        )
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("tokenizer needs an existing pad token or EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        template = tokenizer.get_chat_template()
        if not isinstance(template, str) or not template:
            raise ValueError("a nonempty tokenizer chat template is required")
        report["chat_template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
        report["tokenizer"] = {
            "id": config["model"]["id"],
            "revision": config["model"]["revision"],
            "trust_remote_code": False,
            "class": type(tokenizer).__name__,
            "loading_api": "AutoTokenizer",
        }
        stage = "preparing train/dev responses"
        for split, records in partitions.items():
            try:
                _, preparation = prepare_sft_rows(records, tokenizer, config["sft"]["max_length"])
            except SFTPreparationError as exc:
                preparation = exc.report
                report["errors"].append(f"{split} preparation failed: {exc}")
            report["row_preparation"][split] = preparation
        report["ok"] = not report["errors"]
        report["status"] = "validated" if report["ok"] else "failed"
    except Exception as exc:  # noqa: BLE001 - Persist dependency/tokenizer failures as failed evidence.
        report["errors"].append(f"{stage}: {type(exc).__name__}: {exc}")
        report["status"] = "validation_failed" if code_revision is None else "failed"
        report["ok"] = False
    finally:
        if code_revision is not None:
            # Recheck all consumed byte streams even if tokenizer loading failed.
            changes = _input_changes(tracked)
            try:
                head, dirty = code_checkout()
                if dirty or head != code_revision:
                    changes.append("source checkout changed during tokenizer validation")
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                changes.append(f"cannot recheck source checkout: {type(exc).__name__}")
            if changes:
                report["errors"].extend(changes)
                report.update(ok=False, status="invalidated")
        report["completed_at"] = datetime.now(UTC).isoformat()
        if owned_output:
            try:
                with (output / "tokenizer_result.json").open("x", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
                    )
            except (OSError, ValueError, TypeError) as exc:
                report["errors"].append(f"cannot persist tokenizer report: {type(exc).__name__}")
                report.update(ok=False, status="failed")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = check_tokenizer(args.config, args.admission, args.output_dir)
    print(
        json.dumps(
            {
                "ok": result["ok"],
                "status": result["status"],
                "training_executed": False,
                "model_quality_evaluated": False,
                "row_preparation": result["row_preparation"],
                "errors": result["errors"],
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
