"""Check pinned generation metadata without model weights, forwards, or a GPU.

Only config.json, tokenizer_config.json and an optional generation_config.json
are downloaded. A new --output JSON file records software-metadata evidence;
successful resolution is not evidence of pretrained inference or model quality.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from types import MethodType, SimpleNamespace


def _special_token_id(metadata: dict, name: str) -> int | None:
    token = metadata.get(name)
    if token is None:
        return None
    if isinstance(token, dict):
        token = token.get("content")
    if not isinstance(token, str) or not token:
        raise ValueError(f"tokenizer metadata has an invalid {name}")
    decoder = metadata.get("added_tokens_decoder")
    if not isinstance(decoder, dict):
        raise ValueError("tokenizer metadata lacks an added_tokens_decoder")
    matches = []
    for key, value in decoder.items():
        if isinstance(value, dict) and value.get("content") == token:
            if not isinstance(key, str) or not key.isascii() or not key.isdigit():
                raise ValueError("tokenizer metadata has a noninteger special-token ID")
            matches.append(int(key))
    if len(matches) != 1:
        raise ValueError(f"metadata does not identify exactly one {name}; no token ID will be guessed")
    return matches[0]


def check_metadata(config_path: Path, output: Path) -> dict:
    report = {
        "schema_version": 1, "kind": "generation_metadata_compatibility",
        "ok": False, "status": "validation_failed", "evidence_level": "software_metadata",
        "model_weights_loaded": False, "model_forward_executed": False,
        "model_execution_verified": False, "model_quality_evaluated": False,
        "gpu_compatibility_verified": False, "training_executed": False,
        "test_contents_opened": False,
        "created_at": datetime.now(UTC).isoformat(), "errors": [],
    }
    handle = None
    tracked = {}
    stage = "validating input and reserving a new output file"
    try:
        from posttrainlab.cli import code_checkout
        from posttrainlab.generation import _decode_configs, validate_generation_config
        from posttrainlab.provenance import canonical_sha256, file_sha256
        from posttrainlab.training_run import _input_changes, _read_hashed

        output = Path(output)
        if output.exists() or output.is_symlink():
            raise ValueError("output file already exists; use a new path")
        output.parent.mkdir(parents=True, exist_ok=True)
        handle = output.open("x", encoding="utf-8")
        config_path = Path(config_path).resolve()
        config, digest = _read_hashed(config_path)
        errors = validate_generation_config(config)
        if errors:
            raise ValueError("; ".join(errors))
        tracked[config_path] = digest
        generation_module = Path(__file__).resolve().parents[1] / "src/posttrainlab/generation.py"
        tracked[generation_module] = file_sha256(generation_module)
        tracked[Path(__file__).resolve()] = file_sha256(Path(__file__).resolve())
        head, dirty = code_checkout()
        report.update({
            "model": config["model"], "config_sha256": digest,
            "generation_config_sha256": canonical_sha256(config["generation"]),
            "code_revision": head, "code_dirty": dirty,
            "checker_sha256": tracked[Path(__file__).resolve()],
            "generation_module_sha256": tracked[generation_module],
            "scope": "configuration and special-token metadata only; no tokenizer prompt or model execution",
        })
        os.environ["USE_HUB_KERNELS"] = "NO"
        stage = "loading pinned configuration metadata"
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import RemoteEntryNotFoundError
        from transformers import AutoConfig, GenerationConfig
        from transformers.generation.utils import GenerationMixin

        if importlib.metadata.version("transformers") != "5.25.1":
            raise RuntimeError("the verified generation metadata API baseline is transformers==5.25.1")
        report["packages"] = {
            name: importlib.metadata.version(name)
            for name in ("transformers", "huggingface_hub", "torch")
        }
        hub_files = {}

        def metadata_file(filename: str) -> Path:
            path = Path(hf_hub_download(
                config["model"]["id"], filename, revision=config["model"]["revision"],
            ))
            hub_files[filename] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
            tracked[path] = hub_files[filename]["sha256"]
            return path

        model_config_path = metadata_file("config.json")
        model_config = AutoConfig.from_pretrained(
            str(model_config_path.parent), trust_remote_code=False, local_files_only=True,
        )
        text_config = model_config.get_text_config()
        try:
            checkpoint_path = metadata_file("generation_config.json")
        except RemoteEntryNotFoundError:
            base = GenerationConfig.from_model_config(text_config)
            generation_source = "derived_from_pinned_text_config; generation_config.json absent"
        else:
            checkpoint, _ = _read_hashed(checkpoint_path)
            base = GenerationConfig.from_dict(checkpoint)
            generation_source = "pinned generation_config.json"
        tokenizer_path = metadata_file("tokenizer_config.json")
        tokenizer_metadata, _ = _read_hashed(tokenizer_path)
        tokenizer_eos = _special_token_id(tokenizer_metadata, "eos_token")
        pad_id = _special_token_id(tokenizer_metadata, "pad_token")
        if pad_id is None:
            pad_id = tokenizer_eos
        if pad_id is None:
            raise ValueError("tokenizer metadata lacks both PAD and EOS")
        proxy = SimpleNamespace(generation_config=base)
        proxy._prepare_generation_config = MethodType(GenerationMixin._prepare_generation_config, proxy)
        tokenizer = SimpleNamespace(
            eos_token_id=tokenizer_eos, pad_token_id=pad_id,
            eos_token=tokenizer_metadata.get("eos_token"),
        )
        stage = "resolving the frozen greedy configuration"
        _, resolved, eos_ids = _decode_configs(proxy, tokenizer, config["generation"]["max_new_tokens"])
        resolved_dict = resolved.to_dict()
        if (resolved.do_sample is not False or resolved.num_beams != 1
                or resolved.num_return_sequences != 1
                or resolved.max_new_tokens != config["generation"]["max_new_tokens"]):
            raise ValueError("resolved metadata differs from the fixed greedy generation profile")
        report.update({
            "ok": True, "status": "validated", "hub_files": hub_files,
            "generation_config_source": generation_source,
            "source_model_type": model_config.model_type, "text_model_type": text_config.model_type,
            "tokenizer_config_sha256": hub_files["tokenizer_config.json"]["sha256"],
            "checkpoint_generation_config": base.to_dict(),
            "resolved_generation_config": resolved_dict,
            "resolved_generation_config_sha256": canonical_sha256(resolved_dict),
            "eos_token_ids": sorted(eos_ids), "tokenizer_eos_token_id": tokenizer_eos,
            "pad_token_id": pad_id, "greedy": True,
            "max_new_tokens": resolved.max_new_tokens,
            "eos_policy": "union of model document-end and tokenizer chat-turn-end markers",
            "requested_execution_policy": {"hub_kernels": False, "attention_implementation": "sdpa"},
        })
    except Exception as exc:  # noqa: BLE001 - Persist failed metadata checks as explicit evidence.
        report["errors"].append(f"{stage}: {type(exc).__name__}: {exc}")
        report.update(ok=False, status="failed")
    finally:
        if tracked:
            changes = _input_changes(tracked)
            if changes:
                report["errors"].extend(changes)
                report.update(ok=False, status="invalidated")
        report["completed_at"] = datetime.now(UTC).isoformat()
        if handle is not None:
            with handle:
                handle.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = check_metadata(args.config, args.output)
    print(json.dumps({
        key: report.get(key) for key in (
            "ok", "status", "evidence_level", "model_weights_loaded", "model_forward_executed",
            "model_quality_evaluated", "eos_token_ids", "resolved_generation_config_sha256", "errors",
        )
    }, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
