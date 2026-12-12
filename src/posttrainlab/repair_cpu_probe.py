"""Exploratory FP32 replay of a verified CUDA collector, outside formal evaluation.

The CUDA reload identifies the source artifact. It cannot certify a CPU reload.
A second process may independently compare the fixed last-logit fingerprint.
"""

from __future__ import annotations

import copy
import hashlib
import platform
import re
from pathlib import Path

from .code_eval import _self_hash
from .generation import _decode_configs, _generation_adapter, _load_runtime, validate_generation_config
from .provenance import canonical_sha256
from .repair_collection import _check_policy
from .repair_history import history_identity
from .repair_policy import HFRepairPolicy, prepare_repair_prompt
from .training_run import _input_changes, _read_hashed

_PROMPT = "Reply with the word blue."


def _cpu_environment(model) -> dict:
    from importlib.metadata import version
    import torch

    if model.training or any(p.device.type != "cpu" or p.dtype != torch.float32
                             for p in model.parameters()):
        raise ValueError("CPU diagnostics require eval mode and FP32 CPU parameters")
    return {"python": platform.python_version(), "machine": platform.machine(),
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "packages": {k: version(k) for k in ("torch", "peft", "transformers")}}


class CPURepairProbe(HFRepairPolicy):
    """Use the same history and generation code with a distinct diagnostic identity."""

    def verify_unchanged(self) -> dict:
        from .cli import code_checkout

        if self._closed:
            raise ValueError("CPU probe is closed")
        if (self._tokenizer.get_chat_template() != self._template or _input_changes(self._tracked)
                or _generation_adapter(self._source_config, self._config_path) != self._resolved_artifacts
                or code_checkout() != (self._identity["code_revision"], False)
                or _cpu_environment(self._model) != self._identity["environment"]):
            raise ValueError("CPU probe checkout, environment, template or source inventory changed")
        return {"ok": True, "policy_sha256": self._identity["policy_sha256"],
                "tracked_files": len(self._tracked), "artifact_inventory_verified": True}

    def probe_sha256(self) -> str:
        """Hash only the final vocabulary vector of a fixed unrelated prompt."""
        import torch

        if self._closed or self._tokenizer.get_chat_template() != self._template:
            raise ValueError("CPU probe is closed or template changed")
        ids = prepare_repair_prompt([{"role": "user", "content": _PROMPT}], self._tokenizer,
                                    self._config["generation"]["max_prompt_tokens"])
        x = torch.tensor([ids], dtype=torch.long, device="cpu")
        with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
            output = self._model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
            vector = output.logits[0, -1].contiguous()
            if (vector.ndim != 1 or not vector.numel() or vector.device.type != "cpu"
                    or vector.dtype != torch.float32 or not torch.isfinite(vector).all().item()):
                raise ValueError("invalid CPU FP32 last logits")
            return hashlib.sha256(vector.numpy().tobytes()).hexdigest()


def load_cpu_probe(config_path: Path, source_policy: dict) -> CPURepairProbe:
    from .cli import code_checkout

    path = Path(config_path).resolve()
    source, digest = _read_hashed(path)
    head, dirty = code_checkout()
    if dirty or not re.fullmatch("[0-9a-f]{40}", head):
        raise ValueError("CPU probe requires a clean committed checkout")
    _self_hash(source_policy, "policy_sha256")
    if (validate_generation_config(source) or not source.get("sft_run") or not source.get("sft_reload")
            or source["runtime"] != {"device": "cuda", "dtype": "bfloat16"}
            or source_policy.get("fixture") is not False or source_policy.get("code_dirty") is not False
            or source_policy.get("token_accounting") != "model_token_ids"):
        raise ValueError("expected a real, clean CUDA SFT collector with original reload evidence")
    artifacts = _generation_adapter(source, path)
    adapter_path, adapter, tracked = artifacts
    if (not adapter_path or not adapter or adapter.get("training_method") != "sft"
            or adapter.get("sft_variant") != "admitted_single_turn" or not adapter.get("reload_verification")):
        raise ValueError("expected an independently reloaded single-turn SFT source")
    _check_policy(source_policy, source, digest, adapter)
    files = {**tracked, path: digest}
    if _input_changes(files):
        raise ValueError("CPU probe source inputs changed during validation")

    config = {**copy.deepcopy(source), "runtime": {"device": "cpu", "dtype": "float32"}}
    model, tokenizer, seconds = _load_runtime(config, adapter_path, None, None)
    template = tokenizer.get_chat_template()
    _, resolved, _ = _decode_configs(model, tokenizer, config["generation"]["max_new_tokens"])
    shared = {"chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
              **history_identity(template), "resolved_generation_config": resolved.to_dict(),
              "model_context_capacity": getattr(model.config, "max_position_embeddings", None)}
    if canonical_sha256(shared) != canonical_sha256({k: source_policy.get(k) for k in shared}):
        raise ValueError("CPU tokenizer, context or resolved decoding differs from the source policy")
    identity = {
        "kind": "cpu_diagnostic", "evidence_level": "exploratory_cpu_fp32", "fixture": False,
        "source_policy_sha256": source_policy["policy_sha256"], "source_config_sha256": digest,
        "adapter_sha256": adapter["sha256"], "training_stage": "sft",
        "model_id": source["model"]["id"], "model_revision": source["model"]["revision"],
        "runtime": config["runtime"], "environment": _cpu_environment(model),
        "token_accounting": "model_token_ids", "generation_config": config["generation"], **shared,
        "code_revision": head, "code_dirty": False, "cpu_reload_verified": False,
        "model_quality_evaluated": False, "rl_training_ready": False,
        "probe_prompt_sha256": hashlib.sha256(_PROMPT.encode()).hexdigest(),
    }
    identity["policy_sha256"] = canonical_sha256(identity)
    probe = CPURepairProbe()
    probe._config, probe._source_config, probe._config_path = config, source, path
    probe._model, probe._tokenizer, probe._template = model, tokenizer, template
    probe._tracked, probe._resolved_artifacts = files, artifacts
    probe._identity, probe._closed, probe.model_loading_seconds = identity, False, seconds
    probe.verify_unchanged()
    return probe
