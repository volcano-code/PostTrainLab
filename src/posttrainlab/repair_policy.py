"""Real, bounded HF generation for the full-program repair protocol.

Messages use ordinary system/user/assistant text. This is deliberately not a
native tool-call implementation or a GRPO rollout adapter. We preserve the raw
tokens returned by ``generate`` and explicitly identify re-tokenized history;
no behavior log probabilities or on-policy continuity are invented.
"""

from __future__ import annotations

import copy
import hashlib
import time
from pathlib import Path
from typing import Any

from .generation import (
    _decode_configs, _fixture_fingerprint, _fixture_local_artifact,
    _generation_adapter, _load_runtime, validate_generated_tokens,
    validate_generation_config,
)
from .provenance import canonical_sha256
from .training_run import _input_changes, _read_hashed


class RepairContextLimit(ValueError):
    """A measured prompt cannot fit; no model call has occurred."""

    def __init__(self, prompt_tokens: int, message: str = "repair prompt exceeds its context budget", *,
                 effective_limit: int, reason: str = "protocol_prompt_limit"):
        self.prompt_tokens = prompt_tokens
        self.effective_limit = effective_limit
        self.reason = reason
        super().__init__(message)


def _ids(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(type(x) is int and x >= 0 for x in value)


def _messages(messages: Any) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError("repair messages must be a nonempty list")
    offset = 1 if isinstance(messages[0], dict) and messages[0].get("role") == "system" else 0
    if len(messages) <= offset or (len(messages) - offset) % 2 != 1:
        raise ValueError("repair history must end with a user observation")
    for index, message in enumerate(messages):
        expected = "system" if index < offset else ("user" if (index - offset) % 2 == 0 else "assistant")
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message.get("role") != expected or not isinstance(message.get("content"), str)
                or (expected != "assistant" and not message["content"].strip())):
            raise ValueError("repair history requires exact role/content fields and alternating text messages")


def prepare_repair_prompt(messages: list[dict], tokenizer: Any, max_prompt_tokens: int) -> list[int]:
    """Check append-stable serialization of every completed assistant turn.

    This verifies the template's text-history prefixes, not equality between
    re-encoded text and previous raw generated token IDs. Those are different
    claims for non-invertible tokenizers and incomplete/EOS-only completions.
    """
    if type(max_prompt_tokens) is not int or not 1 <= max_prompt_tokens <= 131072:
        raise ValueError("max_prompt_tokens must be an integer in [1, 131072]")
    _messages(messages)

    def encode(history: list[dict], generation: bool) -> list[int]:
        try:
            result = tokenizer.apply_chat_template(
                copy.deepcopy(history), tokenize=True, add_generation_prompt=generation,
                enable_thinking=False, truncation=False, return_dict=False,
            )
        except Exception as exc:
            raise ValueError(f"repair chat template failed ({type(exc).__name__}); text withheld") from exc
        if not _ids(result):
            raise ValueError("repair chat template must return a nonempty integer token list")
        return result

    prompt_ids = encode(messages, True)
    if len(prompt_ids) > max_prompt_tokens:
        raise RepairContextLimit(len(prompt_ids), effective_limit=max_prompt_tokens)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        before = encode(messages[:index], True)
        completed = encode(messages[:index + 1], False)
        if completed[:len(before)] != before or prompt_ids[:len(completed)] != completed:
            raise ValueError("repair chat template rewrites a completed history prefix")
    return prompt_ids


class HFRepairPolicy:
    """Factory-created inference policy; it never receives test verifiers."""

    @property
    def identity(self) -> dict:
        return copy.deepcopy(self._identity)

    def generate(self, messages: list[dict], *, max_new_tokens: int, max_prompt_tokens: int) -> dict:
        if self._closed:
            raise ValueError("repair policy is closed")
        limits = self._config["generation"]
        if (type(max_new_tokens) is not int or not 1 <= max_new_tokens <= limits["max_new_tokens"]
                or type(max_prompt_tokens) is not int
                or not 1 <= max_prompt_tokens <= limits["max_prompt_tokens"]):
            raise ValueError("repair request exceeds the frozen policy token limits")
        if self._tokenizer.get_chat_template() != self._template:
            raise ValueError("repair tokenizer chat template changed after loading")
        prompt_ids = prepare_repair_prompt(messages, self._tokenizer, max_prompt_tokens)
        capacity = getattr(self._model.config, "max_position_embeddings", None)
        if type(capacity) is int and len(prompt_ids) + max_new_tokens > capacity:
            raise RepairContextLimit(
                len(prompt_ids), "prompt plus requested generation exceeds model capacity",
                effective_limit=capacity - max_new_tokens, reason="model_context_capacity",
            )
        decode, resolved, eos_ids = _decode_configs(self._model, self._tokenizer, max_new_tokens)
        import torch

        device, dtype = self._config["runtime"]["device"], self._config["runtime"]["dtype"]
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast(
            device_type=device, dtype=torch.bfloat16, enabled=device == "cuda" and dtype == "bfloat16",
        ):
            emitted = self._model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=decode,
            )
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if emitted.ndim != 2 or emitted.shape[0] != 1:
            raise ValueError("repair greedy generation must return one token sequence")
        new_ids, reason = validate_generated_tokens(
            emitted[0].detach().cpu().tolist(), prompt_ids, max_new_tokens, eos_ids,
        )
        completion = self._tokenizer.decode(new_ids, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        if not isinstance(completion, str):
            raise ValueError("repair tokenizer decoding did not return text")
        return {
            "completion": completion, "prompt_token_ids": prompt_ids,
            "completion_token_ids": new_ids, "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(new_ids), "finish_reason": reason,
            "model_generate_calls": 1, "generation_seconds": elapsed,
            "resolved_generation_config": resolved.to_dict(),
            "resolved_generation_config_sha256": canonical_sha256(resolved.to_dict()),
            "eos_token_ids": sorted(eos_ids), "history_serialization": "chat_template_retokenization",
            "chat_template_prefix_verified": True, "raw_token_continuity_verified": False,
            "behavior_logprobs": None, "rl_training_ready": False,
        }

    def verify_unchanged(self) -> dict:
        """Re-inventory saved artifacts as well as their originally tracked bytes."""
        if self._closed:
            raise ValueError("repair policy is closed")
        if self._tokenizer.get_chat_template() != self._template:
            raise ValueError("repair chat template changed during execution")
        if _input_changes(self._tracked):
            raise ValueError("repair policy inputs changed during execution")
        if self._fixture_paths is not None:
            resolved = _fixture_local_artifact(self._fixture_paths, self._config)
            if resolved != self._resolved_artifacts:
                raise ValueError("repair fixture artifact inventory changed")
            if _fixture_fingerprint(self._model) != self._identity["fixture_model_sha256"]:
                raise ValueError("repair fixture model parameters changed during inference")
        elif self._resolved_artifacts is not None:
            if _generation_adapter(self._config, self._config_path) != self._resolved_artifacts:
                raise ValueError("repair trained policy/reload inventory changed")
        if not self._identity["fixture"]:
            from .cli import code_checkout
            revision, dirty = code_checkout()
            if dirty or revision != self._identity["code_revision"]:
                raise ValueError("repair source checkout changed during execution")
        return {"ok": True, "policy_sha256": self._identity["policy_sha256"],
                "tracked_files": len(self._tracked), "artifact_inventory_verified": True}

    def close(self) -> None:
        """Release references; callers must use verify_unchanged before accepting results."""
        self._closed = True
        self._model = None
        self._tokenizer = None


def _load_policy(config_path: Path, fixture_paths: tuple | None) -> HFRepairPolicy:
    path = Path(config_path).resolve()
    config, config_hash = _read_hashed(path)
    errors = validate_generation_config(config)
    if errors:
        raise ValueError("invalid repair generation config: " + "; ".join(errors))
    from .cli import code_checkout
    head, dirty = code_checkout()
    fixture = fixture_paths is not None
    if not fixture and dirty:
        raise ValueError("production repair generation requires a clean committed checkout")
    if fixture:
        if (not config["model"]["id"].startswith("posttrainlab/")
                or "fixture" not in config["model"]["id"] or config["model"]["revision"] != "0" * 40):
            raise ValueError("offline repair fixture requires an explicit posttrainlab/*fixture identity")
        artifacts = _fixture_local_artifact(fixture_paths, config)
        base, adapter_path, metadata, tracked = artifacts
    else:
        if config["model"]["revision"] == "0" * 40 or "fixture" in config["model"]["id"].lower():
            raise ValueError("fixture model identities require the explicit offline factory")
        if config.get("sft_run") is not None and config.get("sft_reload") is None:
            raise ValueError("repair SFT generation requires independent reload evidence")
        adapter_path, metadata, tracked = _generation_adapter(config, path)
        artifacts = (adapter_path, metadata, tracked) if metadata is not None else None
        base = None
    tracked = {**tracked, path: config_hash}
    if _input_changes(tracked):
        raise ValueError("repair policy changed while resolving inputs")
    model, tokenizer, seconds = _load_runtime(config, adapter_path, None, None, fixture_base=base)
    template = tokenizer.get_chat_template()
    if not isinstance(template, str) or not template:
        raise ValueError("repair model needs a nonempty tokenizer chat template")
    template_hash = hashlib.sha256(template.encode()).hexdigest()
    if adapter_path is not None and metadata.get("chat_template_sha256") != template_hash:
        raise ValueError("repair adapter was trained with a different chat template")
    context_capacity = getattr(model.config, "max_position_embeddings", None)
    if context_capacity is not None and (type(context_capacity) is not int or context_capacity < 1):
        raise ValueError("repair model context capacity must be a positive integer when declared")
    _, resolved_decode, _ = _decode_configs(model, tokenizer, config["generation"]["max_new_tokens"])
    identity = {
        "kind": "huggingface", "fixture": fixture,
        "evidence_level": "software_fixture" if fixture else "model_execution",
        "model_id": config["model"]["id"], "model_revision": config["model"]["revision"],
        "code_revision": head, "code_dirty": dirty,
        "token_accounting": "model_token_ids", "chat_template_sha256": template_hash,
        "generation_config": copy.deepcopy(config["generation"]),
        "runtime": copy.deepcopy(config["runtime"]), "config_sha256": config_hash,
        "model_context_capacity": context_capacity,
        "resolved_generation_config": resolved_decode.to_dict(),
        "adapter": copy.deepcopy(metadata) if adapter_path is not None else None,
        "training_stage": metadata["training_method"] if metadata is not None else "base",
        "attention_implementation": "sdpa", "hub_kernels": False,
        "inference_mode": "greedy_full_history_cached_generation",
        "native_tool_calling": False, "model_quality_evaluated": False,
        "rl_training_ready": False, "raw_token_continuity_verified": False,
    }
    if fixture:
        identity["fixture_base_artifact_sha256"] = metadata["fixture_base_sha256"]
        identity["fixture_model_sha256"] = _fixture_fingerprint(model)
    identity["policy_sha256"] = canonical_sha256(identity)
    policy = HFRepairPolicy()
    policy._config, policy._config_path = copy.deepcopy(config), path
    policy._tracked, policy._resolved_artifacts = tracked, artifacts
    policy._fixture_paths = fixture_paths
    policy._model, policy._tokenizer, policy._template = model, tokenizer, template
    policy._identity, policy._closed = identity, False
    policy.model_loading_seconds = seconds
    policy.verify_unchanged()
    return policy


def load_repair_policy(config_path: Path) -> HFRepairPolicy:
    """Load a pinned Hub base or an independently verified SFT/DPO/GRPO policy."""
    return _load_policy(config_path, None)


def load_fixture_repair_policy(config_path: Path, fixture_base_path: Path, *,
                               trained_path: Path | None = None, reload_path: Path | None = None,
                               method: str = "base") -> HFRepairPolicy:
    """Explicit saved-artifact CPU fixture; never uses a production model identity."""
    if (method == "base") != (trained_path is None and reload_path is None):
        raise ValueError("fixture method and saved trained/reload artifacts disagree")
    paths = (Path(fixture_base_path), Path(trained_path) if trained_path is not None else None,
             Path(reload_path) if reload_path is not None else None, method)
    return _load_policy(config_path, paths)
