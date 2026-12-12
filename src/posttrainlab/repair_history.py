"""Shared rendering for repair inference and offline supervised histories."""

from __future__ import annotations

import copy
import hashlib

# Exact chat_template.jinja in Qwen/Qwen3.5-2B @ 15852e8c. In upstream
# rendering a new user turn drops the empty thinking block on older answers.
_QWEN = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
_GUARD = "{%- if loop.index0 > ns.last_query_index %}"


def _render_template(template: str) -> str:
    if hashlib.sha256(template.encode()).hexdigest() != _QWEN:
        return template
    if template.count(_GUARD) != 1:
        raise ValueError("unexpected pinned Qwen repair template")
    return template.replace(_GUARD, "{%- if true %}")


def history_identity(template: str) -> dict:
    effective = _render_template(template)
    return {"history_renderer": "qwen35_empty_thinking_v1" if template != effective else "native_v1",
            "history_template_sha256": hashlib.sha256(effective.encode()).hexdigest()}


def encode_history(tokenizer, messages: list[dict], *, generation: bool) -> list[int]:
    """Preserve completed no-thinking answers without changing the tokenizer."""
    template = tokenizer.get_chat_template()
    effective = _render_template(template)
    history = copy.deepcopy(messages)
    kwargs = {}
    if template != effective:
        kwargs["chat_template"] = effective
        for turn in history:
            if turn["role"] == "assistant":
                # Even a Python string literal containing </think> is answer text.
                turn["reasoning_content"] = ""
    return tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=generation,
                                         enable_thinking=False, truncation=False, return_dict=False, **kwargs)
