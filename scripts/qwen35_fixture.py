"""Small, random Qwen3.5 architecture checks; never pretrained-model evidence.

Eight layers deliberately retain two 3:1 attention groups. With only four
layers, q/k/v/o LoRA would first appear in the final layer, leaving no later
DeltaNet block through which an adapter gradient must travel.
"""

from __future__ import annotations

import math
from pathlib import Path


LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def build_model(tokenizer):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=list(LAYER_TYPES), max_position_embeddings=128,
        attention_dropout=0.0, use_cache=False, tie_word_embeddings=True,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 1.0, "mrope_section": [1, 1, 2],
                         "mrope_interleaved": True},
    )
    config._attn_implementation = "sdpa"
    return Qwen3_5ForCausalLM(config)


class HybridTrainingProbe:
    """Observe actual checkpointed training forwards and autograd tensor hooks.

    A temporary global module hook can observe models loaded inside run_dpo
    without replacing their model, trainer, loss, checkpoint function or reward.
    It is removed on exit, including failed runs. Reference/no-grad forwards do
    not count as training evidence.
    """

    def __init__(self):
        self._handle = None
        self.records = {str(i): {"layer_type": kind, "training_forwards": 0,
                                "checkpoint_enabled_forwards": 0, "backward_calls": 0,
                                "nonzero_backward_calls": 0, "maximum_gradient_norm": 0.0}
                        for i, kind in enumerate(LAYER_TYPES)}
        self.delta_backward = {str(i): 0 for i, kind in enumerate(LAYER_TYPES) if kind == "linear_attention"}
        self.model = None

    def __enter__(self):
        import torch

        def backward(index, gradient, *, delta=False):
            norm = gradient.detach().float().norm().item()
            if not torch.isfinite(gradient).all().item() or not math.isfinite(norm):
                raise RuntimeError("Qwen3.5 hybrid backward produced a nonfinite gradient")
            if delta:
                if norm > 0:
                    self.delta_backward[str(index)] += 1
            else:
                record = self.records[str(index)]
                record["backward_calls"] += 1
                record["nonzero_backward_calls"] += int(norm > 0)
                record["maximum_gradient_norm"] = max(record["maximum_gradient_norm"], norm)

        def observe(module, inputs, output):
            if not module.training or not torch.is_grad_enabled():
                return
            name = type(module).__name__
            if name == "Qwen3_5ForCausalLM":
                self.model = module
            elif name == "Qwen3_5DecoderLayer":
                attention = module.linear_attn if module.block_type == "linear_attention" else module.self_attn
                index = attention.layer_idx
                record = self.records[str(index)]
                record["training_forwards"] += 1
                record["checkpoint_enabled_forwards"] += int(module.gradient_checkpointing)
                if not module.gradient_checkpointing:
                    raise RuntimeError("Qwen3.5 fixture training did not enable activation checkpointing")
                checkpoint_kwargs = getattr(module._gradient_checkpointing_func, "keywords", {})
                if checkpoint_kwargs.get("use_reentrant") is not False:
                    raise RuntimeError("Qwen3.5 fixture did not use nonreentrant activation checkpointing")
                if output.requires_grad:
                    output.register_hook(lambda gradient, index=index: backward(index, gradient))
            elif name == "Qwen3_5GatedDeltaNet" and output.requires_grad:
                output.register_hook(lambda gradient, index=module.layer_idx: backward(index, gradient, delta=True))

        self._handle = torch.nn.modules.module.register_module_forward_hook(observe)
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self._handle is not None:
            self._handle.remove()

    def result(self) -> dict:
        if self.model is None or list(self.model.config.layer_types) != LAYER_TYPES:
            raise RuntimeError("the real eight-layer Qwen3.5 text model was not observed")
        expected = {f"model.layers.{index}.self_attn.{target}" for index in (3, 7) for target in TARGET_MODULES}
        actual = {name for name, module in self.model.named_modules() if hasattr(module, "lora_A")}
        if actual != expected:
            raise RuntimeError("Qwen3.5 fixture LoRA coverage differs from the two full-attention layers")
        delta_parameters = {name: parameter for name, parameter in self.model.named_parameters()
                            if ".linear_attn." in name}
        if not delta_parameters or any(parameter.requires_grad for parameter in delta_parameters.values()):
            raise RuntimeError("full-attention-only LoRA unexpectedly trains a DeltaNet parameter")
        if any(record["training_forwards"] == 0 for record in self.records.values()):
            raise RuntimeError("a Qwen3.5 hybrid layer did not execute a training forward")
        if any(self.records[str(index)]["nonzero_backward_calls"] == 0 for index in range(3, 8)):
            raise RuntimeError("a later hybrid layer did not receive a nonzero autograd gradient")
        if any(self.delta_backward[str(index)] == 0 for index in (4, 5, 6)):
            raise RuntimeError("adapter gradients did not traverse every intervening DeltaNet output")
        return {
            "ok": True, "evidence_level": "software_fixture", "model_class": type(self.model).__name__,
            "model_type": self.model.config.model_type, "layer_types": list(LAYER_TYPES),
            "linear_attention_layers": 6, "full_attention_layers": 2,
            "lora_modules": sorted(actual), "lora_module_count": len(actual),
            "lora_scope": "q/k/v/o projections in full-attention layers only; DeltaNet parameters remain frozen",
            "frozen_delta_parameter_tensor_count": len(delta_parameters),
            "activation_checkpointing": True, "use_reentrant": False,
            "layers": self.records, "delta_nonzero_backward_calls": self.delta_backward,
            "intervening_delta_backward_verified": True,
            "pretrained_weights_loaded": False, "gpu_compatibility_verified": False,
        }


def cached_generation_probe(base: Path, adapter: Path) -> dict:
    """Check fresh SFT reload with hybrid prefill/decode and cached generation."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    model = AutoModelForCausalLM.from_pretrained(
        str(base), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, use_kernels=False, attn_implementation="sdpa", dtype=torch.float32,
    )
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter), local_files_only=True, trust_remote_code=False)
    model.eval()
    # Cross the reference DeltaNet implementation's 64-token chunk boundary.
    # These are explicitly synthetic IDs, not language-quality evaluation.
    ids = torch.tensor([[tokenizer.bos_token_id] + [tokenizer.unk_token_id] * 65
                        + [tokenizer.convert_tokens_to_ids("[ASSISTANT]")]])
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        dense = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -1]
        prefill = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
        if prefill.cache is None:
            raise RuntimeError("Qwen3.5 prefill did not return a hybrid cache")
        decoded = model(input_ids=ids[:, -1:], attention_mask=mask, cache=prefill.cache, use_cache=True)
        cached = decoded.logits[:, -1]
        if not torch.isfinite(cached).all().item() or not torch.allclose(dense, cached, atol=1e-5, rtol=1e-4):
            raise RuntimeError("Qwen3.5 cached last-token logits differ from full-sequence logits")
        generation = GenerationConfig(
            max_new_tokens=3, min_new_tokens=3, do_sample=False, use_cache=True, eos_token_id=None,
            pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
            return_dict_in_generate=True, disable_compile=True,
        )
        generated = model.generate(input_ids=ids, attention_mask=mask, generation_config=generation)
    if generated.sequences.shape[1] != ids.shape[1] + 3 or generated.cache is None:
        raise RuntimeError("Qwen3.5 generation did not execute the complete cached decode budget")
    layer_classes = [type(layer).__name__ for layer in generated.cache.layers]
    if len(layer_classes) != 8 or len(set(layer_classes)) != 2:
        raise RuntimeError("Qwen3.5 generation did not retain both hybrid cache layer types")
    return {
        "ok": True, "evidence_level": "software_fixture", "pretrained_weights_loaded": False,
        "synthetic_prompt_tokens": ids.shape[1], "generated_tokens": 3, "use_cache": True,
        "cache_class": type(generated.cache).__name__, "cache_layer_classes": layer_classes,
        "maximum_absolute_logit_difference": (dense - cached).abs().max().item(),
        "tolerances": {"atol": 1e-5, "rtol": 1e-4},
        "generated_token_ids": generated.sequences[0, ids.shape[1]:].tolist(),
        "delta_chunk_boundary_crossed": True, "model_quality_evaluated": False,
    }
