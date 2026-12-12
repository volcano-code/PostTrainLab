"""Offline CPU probe contract. Synthetic metadata and tensors only."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from posttrainlab import repair_cpu_probe as probe
from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.repair_history import history_identity


class CPUProbeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "generation.json"
        template = Path(__file__).resolve().parents[1] / "configs/qwen35_2b_repair_generation.json"
        config = json.loads(template.read_text())
        config.update(sft_run="training_run.json", sft_reload="reload_verification.json")
        self.path.write_text(json.dumps(config))
        digest = hashlib.sha256(b"template").hexdigest()
        self.adapter = {"sha256": "b" * 64, "training_method": "sft",
                        "sft_variant": "admitted_single_turn", "chat_template_sha256": digest,
                        "reload_verification": {"runtime": config["runtime"]}}
        self.source = {
            "kind": "huggingface", "fixture": False, "training_stage": "sft",
            "code_revision": "a" * 40, "code_dirty": False, "token_accounting": "model_token_ids",
            "model_id": config["model"]["id"], "model_revision": config["model"]["revision"],
            "runtime": config["runtime"], "generation_config": config["generation"],
            "chat_template_sha256": digest, **history_identity("template"), "adapter": self.adapter,
            "config_sha256": file_sha256(self.path), "model_context_capacity": 8192,
            "resolved_generation_config": {"do_sample": False},
        }
        self.source["policy_sha256"] = canonical_sha256(self.source)
        self.artifacts = self.path.parent / "model", self.adapter, {}
        for target, value in (("posttrainlab.cli.code_checkout", ("c" * 40, False)),
                              (probe.__name__ + "._generation_adapter", self.artifacts)):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_resealed_different_adapter_or_runtime_is_rejected_before_loading(self):
        with patch.object(probe, "_load_runtime", side_effect=AssertionError("unexpected model load")):
            for changes in ({"adapter": {**self.adapter, "sha256": "f"*64}},
                            {"runtime": {"device": "cpu", "dtype": "float32"}}, {"fixture": True}):
                source = {**self.source, **changes}
                del source["policy_sha256"]
                source["policy_sha256"] = canonical_sha256(source)
                with self.assertRaises(ValueError):
                    probe.load_cpu_probe(self.path, source)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU tensor stack")
    def test_fixed_last_logits_and_source_postflight(self):
        import torch
        logits = torch.tensor([[[4.0, 1.0], [2.0, -3.0]]], dtype=torch.float32)
        model = Mock(config=SimpleNamespace(max_position_embeddings=8192))
        model.return_value = SimpleNamespace(logits=logits)
        tokenizer = Mock()
        tokenizer.get_chat_template.return_value = "template"
        tokenizer.apply_chat_template.return_value = [1, 2]
        resolved = Mock()
        resolved.to_dict.return_value = {"do_sample": False}
        with patch.object(probe, "_load_runtime", return_value=(model, tokenizer, 0.1)), \
             patch.object(probe, "_decode_configs", return_value=(None, resolved, {1})), \
             patch.object(probe, "_cpu_environment", return_value={"torch": str(torch.__version__)}):
            cpu = probe.load_cpu_probe(self.path, self.source)
            self.assertEqual(cpu.identity["kind"], "cpu_diagnostic")
            self.assertTrue(cpu.verify_unchanged()["ok"])
            self.assertEqual(cpu.probe_sha256(), hashlib.sha256(logits[0, -1].numpy().tobytes()).hexdigest())
            with patch.object(probe, "_generation_adapter", return_value=(None, None, {})):
                with self.assertRaises(ValueError):
                    cpu.verify_unchanged()
            self.path.write_text("{}")
            with self.assertRaises(ValueError):
                cpu.verify_unchanged()
            cpu.close()
            with self.assertRaises(ValueError):
                cpu.probe_sha256()
