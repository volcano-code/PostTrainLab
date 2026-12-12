import copy
import json
from pathlib import Path
import unittest

from posttrainlab import gpu_runtime
from posttrainlab.gpu_canary import canary_config


class PrecisionTests(unittest.TestCase):
    def test_fp32_does_not_certify_the_bf16_profile(self):
        from scripts.check_phase36_precision import profile

        root = Path(__file__).resolve().parents[1] / "configs"
        original = json.loads((root / "qwen35_2b_sft_pilot.json").read_text())
        cfg = profile("sft_pilot")
        self.assertEqual(cfg["sft"]["dtype"], "float32")
        self.assertEqual(cfg["sft"]["max_steps"], 16)
        with self.assertRaises(ValueError):
            canary_config(cfg)
        self.assertEqual(original["sft"]["dtype"], "bfloat16")
        for m in ("dpo", "grpo"):
            self.assertEqual(profile(m + "_train")[m]["dtype"], "float32")

    def test_cache_gate_requires_every_window_and_position(self):
        from scripts.check_phase36_precision import valid_positions

        rows = [
            dict(
                start=a,
                length=i,
                finite=True,
                violations=0,
                top1_match=True,
                max_abs=0.00003,
                tv=0.000001,
                vocabulary=248320,
            )
            for a, b in ((23, 25), (62, 66), (126, 130))
            for i in range(a, b + 1)
        ]
        self.assertTrue(valid_positions(rows))
        self.assertFalse(valid_positions(rows[:-1]))
        for change in (
            {"violations": 1},
            {"length": 129},
            {"tv": float("nan")},
            {"finite": False},
            {"vocabulary": 500},
            {"top1_match": False},
            {"tv": 0.05},
        ):
            bad = copy.deepcopy(rows)
            bad[-1].update(change)
            self.assertFalse(valid_positions(bad))

    def test_actual_fp32_triton_forward_and_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CUDA profile")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        d = gpu_runtime.probe_logprob_kernel(device="cuda", precision="float32")
        self.assertTrue(d["triton_selected"] and d["ok"], d)
        self.assertEqual(d["dtype"], "float32")
