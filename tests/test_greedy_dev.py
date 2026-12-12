"""A DEV-only cache check must never grant the existing strict gate."""
import unittest

from posttrainlab.gpu_canary import validate_canary_results
from posttrainlab.greedy_dev import check_greedy_probe
from tests import test_gpu_runtime


def evidence():
    values = test_gpu_runtime.CanaryTests().reports()
    generation = values[-1]
    generation.update(kind="qwen35_greedy_dev_probe", cached_logits_match=False, cache_logits_finite=True,
                      generation_use_cache=True, completion_input_ids=[1, 2, 3], prompt_input_ids=[9, 10],
                      greedy_steps=[dict(prefix_length=i+1, full_bf16=i, cached_bf16=i, full_fp32=i, cached_fp32=i,
                                         fp32_max_abs=1e-5, bf16_tv=0.01, finite=True) for i in [1, 2, 3]])
    return values


class GreedyGateTests(unittest.TestCase):
    def test_separate_dev_probe_cannot_satisfy_the_original_gate(self):
        values = evidence()
        self.assertTrue(check_greedy_probe(values[-1]))
        self.assertTrue(validate_canary_results(*values))
        self.assertFalse(validate_canary_results(*values, greedy_dev=True))
        values[2]["trainer_result"]["global_step"] = 0
        self.assertTrue(validate_canary_results(*values, greedy_dev=True))

    def test_rejects_any_prefix_or_precision_mismatch(self):
        for key, bad in (("prefix_length", 4), ("full_bf16", 4), ("cached_bf16", 4),
                         ("full_fp32", 4), ("cached_fp32", 4), ("fp32_max_abs", 1.01e-4),
                         ("bf16_tv", 0.0201), ("bf16_tv", float("nan")), ("finite", False)):
            with self.subTest(key=key):
                values = evidence()
                values[-1]["greedy_steps"][1][key] = bad
                self.assertTrue(validate_canary_results(*values, greedy_dev=True))

    def test_rejects_missing_or_short_generation(self):
        for key, bad in (("greedy_steps", []), ("completion_input_ids", [1, 2]),
                         ("cache_logits_finite", False), ("generation_use_cache", False)):
            with self.subTest(key=key):
                record = evidence()[-1]
                record[key] = bad
                self.assertFalse(check_greedy_probe(record))
