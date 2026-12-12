"""Tests for task-level pairing, group denominators, and online token masking."""

import unittest
from scripts.audit_phase36 import holm, mean_informative, online_counts, actionable, pair_length


class ScoreTests(unittest.TestCase):
    def test_holm_is_monotone_in_rank_and_preserves_input_order(self):
        self.assertEqual(holm([0.03, 0.01, 0.04]), [0.06, 0.03, 0.06])
        self.assertEqual(holm([0.5, 0.5, 1]), [1.0, 1.0, 1.0])
        for invalid in ([0.1, float("nan")], [-1.0], [1.001]):
            with self.assertRaises(ValueError):
                holm(invalid)

    def test_subsampling_uses_groups_not_candidates_and_never_extrapolates(self):
        hist = [1, 1, 1, 0, 1]
        self.assertAlmostEqual(mean_informative(hist, 2), 7 / 24)
        self.assertAlmostEqual(mean_informative(hist, 3), 7 / 16)
        self.assertAlmostEqual(mean_informative(hist, 4), 0.5)
        for h, k in ((hist, 8), (hist, 1), ([0] * 5, 4), ([1, -1, 1, 0, 1], 2)):
            with self.assertRaises(ValueError):
                mean_informative(h, k)

    def test_no_active_loss_on_truncated_nonzero_advantages(self):
        def row(reward, adv, n):
            return dict(
                reward=reward,
                advantage=adv,
                active_loss_tokens=n,
                termination="eos" if n else "length",
                completion_tokens=n or 512,
            )

        constant = [row(0, 0, 2), row(0, 0, 3)]
        mixed = [row(0, -0.7, 0), row(1, 0.7, 2)]
        summary = online_counts([constant, mixed])
        self.assertEqual(summary["active_advantage_rollouts"], 1)
        self.assertEqual(summary["active_advantage_tokens"], 2)
        self.assertEqual(summary["masked_rollouts"], 1)
        self.assertEqual(summary["mixed_groups"], 1)
        for bad in (
            [{**mixed[0], "active_loss_tokens": 3}, mixed[1]],
            [{**mixed[0], "advantage": 0.6}, mixed[1]],
            [{**constant[0], "advantage": 0.1}, constant[1]],
        ):
            with self.assertRaises(ValueError):
                online_counts([bad])

    def test_fixed_preference_evidence_cannot_replace_online_data(self):
        d = dict(
            fixture=False,
            evidence_level="model_preferences",
            task_count=119,
            samples_per_task=4,
            candidate_count=476,
            mixed_groups=3,
            pair_count=3,
            conflicting_text_groups=0,
            identical_text_or_token_pairs=0,
            passed_histogram=[100, 1, 2, 0, 16],
            on_policy_grpo_evaluated=False,
        )
        self.assertTrue(actionable(d))
        for override in (
            dict(fixture=True),
            dict(candidate_count=475),
            dict(pair_count=2),
            dict(mixed_groups=0, pair_count=0, passed_histogram=[119, 0, 0, 0, 0]),
            dict(identical_text_or_token_pairs=1),
            dict(conflicting_text_groups=1),
            dict(on_policy_grpo_evaluated=True),
            dict(passed_histogram=[0] * 5),
        ):
            self.assertFalse(actionable({**d, **override}))

    def test_length_bias_counts_matched_pairs(self):
        rows = [
            dict(chosen_input_ids=[1] * i, rejected_input_ids=[2] * j)
            for i, j in [(2, 3), (2, 2), (5, 1)]
        ]
        got = pair_length(rows)
        self.assertEqual([got[k] for k in ("shorter", "equal", "longer")], [1, 1, 1])
        self.assertEqual(got["median_delta"], 0)
        self.assertEqual(got["mean_delta"], 1)


class EvidenceTests(unittest.TestCase):
    def test_wrong_precision_or_missing_window_invalidates_acceptance(self):
        from scripts.audit_phase36 import precision

        for bad in (
            {"bf16_certified": True},
            {"ok": False},
            {"positions": []},
            {"profile": {"device": "cuda", "dtype": "bfloat16"}},
        ):
            with self.assertRaises(ValueError):
                precision(bad, "gate")

    def test_dpo_loss_recomputed_from_policy_and_reference(self):
        from scripts.audit_phase36 import audit_loss

        row = dict(
            pair_ids=["p"],
            policy_completion_logps=[-10.0, -20.0],
            reference_completion_logps=[-10.0, -10.0],
            loss=0.31326169,
            completion_masks_verified=True,
            standard_sigmoid_loss_verified=True,
            reference_adapter="ref",
        )
        self.assertAlmostEqual(audit_loss(row), 1)
        for bad in (
            {"loss": 0.0},
            {"loss": float("nan")},
            {"reference_adapter": "default"},
            {"policy_completion_logps": [-20.0, -10.0]},
            {"completion_masks_verified": False},
        ):
            with self.assertRaises(ValueError):
                audit_loss({**row, **bad})

    def test_reward_ledger_chain_rejects_forged_sequence(self):
        from posttrainlab.provenance import canonical_sha256
        from scripts.audit_phase36 import chain

        rows = []
        prev = None
        for i in range(2):
            r = dict(sequence=i, previous_record_sha256=prev)
            r["record_sha256"] = prev = canonical_sha256(r)
            rows.append(r)
        self.assertEqual(chain(rows), prev)
        with self.assertRaises(ValueError):
            chain(rows[::-1])
        rows[-1]["reward"] = 1
        with self.assertRaises(ValueError):
            chain(rows)


class ReproductionTests(unittest.TestCase):
    def test_config_only_uses_a_fresh_root_and_never_runs_training(self):
        from pathlib import Path
        import json
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        from scripts.check_phase36_precision import profile

        if not shutil.which("bash"):
            self.skipTest("bash entry point")
        script = Path(__file__).resolve().parents[1] / "scripts/run_phase36.sh"
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "study"
            cmd = ["bash", str(script), "--config-only", str(run)]
            options = dict(
                env={**os.environ, "PYTHON": sys.executable, "CUDA_VISIBLE_DEVICES": ""},
                text=True,
                capture_output=True,
            )
            ok = subprocess.run(cmd, **options)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual([p.name for p in run.iterdir()], ["config"])
            self.assertEqual(
                json.loads((run / "config/one.json").read_bytes())["sft"]["max_steps"], 1
            )
            for name in ("sft_pilot", "preferences", "generation", "grpo_train", "dpo_train"):
                self.assertEqual(
                    json.loads((run / "config" / (name + ".json")).read_bytes()), profile(name)
                )
            self.assertNotEqual(subprocess.run(cmd, **options).returncode, 0)


class BiasControls(unittest.TestCase):
    def test_count_truncated_sides_and_reject_mismatched_candidate_ids(self):
        from scripts.audit_phase36 import pair_outcomes

        rows = [
            dict(task_id="t", candidate_id=x, termination=t, reward=r)
            for x, t, r in [("a", "eos", 1), ("b", "length", 0), ("c", "eos", 0), ("d", "eos", 1)]
        ]
        p = dict(task_id="t", chosen_candidate_id="a", rejected_candidate_id="b")
        got = pair_outcomes(rows, [p])
        self.assertEqual(got["chosen_capped"], 0)
        self.assertEqual(got["rejected_capped"], 1)
        self.assertEqual(got["both_eos"], 0)
        with self.assertRaises(ValueError):
            pair_outcomes(rows, [{**p, "task_id": "u"}])
        with self.assertRaises(ValueError):
            pair_outcomes(rows, [{**p, "rejected_candidate_id": "d"}])

    def test_seen_and_unseen_groups_do_not_use_the_number_of_exposures_as_denominator(self):
        from scripts.audit_phase36 import exposure_counts

        coverage = [dict(task_id=x, passed=n) for x, n in [("a", 3), ("b", 4), ("c", 0), ("d", 1)]]
        got = exposure_counts(coverage, ["a", "b", "a"])
        self.assertEqual(got["seen"], dict(tasks=2, passes=7, mixed=1))
        self.assertEqual(got["unseen"], dict(tasks=2, passes=1, mixed=1))
        with self.assertRaises(ValueError):
            exposure_counts(coverage, ["e"])


class AlignmentTests(unittest.TestCase):
    def test_roundtrip_must_preserve_prompt_and_text(self):
        from scripts.audit_phase36 import verify_sequence
        from posttrainlab.provenance import canonical_sha256
        import hashlib

        inputs = [1, 2]
        out = [3, 4, 5]
        args = dict(
            prompt=inputs,
            completion=out,
            decoded="text",
            fingerprint=canonical_sha256([1, 2, 3, 4, 5]),
            text_hash=hashlib.sha256(b"text").hexdigest(),
        )
        verify_sequence(**args)
        for changed in (
            dict(decoded="Text"),
            dict(prompt=[1]),
            dict(completion=[4, 5]),
            dict(text_hash=""),
        ):
            with self.assertRaises(ValueError):
                verify_sequence(**{**args, **changed})


class AccumulationTests(unittest.TestCase):
    def test_partial_epoch_flush_is_not_padded_or_dropped(self):
        from scripts.audit_phase36 import exposure_schedule

        self.assertEqual(exposure_schedule(5, 4, 4), [4, 1, 4, 1])
        self.assertEqual(exposure_schedule(49, 16, 4), [4] * 12 + [1] + [4] * 3)
        self.assertEqual(exposure_schedule(4, 2, 4), [4, 4])
        with self.assertRaises(ValueError):
            exposure_schedule(0, 16, 4)


class RepeatabilityTests(unittest.TestCase):
    def test_replay_covers_both_pair_sides_and_every_timeout_once(self):
        from scripts.replay_phase36_rewards import replay_rows

        ids = [
            dict(candidate_id=i, status=("timeout" if i in (2, 3) else "passed")) for i in range(5)
        ]
        pairs = [dict(chosen_candidate_id=1, rejected_candidate_id=2)]
        self.assertEqual([x["candidate_id"] for x in replay_rows(ids, pairs)], [1, 2, 3])
        with self.assertRaises(ValueError):
            replay_rows(ids[:2], pairs)


class PairedOutputTests(unittest.TestCase):
    def test_count_changed_tokens_on_matching_tasks_only(self):
        from scripts.audit_phase36 import different_outputs

        a = [
            dict(task_id="a", completion_token_ids=[1]),
            dict(task_id="b", completion_token_ids=[2]),
        ]
        b = [
            dict(task_id="a", completion_token_ids=[1]),
            dict(task_id="b", completion_token_ids=[2, 3]),
        ]
        self.assertEqual(different_outputs(a, b), 1)
        with self.assertRaises(ValueError):
            different_outputs(a, b[::-1])
