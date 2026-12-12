"""The GRPO sampler must never admit replayed answers or unbound TRAIN ids."""

import unittest
from pathlib import Path
import json
from posttrainlab.grpo import validate_grpo_config, mixed_train_tasks


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.public = [dict(task_id=k, prompt="task " + k, split="train") for k in ["z", "a", "c"]]
        self.adapter = dict(sha256="a", sft_run_sha256="b", reload_verification={"id": 1})
        self.prior = dict(
            source_rl_bundle_id="train1",
            task_ids=["z", "a", "c"],
            initial_sft_adapter={**self.adapter, "source_kind": "sft_launch"},
            fixture=False,
            split="train",
            train_only=True,
        )
        self.pairs = [dict(task_id="c", chosen="secret"), dict(task_id="z", rejected="private")]

    def select(self, **kw):
        d = dict(
            public=self.public,
            source_id="train1",
            adapter=self.adapter,
            prior=self.prior,
            pairs=self.pairs,
            prompts_per_batch=1,
        )
        return mixed_train_tasks(**{**d, **kw})

    def test_only_frozen_public_rows_in_bundle_order(self):
        selected = self.select()
        self.assertEqual(selected, [self.public[0], self.public[2]])
        self.assertNotIn("chosen", selected[1])
        self.assertEqual(len(self.public), 3)

    def test_empty_duplicate_foreign_and_partial_groups(self):
        for pairs in [[], self.pairs * 2, [{"task_id": "foreign"}]]:
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                self.select(pairs=pairs)
        with self.assertRaises(ValueError):
            self.select(prompts_per_batch=3)

    def test_wrong_bundle_model_reload_or_split(self):
        for change in [
            dict(source_id="other"),
            dict(adapter=None),
            dict(adapter={**self.adapter, "reload_verification": {"id": 0}}),
            dict(adapter={**self.adapter, "sha256": "other"}),
            dict(public=[dict(t, split="dev") for t in self.public]),
            dict(prior=dict(self.prior, fixture=True)),
            dict(prior=dict(self.prior, split="test")),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.select(**change)

    def test_preference_source_must_be_pinned(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/qwen35_2b_grpo_train.json").read_text())
        self.assertFalse(validate_grpo_config(config))
        for bad in [
            None,
            {},
            dict(manifest="manifest.json", sha256="latest"),
            dict(manifest="x", sha256="0" * 64, ids=["override"]),
        ]:
            self.assertTrue(validate_grpo_config({**config, "mixed_train_preferences": bad}))
