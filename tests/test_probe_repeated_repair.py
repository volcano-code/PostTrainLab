"""Offline checks for the TRAIN-only public third-turn diagnostic."""

from copy import deepcopy
import unittest

from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair import public_feedback
from scripts.probe_repeated_repair import (
    HINT, check_identity, eligible, messages_for, public_metrics, summarize,
)


def episode():
    failure = dict(success=False, status="assertion_failed", tests_passed=0, tests_total=1)
    prior = dict(public_result=failure, code_sha256="a" * 64, action={"completion": "x=1"},
                 feedback_message=public_feedback(failure))
    return {"initial_messages": [{"role": "user", "content": "task"}],
            "turns": [prior, deepcopy(prior), {"action": {}}]}


class ProbeTests(unittest.TestCase):
    def test_selection_is_blind_to_all_third_turn_outcomes(self):
        item = episode()
        for result in (None, {"success": True}, {"success": False}):
            item["turns"][2]["public_result"] = result
            self.assertTrue(eligible(item))
        item["turns"].pop()
        self.assertFalse(eligible(item))
        for key, value in (("code_sha256", "b"*64), ("public_result", {"success": True})):
            item = episode()
            item["turns"][1][key] = value
            self.assertFalse(eligible(item))
        for turn in item["turns"][:2]:
            turn["code_sha256"] = None
        self.assertFalse(eligible(item))

    def test_prompt_changes_only_the_second_feedback(self):
        item = episode()
        before = deepcopy(item)
        orig = messages_for(item, hint=False)
        alt = messages_for(item, hint=True)
        self.assertEqual(orig[:-1], alt[:-1])
        self.assertEqual(orig[-1]["content"] + HINT, alt[-1]["content"])
        self.assertEqual(item, before)
        item["turns"][1]["feedback_message"] = "PRIVATE"
        with self.assertRaises(ValueError):
            messages_for(item, hint=True)

    def test_policy_may_only_change_code_revision(self):
        def identity(revision, model):
            obj = {"model_id": model, "code_revision": revision, "code_dirty": False}
            return {**obj, "policy_sha256": canonical_sha256(obj)}
        check_identity(identity("a"*40, "m"), identity("b"*40, "m"))
        with self.assertRaises(ValueError):
            check_identity(identity("a"*40, "m"), identity("b"*40, "other"))

    def test_invalid_never_counts_as_changed_or_as_a_pass(self):
        from posttrainlab.repair import _invalid_source
        action = dict(prompt_tokens=14, completion_tokens=2, finish_reason="eos",
                      generation_seconds=1.5, model_generate_calls=1)
        invalid = public_metrics(action, None, "a"*64, _invalid_source(1), 1, {})
        self.assertEqual(invalid["status"], "invalid_source")
        self.assertFalse(invalid["code_changed"])
        self.assertFalse(invalid["public_pass"])
        self.assertNotIn("errors", invalid)
        passed = {**invalid, "status": "passed", "public_pass": True, "code_changed": True}
        summary = summarize([{"original": invalid, "hint": passed}, {"original": passed, "hint": passed}])
        self.assertEqual(summary["public_pass"]["hint_only"], 1)
        self.assertEqual(summary["code_changed"]["both"], 1)
        self.assertEqual(summary["original"]["completion_tokens"], 4)
        with self.assertRaises(ValueError):
            public_metrics(action, "x=2", "a"*64, _invalid_source(1), 1, {})

    def test_one_new_generation_and_only_public_checks(self):
        from unittest.mock import Mock
        from posttrainlab.repair_policy import RepairContextLimit, prepare_repair_prompt
        from scripts.probe_repeated_repair import probe_one

        config = dict(do_sample=False, num_beams=1, num_return_sequences=1,
                      eos_token_id=[0], max_new_tokens=512)

        class Tokenizer:
            def get_chat_template(self):
                return "ascii"

            def apply_chat_template(self, messages, **kwargs):
                text = "".join(m["role"] + m["content"] + "\n" for m in messages)
                return list((text + ("assistant" if kwargs["add_generation_prompt"] else "")).encode())

            def decode(self, ids, **kwargs):
                return bytes(ids[:-1]).decode()

        def generate(messages, **kwargs):
            prompt = prepare_repair_prompt(messages, tokenizer, 4096)
            text = "x=2" if messages[-1]["content"].endswith(HINT) else "x=1"
            return dict(completion=text, prompt_token_ids=prompt, completion_token_ids=[*text.encode(), 0],
                        prompt_tokens=len(prompt), completion_tokens=4, finish_reason="eos",
                        generation_seconds=0.2, model_generate_calls=1, eos_token_ids=[0],
                        resolved_generation_config=config,
                        resolved_generation_config_sha256=canonical_sha256(config))

        tokenizer = Tokenizer()
        policy = Mock(_tokenizer=tokenizer, identity={"token_accounting": "model_token_ids",
                                                    "resolved_generation_config": config})
        policy.generate.side_effect = generate
        item = episode()
        item["episode_sha256"] = "f" * 64
        task = dict(task_id="t", public_tests=["assert x==2"], public_imports=[], candidate_names=["x"])
        for turn in item["turns"][:2]:
            turn["code_sha256"] = canonical_sha256("x=1")
        original = messages_for(item, hint=False)
        expected = {"image_id": "local"}
        result = dict(ok=True, status="passed", success=True, tests_passed=1, tests_total=1,
                      candidate_calls=1, cleanup_confirmed=True, candidate_executed=True, wall_seconds=0.2,
                      sandbox=expected, errors=["PRIVATE"])
        item["turns"][2] = dict(action=generate(original), input_messages_sha256=canonical_sha256(original),
                                public_result={**result, "success": False, "tests_passed": 0,
                                               "status": "assertion_failed"}, code_sha256=canonical_sha256("x=1"))
        sandbox = Mock()
        sandbox.run.return_value = result
        row = probe_one(item, task, policy, sandbox, expected, 4096)
        self.assertFalse(row["original"]["code_changed"])
        self.assertTrue(row["hint"]["code_changed"] and row["hint"]["public_pass"])
        self.assertNotIn("PRIVATE", str(row))
        policy.generate.assert_called_once_with(messages_for(item, hint=True), max_new_tokens=512,
                                                max_prompt_tokens=4096)
        sandbox.run.assert_called_once_with("x=2", task["public_tests"], [], candidate_names=["x"])
        policy.generate.side_effect = RepairContextLimit(4097, effective_limit=4096)
        rejected = probe_one(item, task, policy, sandbox, expected, 4096)
        self.assertEqual(summarize([row, rejected])["public_pass"]["unscored"], 1)
        self.assertEqual(sandbox.run.call_count, 1)
        item["turns"][2]["action"]["completion_token_ids"][0] += 1
        with self.assertRaises(ValueError):
            probe_one(item, task, policy, sandbox, expected, 4096)


class TokenContrastTests(unittest.TestCase):
    def test_count_treatment_changes_from_ids(self):
        from scripts.probe_repeated_repair import compare_tokens
        first = episode()
        first["task_id"] = "first"
        action = {"prompt_token_ids": [4], "completion_token_ids": [8]}
        first["turns"][2]["action"] = action
        hint = {**action, "prompt_token_ids": [5]}
        rows = [{"task_id": "first", "hint_action": hint}]
        self.assertEqual(compare_tokens([first], rows),
                         dict(paired=1, distinct_prompts=1, identical_completions=1))
        hint.update(completion_token_ids=[7])
        self.assertEqual(compare_tokens([first], rows)["identical_completions"], 0)
        hint.update(prompt_token_ids=[4])
        self.assertEqual(compare_tokens([first], rows)["distinct_prompts"], 0)
        rows[0]["task_id"] = "wrong"
        with self.assertRaises(ValueError):
            compare_tokens([first], rows)
        with self.assertRaises(ValueError):
            compare_tokens([first], [])
