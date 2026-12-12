"""Admission and target-mask tests with private sentinels and offline doubles."""

import hashlib
import json
import unittest

from posttrainlab.correction_history import build_history_pairs, classify_episode
from posttrainlab.provenance import canonical_sha256
from posttrainlab.repair import public_feedback
from posttrainlab.repair_history import history_identity
from posttrainlab.repair_sft import prepare_repair_sft_rows


class Template:
    """A tiny local tokenizer whose final separator is supervised."""

    def get_chat_template(self):
        return "role-byte content EOT"

    def apply_chat_template(self, messages, **kwargs):
        ids = []
        for message in messages:
            ids += [ord(message["role"][0]), *message["content"].encode(), 0]
        return ids + ([ord("a")] if kwargs["add_generation_prompt"] else [])


def source(first="assertion_failed", final=True, truncated=False, **overrides):
    """Minimal doubles for the fields retained after load_repair_run."""
    template = Template().get_chat_template()
    policy = {"fixture": False, "kind": "huggingface", "token_accounting": "model_token_ids",
              "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
              **history_identity(template)}
    initial = [{"role": "system", "content": "Repair."}, {"role": "user", "content": "Return 2."}]
    turns, history = [], list(initial)
    statuses = [first] if first == "passed" or truncated else [first, "passed"]
    for i, status in enumerate(statuses):
        ok = status == "passed"
        outcome = {"status": status, "ok": True, "success": ok, "tests_total": 1, "tests_passed": int(ok),
                   "errors": ["PRIVATE-PUBLIC-DETAIL"]}
        text = "" if status == "invalid_source" else "x=2" if ok else "x=1"
        feedback = public_feedback(outcome)
        turns.append({"turn_index": i, "action": {"completion": text, "finish_reason": "eos",
                      "other": "PRIVATE-ACTION"}, "code_sha256": canonical_sha256(text) if text else None,
                      "public_result": outcome, "feedback_consumed": i < len(statuses) - 1,
                      "feedback_message": feedback, "input_messages_sha256": canonical_sha256(history)})
        history += [{"role": "assistant", "content": text}, {"role": "user", "content": feedback}]
    e = {"kind": "code_repair_episode", "ok": True, "split": "train", "fixture": False,
         "episode_id": "e1", "task_id": "task-1", "policy_identity": policy,
         "task_sha256": "a" * 64, "bundle_id": "b" * 64, "protocol_sha256": "c" * 64,
         "initial_messages": initial, "turns": turns, "final_candidate_turn": len(turns) - 1,
         "truncated": truncated, "terminated": not truncated, "success": final and not truncated,
         "final_result": {"ok": True, "success": final, "errors": ["PRIVATE-FINAL"]}}
    e["episode_sha256"] = canonical_sha256(e)
    run = {"kind": "code_repair_run", "fixture": False, "ok": True, "split": "train",
           "train_only": True, "token_accounting_verified": True,
           "private_feedback_to_policy": False, "policy_identity": policy,
           "task_count": 1, "task_ids": ["task-1"], "complete_task_coverage": True,
           "bundle_id": "b" * 64, "protocol_sha256": "c" * 64, "episode_count": 1,
           "evidence_level": "model_execution", **overrides}
    run["run_id"] = canonical_sha256(run)
    return run, [e]


class HistoryTests(unittest.TestCase):
    def test_recovered_pair_is_public_and_supervises_exactly_one_shared_target(self):
        for first in ("assertion_failed", "invalid_source"):
            run, records = source(first)
            before = canonical_sha256(records)
            pairs, report = build_history_pairs(run, records, Template(), 1024)
            self.assertEqual(canonical_sha256(records), before)
            self.assertEqual(report["status"], "aligned")
            self.assertFalse(report["training_executed"])
            self.assertEqual(report["pair_count"], 1)
            self.assertEqual(classify_episode(records[0]), "recovered")
            self.assertNotIn("PRIVATE", json.dumps([pairs, report]))
            self.assertNotIn("x=2", json.dumps(report))
            row = pairs[0]
            h0, h1 = row["H0"], row["H1"]
            self.assertEqual(h0["messages"], h1["messages"][:2] + h1["messages"][-1:])
            self.assertEqual((h0["target_turn"], h1["target_turn"]), (0, 1))
            for example in (h0, h1):
                [encoded], _ = prepare_repair_sft_rows([example], Template(), 1024)
                labels = encoded["labels"]
                n = row["target_tokens"]
                self.assertEqual(labels[:-n], [-100] * (len(labels) - n))
                self.assertEqual(labels[-n:], encoded["input_ids"][-n:])
                self.assertEqual(canonical_sha256(labels[-n:]), row["target_sha256"])

    def test_first_pass_truncations_and_final_failures_do_not_train(self):
        for options, reason in [({"first": "passed"}, "initial_success"), ({"truncated": True}, "truncated"),
                                ({"first": "passed", "final": False}, "final_failed"), ({"final": False}, "final_failed")]:
            run, records = source(**options)
            self.assertEqual(classify_episode(records[0]), reason)
            rows, report = build_history_pairs(run, records, None, 1024)
            self.assertEqual((rows, report["status"], report["aligned"]), ([], "no_recoveries", False))
            self.assertEqual(report["exclusions"], {reason: 1})
        self.assertEqual(classify_episode({"ok": False}), "unscored")

    def test_run_boundaries_and_rehashed_feedback(self):
        for change in ({"split": "dev"}, {"train_only": False}, {"fixture": True}, {"ok": False},
                       {"token_accounting_verified": False}, {"complete_task_coverage": False}, {"task_count": 2},
                       {"kind": "paired_repair_run"}, {"task_ids": ["wrong"]}, {"private_feedback_to_policy": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_history_pairs(*source(**change), Template(), 1024)
        run, records = source()
        episode = records[0]
        episode["turns"][0]["feedback_message"] = "PRIVATE"
        del episode["episode_sha256"]
        episode["episode_sha256"] = canonical_sha256(episode)
        with self.assertRaises(ValueError):
            build_history_pairs(run, records, Template(), 1024)

    def test_length_stops_or_repeated_code_excluded(self):
        for reason in ("generation_length", "unchanged_program"):
            run, records = source()
            episode = records[0]
            if reason == "generation_length":
                episode["turns"][0]["action"]["finish_reason"] = "length"
            else:
                episode["turns"][1]["code_sha256"] = episode["turns"][0]["code_sha256"]
            del episode["episode_sha256"]
            episode["episode_sha256"] = canonical_sha256(episode)
            pairs, report = build_history_pairs(run, records, Template(), 1024)
            self.assertFalse(pairs)
            self.assertEqual(report["exclusions"], {reason: 1})

    def test_overlength_and_different_supervision_block_the_pair(self):
        class Drift(Template):
            def apply_chat_template(self, messages, **kwargs):
                ids = super().apply_chat_template(messages, **kwargs)
                if len(messages) == 5:
                    ids[-1] += 1
                return ids
        for tokenizer, length, reason in ((Template(), 64, "overlength"), (Drift(), 1024, "target_mismatch")):
            pairs, report = build_history_pairs(*source(), tokenizer, length)
            self.assertEqual((pairs, report["aligned"], report["status"]), ([], False, "blocked"))
            self.assertEqual(report["exclusions"], {reason: 1})

    def test_empty_target_prefix_or_template_errors_never_emit_partial_rows(self):
        class Empty(Template):
            def apply_chat_template(self, messages, **kwargs):
                ids = super().apply_chat_template(messages, **kwargs)
                return ids[:-4] if len(messages) == 5 else ids

        class Prefix(Template):
            def apply_chat_template(self, messages, **kwargs):
                ids = super().apply_chat_template(messages, **kwargs)
                if len(messages) == 5:
                    ids[0] += 1
                return ids

        class Other(Template):
            def get_chat_template(self):
                return "different"

        for tokenizer, reason in ((Empty(), "zero_target"), (Prefix(), "prefix_mismatch"),
                                  (Other(), "template_mismatch"), (None, "tokenization_failed")):
            pairs, report = build_history_pairs(*source(), tokenizer, 1024)
            self.assertFalse(pairs)
            self.assertEqual(report["exclusions"], {reason: 1})

    def test_one_bad_pair_blocks_the_whole_cohort(self):
        run, records = source(task_ids=["task-1", "task-2"], task_count=2, episode_count=2)
        _, [second] = source()
        second.update(task_id="task-2", episode_id="e2")
        second["turns"][-1]["action"]["completion"] = "x=2" + " " * 1024
        del second["episode_sha256"]
        second["episode_sha256"] = canonical_sha256(second)
        pairs, report = build_history_pairs(run, records + [second], Template(), 1024)
        self.assertEqual((pairs, report["pair_count"], report["recovered_count"]), ([], 0, 2))
        self.assertEqual(report["exclusions"], {"overlength": 1, "cohort_blocked": 1})
