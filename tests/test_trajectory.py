"""Regression checks for risks that can corrupt policy training silently."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from posttrainlab.trajectory import audit_trajectories, validate_trajectory


def episode():
    return {
        "trajectory_id": "episode-1",
        "group_id": "task-1-group-1",
        "task_id": "task-1",
        "policy_revision": "a" * 40,
        "token_ids": [1, 2, 3, 4, 5, 6],
        "roles": ["system", "user", "assistant", "tool", "assistant", "assistant"],
        "loss_mask": [False, False, True, False, True, True],
        "behavior_logprobs": [None, None, -1.2, None, -0.2, 0.0],
        "terminated": True,
        "truncated": False,
        "terminal_reward": 1.0,
        "context_transforms": [],
    }


class TrajectoryValidationTests(unittest.TestCase):
    def assert_invalid(self, record, fragment):
        errors = validate_trajectory(record)
        self.assertTrue(errors)
        self.assertTrue(any(fragment in error for error in errors), errors)

    def test_valid_multiturn_episode(self):
        self.assertEqual(validate_trajectory(episode()), [])

    def test_tool_output_cannot_contribute_to_policy_loss(self):
        record = episode()
        record["loss_mask"][3] = True
        record["behavior_logprobs"][3] = -0.1
        self.assert_invalid(record, "non-assistant token")

    def test_trainable_actions_require_behavior_probabilities(self):
        for value in (None, 0.1, True, "-0.1", float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                record = episode()
                record["behavior_logprobs"][2] = value
                self.assert_invalid(record, "finite and <= 0")

    def test_nonfinite_masked_logprobs_are_not_hidden(self):
        record = episode()
        record["behavior_logprobs"][0] = float("nan")
        self.assert_invalid(record, "finite number or null")

    def test_missing_logprob_vector_is_rejected(self):
        record = episode()
        del record["behavior_logprobs"]
        self.assert_invalid(record, "missing required field: behavior_logprobs")

    def test_vectors_must_align(self):
        for key in ("roles", "loss_mask", "behavior_logprobs"):
            with self.subTest(key=key):
                record = episode()
                record[key].pop()
                self.assert_invalid(record, f"{key} length")

    def test_token_ids_are_nonnegative_integers_not_booleans(self):
        for value in (-1, True, 0.5, None):
            with self.subTest(value=value):
                record = episode()
                record["token_ids"][0] = value
                self.assert_invalid(record, "nonnegative integer")

    def test_binary_integer_masks_are_valid_but_other_numbers_are_not(self):
        record = episode()
        record["loss_mask"] = [0, 0, 1, 0, 1, 1]
        self.assertEqual(validate_trajectory(record), [])
        for value in (2, -1, 1.0, "true", None):
            with self.subTest(value=value):
                record = episode()
                record["loss_mask"][2] = value
                self.assert_invalid(record, "boolean or integer 0/1")

    def test_episode_needs_trainable_tokens(self):
        record = episode()
        record["loss_mask"] = [False] * 6
        self.assert_invalid(record, "at least one trainable")

    def test_termination_and_truncation_are_distinct(self):
        record = episode()
        record["truncated"] = True
        self.assert_invalid(record, "cannot both be true")
        record["terminated"] = False
        record["terminal_reward"] = None
        self.assertEqual(validate_trajectory(record), [])
        record["terminated"] = 1
        self.assert_invalid(record, "terminated must be a boolean")

    def test_terminal_reward_is_available_and_finite(self):
        for value in (None, float("nan"), float("inf"), True, 10**400):
            with self.subTest(value=value):
                record = episode()
                record["terminal_reward"] = value
                self.assert_invalid(record, "terminal_reward")

    def test_immutable_revision_and_nonempty_ids(self):
        for field, value in (("policy_revision", "main"), ("trajectory_id", "  "), ("task_id", 1)):
            with self.subTest(field=field):
                record = episode()
                record[field] = value
                self.assert_invalid(record, field)

    def test_context_transforms_require_hashes_and_explicit_alignment(self):
        transform = {
            "kind": "compaction",
            "input_sha256": "a" * 64,
            "output_sha256": "b" * 64,
            "alignment_verified": True,
        }
        record = episode()
        record["context_transforms"] = [transform]
        self.assertEqual(validate_trajectory(record), [])
        for field, value in (("kind", "unknown"), ("output_sha256", "latest"), ("alignment_verified", False), ("alignment_verified", 1)):
            with self.subTest(field=field, value=value):
                changed = copy.deepcopy(record)
                changed["context_transforms"][0][field] = value
                self.assert_invalid(changed, field)

    def test_optional_policy_version_is_not_a_boolean(self):
        for value in (False, -1, "2"):
            with self.subTest(value=value):
                record = episode()
                record["rollout_policy_version"] = value
                self.assert_invalid(record, "rollout_policy_version")
        record["rollout_policy_version"] = 0
        self.assertEqual(validate_trajectory(record), [])

    def test_wrong_container_types_report_errors_not_exceptions(self):
        self.assert_invalid([], "JSON object")
        for field in ("token_ids", "roles", "loss_mask", "behavior_logprobs", "context_transforms"):
            with self.subTest(field=field):
                record = episode()
                record[field] = None
                self.assert_invalid(record, f"{field} must be a list")
        record = episode()
        record["roles"][0] = {}
        record["context_transforms"] = [None, {"kind": []}]
        self.assert_invalid(record, "roles[0]")


class TrajectoryFileAuditTests(unittest.TestCase):
    def audit_text(self, text):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "episodes.jsonl"
            path.write_text(text, encoding="utf-8")
            return audit_trajectories(path)

    def test_independent_episodes_in_one_group_are_valid(self):
        first, second = episode(), episode()
        second["trajectory_id"] = "episode-2"
        result = self.audit_text(json.dumps(first) + "\n\n" + json.dumps(second) + "\n")
        self.assertEqual(result, {"ok": True, "record_count": 2, "errors": []})

    def test_duplicate_trajectory_rows_are_rejected(self):
        line = json.dumps(episode())
        result = self.audit_text(line + "\n" + line)
        self.assertFalse(result["ok"])
        self.assertEqual(result["record_count"], 2)
        self.assertTrue(any("duplicate trajectory_id" in error for error in result["errors"]))

    def test_malformed_json_and_nonfinite_json_numbers_fail(self):
        for text in ("{broken}", '[1, 2]', json.dumps({**episode(), "terminal_reward": float("nan")})):
            with self.subTest(text=text):
                self.assertFalse(self.audit_text(text)["ok"])

    def test_duplicate_json_keys_do_not_silently_override_metadata(self):
        text = json.dumps(episode())[:-1] + ', "trajectory_id": "replacement"}'
        result = self.audit_text(text)
        self.assertFalse(result["ok"])
        self.assertTrue(any("duplicate JSON object key" in error for error in result["errors"]))

    def test_empty_or_missing_files_cannot_pass(self):
        self.assertFalse(self.audit_text("\n\n")["ok"])
        with tempfile.TemporaryDirectory() as temporary:
            result = audit_trajectories(Path(temporary) / "missing.jsonl")
        self.assertFalse(result["ok"])
        self.assertEqual(result["record_count"], 0)


if __name__ == "__main__":
    unittest.main()
