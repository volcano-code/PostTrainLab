import unittest
from scripts.compare_feedback_cpu import summarize, verify_pairing


def fake_row(name, order, verdicts):
    row = dict(task_id=name, order=order)
    for arm, score in zip("AB", verdicts, strict=True):
        row[arm] = dict(changed=True, success=score, public={"success": True, "candidate_executed": True},
                        final={"success": score, "candidate_executed": True},
                        action=dict(completion_token_ids=[3], prompt_token_ids=[ord(arm)],
                                    completion_tokens=1, prompt_tokens=1, generation_seconds=0.1))
    return row


class FeedbackTests(unittest.TestCase):
    def test_final_and_public_are_separate(self):
        rows = [fake_row("a", "AB", (True, False)), fake_row("b", "BA", (False, True))]
        m = summarize(rows)
        self.assertEqual(m["public"]["both"], 2)
        self.assertEqual(m["success"]["a_only"], 1)
        self.assertEqual(m["success"]["b_only"], 1)
        self.assertEqual(m["identical_outputs"], 2)
        self.assertEqual(m["A"]["completion_tokens"], 2)
        self.assertEqual(m["B"]["grader_calls"], 2)

    def test_pairs_must_be_complete_and_counterbalanced(self):
        rows = [fake_row("a", "AB", (True, False)), fake_row("b", "BA", (False, True))]
        verify_pairing(rows, ["a", "b"])
        for ids in (["a"], ["b", "a"], ["a", "a"], []):
            with self.assertRaises(ValueError):
                verify_pairing(rows, ids)
        rows[1]["order"] = "AB"
        with self.assertRaises(ValueError):
            verify_pairing(rows, ["a", "b"])
