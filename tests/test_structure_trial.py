import unittest
from scripts.check_train_sampling import budget
from scripts.audit_structure_trial import validate_draft, verify_edit, tally, arm_summary


class Echo:
    def apply_chat_template(self, messages, **kwargs):
        return [ord(x) for x in messages[0]["content"]]


class TrialTests(unittest.TestCase):
    def test_no_partial_draft_or_unscored_eos(self):
        item = dict(matched=True, fallback=None, draft_argmax=[1, 2], completion_token_ids=[1, 2])
        validate_draft(item, [1, 2])
        for change in (
            dict(draft_argmax=[1]),
            dict(draft_argmax=[1, 3]),
            dict(completion_token_ids=[1]),
            dict(fallback={}),
            dict(matched=False),
        ):
            with self.assertRaises(ValueError):
                validate_draft({**item, **change}, [1, 2])

    def test_edit_cannot_change_two_tokens_or_eos(self):
        scores = [[[x, 0], [3, -1]] for x in [1, 2, 8]]
        edit = dict(index=1, ids=[1, 3, 8], penalty=1)
        verify_edit(edit, scores, [1, 2, 8], True)
        for change in (
            dict(ids=[3, 3, 8]),
            dict(ids=[1, 2, 3], index=2),
            dict(penalty=0.3),
            dict(ids=[1, 2, 8]),
        ):
            with self.assertRaises(ValueError):
                verify_edit({**edit, **change}, scores, [1, 2, 8], True)
        with self.assertRaises(ValueError):
            verify_edit(edit, scores, [1, 2, 8], False)

    def test_program_changes_and_success_are_separate(self):
        rows = [
            dict(
                A=dict(
                    repeat=False,
                    success=False,
                    public=dict(success=True),
                    final=dict(success=False),
                ),
                B=dict(success=True),
            )
        ]
        self.assertEqual(tally(rows, "A", "B"), dict(gained=1, lost=0, both=0, neither=0))
        self.assertEqual(arm_summary(rows, "A"), dict(changed=1, public=1, terminal=0, success=0))

    def test_untruncated_train_and_unique_slots(self):
        settings = dict(samples_per_task=4, max_prompt_tokens=10, max_new_tokens=512)
        tasks = [dict(task_id=i, prompt=str(i), split="train") for i in range(119)]
        self.assertEqual(budget(tasks, Echo(), settings, 515)["candidate_slots"], 476)
        for bad in (dict(split="dev"), dict(prompt="1"), dict(prompt="x" * 11), dict(task_id=1)):
            with self.assertRaises(ValueError):
                budget([{**tasks[0], **bad}, *tasks[1:]], Echo(), settings, 600)
        with self.assertRaises(ValueError):
            budget(tasks, Echo(), settings, 514)
