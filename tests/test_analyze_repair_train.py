import unittest
from unittest.mock import Mock, patch

from scripts.analyze_repair_train import metrics, task_row, verify_tokens


def episode(*hashes, final=True, truncated=False):
    turns = []
    for i, code in enumerate(hashes):
        success = i + 1 == len(hashes) and not truncated
        status = "passed" if success else ("failed" if code else "invalid_source")
        turns.append(dict(code_sha256=code, public_result={"status": status, "success": success},
                          feedback_consumed=not success, feedback_message="failure",
                          action=dict(completion="code", finish_reason="eos", completion_tokens=2,
                                      completion_token_ids=[12, 13], prompt_token_ids=[4])))
    return dict(task_id="task", budget={"used": {"generated_tokens": len(hashes)*2}},
                ok=True, initial_messages=[], turns=turns, final_candidate_turn=len(turns)-1,
                stop_reason="max_turns" if truncated else "public_passed", truncated=truncated,
                success=final and not truncated, terminated=not truncated, final_result={"success": final})


class AnalysisTest(unittest.TestCase):
    def test_separate_terminal_failure_from_public_failure(self):
        episodes = [episode("a"), episode("b", final=False), episode("a", "b"),
                    episode("a", "a", "a", truncated=True), episode(None, "b", final=False)]
        rows = [task_row(e, {}) for e in episodes]
        result = metrics(rows)
        self.assertEqual(result["initial_success"], 1)
        self.assertEqual(result["public_pass_final_fail"], 2)
        self.assertEqual(result["first_public_failures"], 3)
        self.assertEqual(result["truncated"], 1)
        self.assertEqual(result["recovery_rate"], 1/3)
        self.assertEqual(result["unchanged_retries"], 2)
        self.assertEqual(result["comparable_retries"], 3)
        self.assertEqual(result["retries"], 4)
        self.assertEqual(result["unchanged_tasks"], 1)
        self.assertEqual(result["comparable_retried_tasks"], 2)
        self.assertEqual(result["cost"]["generated_tokens"], 18)
        self.assertTrue(all(r["sft_exposures"] == 0 for r in rows))

    def test_missing_denominators_and_partially_comparable(self):
        row = task_row(episode("a", "a", None, truncated=True), {"task": 1})
        self.assertEqual(row["sft_exposures"], 1)
        self.assertEqual(metrics([row])["comparable_retries"], 1)
        self.assertEqual(metrics([row])["comparable_retried_tasks"], 0)
        self.assertIsNone(metrics([task_row(episode("x"), {})])["recovery_rate"])
        self.assertIsNone(metrics([])["recovery_rate"])

    @patch("scripts.analyze_repair_train._validate_pair_decode")
    @patch("scripts.analyze_repair_train.prepare_repair_prompt", return_value=[4])
    def test_history_matches_model_inputs_and_completion(self, prompt, decode):
        item = episode("a", "b")
        tok = Mock()
        tok.decode.return_value = "code"
        run = {"protocol": dict(max_new_tokens_per_turn=4, max_generated_tokens=5,
                                max_prompt_tokens=10), "policy_identity": {}}
        self.assertEqual(verify_tokens(run, [item], tok), 2)
        self.assertEqual(decode.call_args.args[2], 3)
        self.assertEqual(prompt.call_args.args[0][-1], {"role": "user", "content": "failure"})
        tok.decode.return_value = "different"
        with self.assertRaisesRegex(ValueError, "completion"):
            verify_tokens(run, [item], tok)
        tok.decode.return_value = "code"
        item["turns"][1]["action"]["prompt_token_ids"] = [9]
        with self.assertRaisesRegex(ValueError, "prompt"):
            verify_tokens(run, [item], tok)
