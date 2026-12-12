import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from evals.dev_replay import answer, select_cases


class ReplayTests(unittest.TestCase):
    def test_only_retrieved_passages_reach_responder(self):
        row = {"id": 1, "question": "How?", "actual_contexts": ["CONTENT: passage"],
               "reference": "hidden", "relevant_contexts": ["private"], "actual_response": "old"}
        generate = Mock(return_value={"final_answer": "new answer"})
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                self.assertEqual(answer(row, Path(tmp), generate), "new answer")
            generate.assert_called_once_with(dict(
                current_query="How?", documents=["CONTENT: passage"], plan=[],
                messages=[{"role": "user", "content": "How?"}]))
            row["actual_contexts"] = ["CONTENT: different passage"]
            answer(row, Path(tmp), generate)
            self.assertEqual(generate.call_count, 2)

    def test_focus_is_ordered_and_restricted_to_development_ids(self):
        rows = {1: {}, 2: {}}
        self.assertEqual(select_cases(rows, [2, 1]), (2, 1))
        for invalid in ([], [1, 1], [101], [2, 99]):
            with self.assertRaises(ValueError):
                select_cases(rows, invalid)
