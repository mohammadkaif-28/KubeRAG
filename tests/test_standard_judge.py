"""Offline request counts for the Standard judge, including interrupted samples."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from evals import metrics
from evals.budget import JudgeBudget
from evals.benchmark import FIELDS, metric_inputs, progress, settings
from evals.metrics import StructuredJudge, STANDARD_MODEL
from evals.scoring import JudgeUnavailableError, score_samples
from openai import BadRequestError
from ragas.metrics.collections.answer_correctness.util import (
    StatementGeneratorInput, StatementGeneratorOutput, StatementGeneratorPrompt,
)
from ragas.metrics.collections.faithfulness import util as faith
from ragas.metrics.collections.answer_relevancy.util import AnswerRelevanceOutput


def reply(content):
    return NS(choices=[NS(finish_reason="stop", message=NS(content=content))],
              usage=NS(prompt_tokens=10, completion_tokens=5))


def bad_request(code):
    response = NS(status_code=400, request=NS(headers={}), headers={}, history=[], next_request=None)
    return BadRequestError("private error", response=response,
                           body={"error": {"code": code, "failed_generation": "private text"}})


class StandardJudgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.create = AsyncMock()

    def judge(self, key, model=STANDARD_MODEL):
        client = NS(base_url="https://test.invalid", chat=NS(completions=NS(create=self.create)))
        judge = StructuredJudge(model, "unused", "", client)
        judge.delay = 0
        judge.cache_dir = self.cache
        judge.begin_sample(key)
        return judge

    def test_identical_ragas_statements_and_model_isolation(self):
        self.create.return_value = reply('{"statements":["Redis is running."]}')
        data = dict(question="What is running?", answer="Redis is running.")
        first = faith.StatementGeneratorPrompt().to_string(faith.StatementGeneratorInput(**data))
        second = StatementGeneratorPrompt().to_string(StatementGeneratorInput(**data))
        asyncio.run(self.judge("faith").agenerate(first, faith.StatementGeneratorOutput))
        next_judge = self.judge("correctness")
        asyncio.run(next_judge.agenerate(second, StatementGeneratorOutput))
        self.assertEqual(self.create.await_count, 1)
        self.assertEqual(next_judge.usage["restored_calls"], 1)
        asyncio.run(self.judge("correctness", "other").agenerate(second, StatementGeneratorOutput))
        asyncio.run(self.judge("correctness").agenerate(second + " changed", StatementGeneratorOutput))
        self.assertEqual(self.create.await_count, 3)

    def test_resume_keeps_three_distinct_relevance_draws(self):
        self.create.side_effect = [reply('{"question":"Q%d","noncommittal":0}' % i) for i in range(3)]
        async def draw(n):
            judge = self.judge("relevance")
            return [(await judge.agenerate("same", AnswerRelevanceOutput)).question for _ in range(n)]
        self.assertEqual(asyncio.run(draw(2)), ["Q0", "Q1"])
        self.assertEqual(asyncio.run(draw(3)), ["Q0", "Q1", "Q2"])
        self.assertEqual(self.create.await_count, 3)

    def test_invalid_json_is_never_cached(self):
        self.create.side_effect = [reply('{'), reply('{"statements":["OK"]}')]
        with self.assertRaises(ValueError):
            asyncio.run(self.judge("x").agenerate("q", StatementGeneratorOutput))
        result = asyncio.run(self.judge("x").agenerate("q", StatementGeneratorOutput))
        self.assertEqual(result.statements, ["OK"])
        self.assertEqual(self.create.await_count, 2)

    def test_budget_resumes_counts_real_usage_and_skips_cache_hits(self):
        path = self.cache / "ledger.sqlite3"
        judge = self.judge("s")
        judge.budget = JudgeBudget(path)
        self.create.return_value = reply('{"statements":["ok"]}')
        for _ in range(2):
            asyncio.run(judge.agenerate("same", StatementGeneratorOutput))
        self.assertEqual(self.create.await_count, 1)
        self.assertEqual(JudgeBudget(path).estimated_usd, (10 * 330 + 5 * 710) / 1e9)

    def test_interrupted_reservations_block_dispatch_after_restart(self):
        path = self.cache / "ledger.sqlite3"
        ledger = JudgeBudget(path)
        for _ in range(4):
            ledger.reserve(dict(model=STANDARD_MODEL, max_completion_tokens=4096))
        judge = self.judge("s")
        judge.budget = JudgeBudget(path)
        with self.assertRaisesRegex(JudgeUnavailableError, "budget"):
            asyncio.run(judge.agenerate("new", StatementGeneratorOutput))
        self.create.assert_not_awaited()

    def test_missing_usage_preserves_reservation_and_pauses(self):
        judge = self.judge("s")
        judge.budget = JudgeBudget(self.cache / "ledger.sqlite3")
        self.create.return_value = NS(usage=None)
        for _ in range(2):
            with self.assertRaisesRegex(JudgeUnavailableError, "Missing token usage"):
                asyncio.run(judge.agenerate("new", StatementGeneratorOutput))
        self.assertGreater(judge.budget.estimated_usd, 0.04)
        self.assertEqual(self.create.await_count, 1)

    def test_parse_failure_isolated_with_no_duplicate_charge_and_order_preserved(self):
        judge = self.judge("s")
        judge.budget = JudgeBudget(self.cache / "ledger.sqlite3")
        self.create.side_effect = [bad_request("output_parse_failed"),
                                   reply('{"verdict":1,"reason":"Yes"}'),
                                   reply('{"verdict":0,"reason":"No"}')]
        inputs = [dict(user_input=q, retrieved_contexts=["text"], reference="ref")
                  for q in ["A", "B", "C"]]
        rows = asyncio.run(score_samples(
            metrics.ContextPrecision(llm=judge), inputs, label="Context Precision",
            settings=settings(STANDARD_MODEL), directory=self.cache, cooldown=0, defer_index=0,
        ))
        self.assertEqual(self.create.await_count, 3)
        self.assertEqual(rows[0].value, 0)
        self.assertIn("400 output_parse_failed", rows[1].error)
        self.assertNotIn("private", rows[1].error)
        self.assertNotEqual(rows[1].value, rows[1].value)
        self.assertAlmostEqual(rows[2].value, 1)
        self.assertGreater(judge.budget.estimated_usd, 0.046)

    def test_account_and_unknown_400_pause_with_sanitized_context(self):
        for code in ("blocked_api_access", "private"):
            judge = self.judge("s")
            judge.budget = JudgeBudget(self.cache / "ledger.sqlite3")
            self.create.side_effect = bad_request(code)
            with self.assertRaises(JudgeUnavailableError) as err:
                asyncio.run(score_samples(
                    metrics.ContextPrecision(llm=judge),
                    [dict(user_input="a", retrieved_contexts=["text"], reference="ref")] * 2,
                    label="Context Precision", settings={}, directory=self.cache, cooldown=0,
                ))
            self.assertIn("sample 1/2", str(err.exception))
            self.assertIn("unknown" if code == "private" else code, str(err.exception))
            self.assertNotIn("private", str(err.exception))
        self.assertEqual(self.create.await_count, 2)

    def test_full_resume_is_offline_after_preflight_and_skips_sleep(self):
        samples = [dict(id=1, question="Q", actual_response="A", reference="A",
                        actual_contexts=["A"], expected_tools=["search"],
                        actual_tools_called=["search"])]
        data = dict(capture_version=2, rag_samples=samples)
        metric = NS(ascore=AsyncMock(return_value=NS(value=0.75)))
        for label in FIELDS:
            asyncio.run(score_samples(metric, metric_inputs(label, samples), label=label,
                                      directory=self.cache, settings=settings(STANDARD_MODEL)))
        report = progress(data, directory=self.cache)
        self.assertEqual(report["Tool Correctness (local)"]["mean"], 1.0)
        self.assertEqual(report["Context Precision"]["mean"], 0.75)
        self.assertEqual(progress(data, "other", self.cache)["Context Precision"]["scored"], 0)
        with (patch.object(metrics, "CHECKPOINTS", self.cache),
              patch.object(metrics, "JUDGE_MODEL", STANDARD_MODEL),
              patch.object(metrics, "save_metric"),
              patch("asyncio.sleep", new_callable=AsyncMock) as sleep):
            embeddings = Mock(spec=metrics.HuggingFaceEmbeddings)
            result = asyncio.run(metrics._run_experiments(data, None, self.judge("x"), embeddings,
                                                         defer_precision_id="1"))
        self.assertEqual(len(result), 6)
        self.assertEqual(list(result)[-2], "context_precision")
        self.assertEqual(result["answer_correctness"]["answer_correctness"].item(), 0.75)
        self.create.assert_not_awaited()
        self.assertFalse(embeddings.mock_calls)
        sleep.assert_not_awaited()
