"""Offline checks for evaluation recovery; no judge requests."""
import asyncio
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

spec = importlib.util.spec_from_file_location('eval_scoring', Path(__file__).parents[1] / 'evals/scoring.py')
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)

class ScoringRecoveryTests(unittest.TestCase):
    def test_daily_quota_pauses_and_resumes_at_missing_row(self):
        with TemporaryDirectory() as directory:
            metric = SimpleNamespace(ascore=AsyncMock(side_effect=[
                SimpleNamespace(value=0.5), scoring.JudgeUnavailableError('quota', 2030)]))
            args = dict(label='precision', settings={}, directory=directory, cooldown=0)
            rows = [{'id': 1}, {'id': 2}, {'id': 3}]
            with self.assertRaises(scoring.JudgeUnavailableError) as err:
                asyncio.run(scoring.score_samples(metric, rows, **args))
            self.assertEqual(err.exception.retry_after, 2030)
            self.assertEqual(metric.ascore.await_count, 2)
            metric.ascore = AsyncMock(return_value=SimpleNamespace(value=1.0))
            restored = asyncio.run(scoring.score_samples(metric, rows, **args))
            self.assertEqual([r.value for r in restored], [0.5, 1.0, 1.0])
            self.assertEqual(metric.ascore.await_count, 2)

    def test_failure_is_missing_and_success_resumes(self):
        with TemporaryDirectory() as directory:
            metric = SimpleNamespace(ascore=AsyncMock(side_effect=[
                ValueError('Failed to validate JSON'), ValueError('Failed to validate JSON'),
                SimpleNamespace(value=0.8)]))
            args = dict(label='correctness', settings={'model':'test'}, directory=directory, cooldown=0)
            rows = asyncio.run(scoring.score_samples(metric, [{'response':'a'}, {'response':'b'}], **args))
            self.assertNotEqual(rows[0].value, rows[0].value)
            self.assertEqual(rows[0].error, 'judge_json_validation')
            self.assertEqual(rows[1].value, 0.8)
            metric.ascore = AsyncMock(return_value=SimpleNamespace(value=0.6))
            rows = asyncio.run(scoring.score_samples(metric, [{'response':'a'}, {'response':'b'}], **args))
            self.assertEqual(metric.ascore.await_count, 1)
            self.assertEqual([r.value for r in rows], [0.6, 0.8])
            args['settings'] = {'model':'changed'}
            asyncio.run(scoring.score_samples(metric, [{'response':'a'}, {'response':'b'}], **args))
            self.assertEqual(metric.ascore.await_count, 3)

    def test_non_json_error_is_not_retried(self):
        with TemporaryDirectory() as directory:
            metric = SimpleNamespace(ascore=AsyncMock(side_effect=RuntimeError('private error')))
            rows=asyncio.run(scoring.score_samples(metric,[{}],label='test',settings={},directory=directory,cooldown=0))
            self.assertEqual(metric.ascore.await_count,1)
            self.assertEqual(rows[0].error,'RuntimeError')
            self.assertNotIn('private error', next(Path(directory).glob('*.json')).read_text())

if __name__ == '__main__':
    unittest.main()
