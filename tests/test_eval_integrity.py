"""Evaluation capture and reporting must preserve the evidence actually seen."""
import unittest
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory
from pathlib import Path
import ast
from evals import pipeline, guardrails_eval

class EvalIntegrityTests(unittest.TestCase):
    def test_capture_preserves_evidence_and_isolates_runs(self):
        response=Mock(status_code=200)
        response.json.return_value={'answer':'a'*1200,'sources':['c'*1800], 'status':'Response generated.', 'tools_called':['retrieve_documents']}
        data={'rag_samples':[{'question':'q','relevant_contexts':['golden']} ]}
        with patch.object(pipeline.requests,'post',return_value=response) as post, patch.object(pipeline,'save_results'):
            one=pipeline.run_pipeline(data);two=pipeline.run_pipeline(data)
        self.assertEqual(len(one['rag_samples'][0]['actual_response']),1200)
        self.assertEqual(len(one['rag_samples'][0]['actual_contexts'][0]),1800)
        self.assertNotEqual(one['run_id'],two['run_id'])
        self.assertNotEqual(post.call_args_list[0].kwargs['json']['thread_id'],post.call_args_list[1].kwargs['json']['thread_id'])

    def test_api_failure_never_uses_golden_context(self):
        with patch.object(pipeline.requests,'post',side_effect=pipeline.requests.Timeout),patch.object(pipeline,'save_results'):
            row=pipeline.run_pipeline({'rag_samples':[{'question':'q','relevant_contexts':['golden']} ]})['rag_samples'][0]
        self.assertEqual(row['actual_contexts'],[])
        self.assertEqual(row['pipeline_status'],'error')
        self.assertEqual(row['pipeline_error'],'Timeout')

    def test_guardrail_dialog_is_not_blocked(self):
        self.assertTrue(guardrails_eval._is_blocked({'guardrail_action':'block'}))
        for action in ['pass','dialog']:
            self.assertFalse(guardrails_eval._is_blocked({'guardrail_action':action}))
        with self.assertRaises(ValueError): guardrails_eval._is_blocked({})
        summary=guardrails_eval.compute_guardrails_metrics([{'result':'TN'},{'result':'ERROR'}])
        self.assertEqual(summary['errors'],1)
        self.assertEqual(summary['evaluated'],1)

    def test_metric_preparation_never_replaces_or_truncates_context(self):
        tree=ast.parse(Path('evals/metrics.py').read_text(encoding='utf-8-sig'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_prep_samples')
        ns={};exec(compile(ast.Module(body=[node],type_ignores=[]),'metrics','exec'),ns)
        rows=ns['_prep_samples']({'rag_samples':[
            {'actual_response':'a'*1200,'actual_contexts':['c'*5000]},
            {'actual_response':'refusal','actual_contexts':[],'relevant_contexts':['golden']},
            {'actual_response':''}]})
        self.assertEqual(len(rows),3)
        self.assertEqual(len(rows[0]['actual_contexts'][0]),5000)
        self.assertEqual(rows[1]['actual_contexts'],[])

if __name__=='__main__': unittest.main()
