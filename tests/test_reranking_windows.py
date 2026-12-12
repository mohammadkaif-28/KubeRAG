"""Retrieval must preserve diverse evidence and rank long-document tails."""
import unittest
from unittest.mock import patch
from app.services.retrieval import ranking_service

class WindowRankingTests(unittest.TestCase):
    def test_prioritize_assignment_in_named_manifest_without_losing_support(self):
        docs = ["View status for media-worker with kubectl",
                "name: media-worker-old\n  replicas: 9",
                "name: media-worker\nspec:\n  replicas: 2",
                "Example spec:\n  replicas: 3  # number of instances"]
        order = ranking_service.prioritize_manifest_fields(
            "What is the replicas field in the media-worker manifest?", docs)
        self.assertEqual(order[0], docs[2])
        self.assertEqual(order[1], docs[3])
        self.assertCountEqual(order, docs)
        for query in ["Show media-worker logs", "replicas field for missing-worker manifest"]:
            self.assertEqual(ranking_service.prioritize_manifest_fields(query, docs), docs)

    def test_tail_evidence_can_select_whole_original_document(self):
        long_doc='unrelated introduction '*90 + 'parallelism: 2'
        other='A general Kubernetes introduction'
        class Ranker:
            def rerank(self, request):
                return sorted([{'id':p['id'],'score':1.0 if 'parallelism: 2' in p['text'] else 0.0} for p in request.passages], key=lambda r:r['score'],reverse=True)
        with patch.object(ranking_service,'_get_ranker',return_value=Ranker()):
            result=ranking_service.rerank_documents('parallelism',[other,long_doc],top_n=2)
        self.assertEqual(result[0],long_doc)
        self.assertEqual(len(result),2)

if __name__=='__main__': unittest.main()
