"""Retrieval must preserve diverse evidence and rank long-document tails."""
import unittest
from unittest.mock import Mock, patch
from app.services.retrieval import ranking_service

class WindowRankingTests(unittest.TestCase):
    def test_cpu_session_keeps_original_model(self):
        with patch.object(ranking_service, "_ranker", None), patch.object(
            ranking_service, "Ranker"
        ) as ranker, patch.object(ranking_service.ort, "InferenceSession") as session:
            ranker.return_value.model_dir.glob.return_value = ["tiny.onnx"]
            result = ranking_service._get_ranker()
            self.assertIs(result.session, session.return_value)
            self.assertEqual(session.call_args.args[0], "tiny.onnx")
            self.assertFalse(session.call_args.kwargs["sess_options"].enable_cpu_mem_arena)
            self.assertIs(result, ranking_service._get_ranker())
            ranker.assert_called_once()

    def test_default_session_survives_tuning_failure(self):
        candidate = Mock()
        original = candidate.session
        candidate.model_dir.glob.return_value = []
        with patch.object(ranking_service, "_ranker", None), patch.object(
            ranking_service, "Ranker", return_value=candidate
        ):
            self.assertIs(ranking_service._get_ranker().session, original)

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

    def test_multiple_fields_rank_together_without_changing_ties(self):
        docs = ["irrelevant", "replicas: 1", "replicas: 2\nstrategy: RollingUpdate",
                "strategy: Recreate\nreplicas: 3"]
        rank = ranking_service.prioritize_field_evidence
        self.assertEqual(rank("What are replicas and strategy fields?", docs),
                         [docs[2], docs[3], docs[1], docs[0]])
        self.assertEqual(rank("What are deployment fields?", docs), docs)
        self.assertEqual(rank("replicas and strategy in my-api manifest", docs), docs)

    def test_explained_field_then_examples_before_incidental_mentions(self):
        docs = ["general introduction", "    imagePullPolicy: Always",
                "Image Pull Policy options\nAlways: pull every time"]
        rank = ranking_service.prioritize_field_evidence
        for query in ("valid image pull policy values", "imagePullPolicy options"):
            self.assertEqual(rank(query, docs), [docs[2], docs[1], docs[0]])
        self.assertEqual(rank("How to pull an image?", docs), docs)

    def test_status_prefers_commands_for_requested_resource(self):
        docs = ["kubectl get jobs", "kubectl get nodes", "kubectl describe node mynode"]
        rank = ranking_service.prioritize_field_evidence
        self.assertEqual(rank("kubectl command to check node status", docs),
                         [docs[1], docs[2], docs[0]])
        self.assertEqual(rank("kubectl node labels", docs), docs)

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
