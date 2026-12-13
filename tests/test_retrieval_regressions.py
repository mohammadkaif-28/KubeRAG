"""No paid API calls: real local Qdrant plus mocked unavailable services."""
import os
import unittest
from contextlib import closing
from unittest.mock import Mock, patch

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["LOGFIRE_SEND_TO_LOGFIRE"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

from qdrant_client import QdrantClient, models
from app.config import settings
from app.services.retrieval import qdrant_service, embedding
from app.services.retrieval.qdrant_connection import connection_options
from app.services.retrieval.errors import RetrievalUnavailableError
from app.agents.nodes.responder import generate_node, answer_guidance


class ConnectionTests(unittest.TestCase):
    def test_cloud_uses_https_port(self):
        with patch.object(settings, "QDRANT_URL", "https://example.cloud.qdrant.io"):
            options = connection_options()
        self.assertEqual(options["port"], 443)
        with closing(QdrantClient(**options, check_compatibility=False)) as client:
            self.assertEqual(client._client.rest_uri, "https://example.cloud.qdrant.io:443")

    def test_explicit_and_local_ports_are_preserved(self):
        for url, expected in [("https://example.cloud.qdrant.io:6333", 6333),
                              ("http://localhost:6335", 6335), ("http://localhost", 6333)]:
            with self.subTest(url=url), patch.object(settings, "QDRANT_URL", url):
                self.assertEqual(connection_options()["port"], expected)


class RetrievalTests(unittest.TestCase):
    def test_local_qdrant_returns_only_usable_payloads(self):
        vector = [1.0] + [0.0] * 3071
        with closing(QdrantClient(":memory:")) as client:
            client.create_collection(settings.QDRANT_COLLECTION,
                                     vectors_config=models.VectorParams(size=3072, distance=models.Distance.COSINE))
            client.upsert(settings.QDRANT_COLLECTION, points=[
                models.PointStruct(id=1, vector=vector, payload={"text": "Pods run containers.", "source": "guide.txt"}),
                models.PointStruct(id=2, vector=vector, payload={"text": "   "}),
            ])
            with patch.object(qdrant_service, "get_qdrant_client", return_value=client), \
                 patch.object(qdrant_service, "embed_query", return_value=vector):
                results = qdrant_service.search_enterprise_knowledge("pods")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "guide.txt")
        self.assertEqual(results[0]["content"], "Pods run containers.")

    def test_timeout_is_not_an_empty_search(self):
        client = Mock()
        client.query_points.side_effect = TimeoutError("simulated timeout")
        with patch.object(qdrant_service, "get_qdrant_client", return_value=client), \
             patch.object(qdrant_service, "embed_query", return_value=[0.0] * 3072):
            with self.assertRaises(RetrievalUnavailableError):
                qdrant_service.search_enterprise_knowledge("pods")

    def test_wrong_embedding_dimension_never_reaches_qdrant(self):
        with patch.object(qdrant_service, "get_qdrant_client") as client, \
             patch.object(qdrant_service, "embed_query", return_value=[0.0] * 768):
            with self.assertRaises(RetrievalUnavailableError):
                qdrant_service.search_enterprise_knowledge("pods")
            client.assert_not_called()

    @patch.object(settings, "GEMINI_API_KEY", "dummy")
    def test_embedding_failure_does_not_switch_models(self):
        with patch.object(embedding.requests, "post", side_effect=RuntimeError("offline")) as post:
            with self.assertRaises(RuntimeError):
                embedding.embed_query("pods")
            post.assert_called_once()

    @patch.object(settings, "GEMINI_API_KEY", "dummy")
    def test_embedding_endpoint_and_shape(self):
        with patch.object(embedding.requests, "post") as post:
            post.return_value.json.return_value = {"embedding": {"values": [0.1] * 3072}}
            self.assertEqual(len(embedding.embed_query("pods")), 3072)
            self.assertTrue(post.call_args.args[0].endswith("/v1beta/models/gemini-embedding-2:embedContent"))
            self.assertNotIn("taskType", post.call_args.kwargs["json"])
            self.assertEqual(post.call_count, 1)
            post.return_value.json.return_value = {"embedding": {"values": [0.1]}}
            with self.assertRaises(ValueError):
                embedding.embed_query("pods")

    @patch.object(settings, "GEMINI_API_KEY", "dummy")
    def test_document_vectors_are_separate(self):
        with patch.object(embedding.requests, "post") as post:
            post.return_value.json.return_value = {"embeddings": [{"values": [x] * 3072} for x in (1, 2)]}
            self.assertEqual([v[0] for v in embedding.embed_texts(["a", "b"])], [1, 2])
            self.assertTrue(post.call_args.args[0].endswith(":batchEmbedContents"))
            self.assertEqual(len(post.call_args.kwargs["json"]["requests"]), 2)


class GroundingTests(unittest.TestCase):
    def test_verification_and_lookup_require_different_evidence(self):
        self.assertIn("success indicator", answer_guidance("How do I verify a rollout?"))
        self.assertIn("key fields", answer_guidance("Which CLI command retrieves details?"))
        self.assertEqual(answer_guidance("Just the CLI command for details"), "")

    def test_guidance_only_for_matching_tasks(self):
        for q in ["How do I start a cluster?", "What is an API gateway?",
                  "Just the supported values", "Show only the kubectl status command"]:
            self.assertEqual(answer_guidance(q), "")
        self.assertIn("group and version", answer_guidance("Which API group owns this object?"))
        self.assertIn("log commands only on explicit request", answer_guidance("Which CLI command shows task progress?"))

    def test_options_explained_after_evidence(self):
        response = Mock()
        response.choices = [Mock(message=Mock(content="Grounded answer"))]
        q = "What are the supported image pull policies?"
        with patch("app.agents.nodes.responder.gateway_completion", return_value=response) as llm:
            generate_node({"current_query": "imagePullPolicy", "documents": ["policy evidence"],
                           "plan": [], "messages": [{"role": "user", "content": q}]})
        prompt = llm.call_args.kwargs["messages"][0]["content"]
        self.assertIn("policy evidence", prompt)
        self.assertGreater(prompt.index("one bullet per supported option"), prompt.index(q))
        self.assertNotIn("OnFailure", prompt)

    def test_empty_context_skips_llm(self):
        with patch("app.agents.nodes.responder.gateway_completion") as llm:
            result = generate_node({"current_query": "pods", "documents": [], "plan": []})
        llm.assert_not_called()
        self.assertEqual(result["status"], "no_context")

    def test_long_first_chunk_is_included_in_prompt(self):
        response = Mock()
        response.choices = [Mock(message=Mock(content="Grounded answer"))]
        with patch("app.agents.nodes.responder.gateway_completion", return_value=response) as llm:
            result = generate_node({"current_query": "pods", "documents": ["evidence " * 5000],
                                    "plan": [], "messages": [{"role": "user", "content": "pods?"}]})
        self.assertIn("evidence", llm.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(result["final_answer"], "Grounded answer")
