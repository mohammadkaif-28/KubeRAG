import unittest
from unittest.mock import Mock, patch

from app.agents.nodes.responder import generate_node, resource_guidance


class ScopeTests(unittest.TestCase):
    def test_monitoring_uses_user_intent_even_if_planner_adds_logs(self):
        response = Mock()
        response.choices = [Mock(message=Mock(content="ok"))]
        with patch("app.agents.nodes.responder.gateway_completion", return_value=response) as llm:
            generate_node(dict(current_query="Job status logs", plan=[],
                               documents=["CronJob logs", "kubectl get jobs"],
                               messages=[dict(role="user", content="How do I monitor Kubernetes Jobs?")]))
        prompt = llm.call_args.kwargs["messages"][0]["content"]
        self.assertIn("Omit log commands", prompt)
        self.assertIn("exclude CronJob-specific", prompt)
        self.assertIn("kubectl get jobs", prompt)

    def test_general_pod_question(self):
        rule = resource_guidance("How does Kubernetes handle pod failures?", "Job restartPolicy")
        self.assertIn("only Job-managed Pods", rule)
        self.assertIn("narrower scenario", rule)

    def test_explicit_logs_and_comparisons(self):
        for q in ["Compare Jobs and CronJobs", "Monitor CronJob logs", "Deployment status and logs"]:
            rule = resource_guidance(q, "CronJobs create Jobs")
            self.assertNotIn("exclude CronJob-specific", rule)
            self.assertNotIn("Omit log commands", rule)

    def test_related_pods(self):
        rule = resource_guidance("Show Job pod logs", "CronJob and Job examples")
        self.assertIn("same Job", rule)
        self.assertNotIn("Omit log commands", rule)
