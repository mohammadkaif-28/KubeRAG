import unittest
from unittest.mock import Mock, patch
from app.agents.nodes import planner


class PlannerRoutingTests(unittest.TestCase):
    def route(self, question, history=None):
        state = {"messages": (history or []) + [{"role": "user", "content": question}]}
        with patch.object(planner, "llm", Mock(invoke=Mock(return_value=Mock(content="CONVERSATIONAL")))):
            return planner.planner_node(state)

    def test_repeated_technical_question_still_searches(self):
        result = self.route("what is scaling", [
            {"role": "user", "content": "what is scaling"},
            {"role": "assistant", "content": "Unverified prior answer"},
        ])
        self.assertNotEqual(result["current_query"], "CONVERSATIONAL")
        self.assertNotIn("Unverified", result["current_query"])

    def test_followup_keeps_previous_user_topic(self):
        result = self.route("how does it work?", [{"role": "user", "content": "Kubernetes HPA"}])
        self.assertIn("Kubernetes HPA", result["current_query"])

    def test_greeting_and_personal_memory_remain_conversational(self):
        for question in ("hello", "what is my name"):
            self.assertEqual(self.route(question)["current_query"], "CONVERSATIONAL")
