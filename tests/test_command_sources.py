import unittest

from ui.evidence import command_sources


class CommandSources(unittest.TestCase):
    def test_exact_only(self):
        sources = ["CONTENT: kubectl get jobs failed-job", "example\nkubectl get jobs"]
        self.assertEqual(command_sources("Use `kubectl get jobs`.", sources),
                         {"kubectl get jobs": [2]})
        self.assertFalse(command_sources("kubectl get jobs hello-job", sources))

    def test_preserves_ranks(self):
        self.assertEqual(command_sources("```bash\nminikube start\n```",
                                         ["minikube start", "other", "minikube start"]),
                         {"minikube start": [1, 3]})
