import unittest
import requests
from fastapi import FastAPI
from community.runtime import start


class LocalWorkerTest(unittest.TestCase):
    def test_loopback(self):
        app = FastAPI()

        @app.get("/health")
        def health():
            return {"status": "ok"}

        url, server, worker = start(app, timeout=10)
        try:
            self.assertTrue(url.startswith("http://127.0.0.1:"))
            self.assertEqual(requests.get(url + "/health", timeout=3).json(), {"status": "ok"})
        finally:
            server.should_exit = True
            worker.join(4)
        self.assertFalse(worker.is_alive())
