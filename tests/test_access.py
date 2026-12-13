import os
import unittest
from unittest.mock import patch, Mock
from fastapi import HTTPException
from app.access import Access


class Limits(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, KUBERAG_ENV="production", KUBERAG_API_KEY="a"*32):
            self.access = Access()
        self.clear = Mock()

    def send(self, name):
        self.access.begin(name, self.clear)
        self.access.active.remove(name)

    def test_missing_secret(self):
        with patch.dict(os.environ, KUBERAG_ENV="production", KUBERAG_API_KEY=""):
            with self.assertRaises(RuntimeError):
                Access()

    def test_windows(self):
        with patch("app.access.monotonic", return_value=0) as clock:
            for minute in range(10):
                clock.return_value = minute * 60
                for i in range(10):
                    self.send(str(i))
                with self.assertRaises(HTTPException) as err:
                    self.send("another")
                self.assertEqual(err.exception.status_code, 429)
            clock.return_value = 700
            with self.assertRaises(HTTPException):
                self.send("another")
            clock.return_value = 86400
            self.send("another")
            self.clear.assert_any_call("0")

    def test_active(self):
        self.access.begin("first", self.clear)
        with self.assertRaises(HTTPException):
            self.access.begin("first", self.clear)
        self.access.begin("second", self.clear)
        with self.assertRaises(HTTPException):
            self.access.begin("third", self.clear)

    def test_memory(self):
        self.access.key = ""
        for _ in range(13):
            self.send("thread")
        self.clear.assert_called_once_with("thread")
        for i in range(32):
            self.send(str(i))
        self.assertEqual(len(self.access.sessions), 32)
        self.assertNotIn("thread", self.access.sessions)
