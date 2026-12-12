import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from evals.saved_results import list_captures, load_capture, load_tables


class SavedResultsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.samples = [{"id": i, "domain": "test", "question": q}
                        for i, q in enumerate(["One", "Two"], 1)]

    def test_capture_identity_and_exclusion_of_pilots(self):
        capture = self.folder / "capture-abc.json"
        (self.folder / "capture-abc-precision-compact-12.json").touch()
        data = {"run_id": "abc", "capture_version": 2, "rag_samples": self.samples}
        capture.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(list_captures(self.folder), [capture])
        self.assertEqual(load_capture(capture), data)
        capture.write_text(json.dumps(dict(data, run_id="xyz")), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_capture(capture)

    def test_empty_incomplete_and_wrongly_ordered_results(self):
        self.assertEqual(load_tables(self.folder, self.samples), ({}, []))
        frame = pd.DataFrame({"question": ["One", "Two"], "faithfulness": [0, 1],
                              "status": ["ok", "error"], "error": ["", "failed"]})
        path = self.folder / "faithfulness.csv"
        frame.to_csv(path, index=False)
        tables, invalid = load_tables(self.folder, self.samples)
        self.assertFalse(invalid)
        scores = tables["faithfulness"]["faithfulness"]
        self.assertEqual(scores.count(), 1)
        self.assertEqual(scores.mean(), 0)
        for bad in (frame.iloc[:1], frame.iloc[::-1], frame.assign(faithfulness="inf")):
            bad.to_csv(path, index=False)
            self.assertEqual(load_tables(self.folder, self.samples), ({}, ["Faithfulness"]))
