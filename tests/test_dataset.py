"""Tests for dataset schema and IO."""

import tempfile
import unittest
from pathlib import Path
from rag_eval.dataset.schema import EvalSample, load_dataset, save_dataset


class TestDatasetSchema(unittest.TestCase):
    def test_sample_serialization(self):
        sample = EvalSample(
            query_id="q01",
            query="What is Raft?",
            category="consensus",
            ground_truth_answers=["Raft is a distributed consensus algorithm."],
            ground_truth_citations=["doc_raft_01"],
            metadata={"difficulty": "easy"},
        )
        d = sample.to_dict()
        parsed = EvalSample.from_dict(d)
        self.assertEqual(parsed.query_id, "q01")
        self.assertEqual(parsed.category, "consensus")
        self.assertEqual(parsed.ground_truth_citations, ["doc_raft_01"])

    def test_save_and_load(self):
        samples = [
            EvalSample("1", "Query 1", "cat1", ["Answer 1"], ["doc1"]),
            EvalSample("2", "Query 2", "cat2", ["Answer 2"], ["doc2"]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.jsonl"
            save_dataset(samples, p)
            loaded = load_dataset(p)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].query_id, "1")
            self.assertEqual(loaded[1].query_id, "2")


if __name__ == "__main__":
    unittest.main()
