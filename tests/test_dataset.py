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

    def test_from_dict_rejects_malformed_fields(self):
        with self.assertRaises(ValueError):
            EvalSample.from_dict(["not", "an", "object"])
        with self.assertRaises(ValueError):
            EvalSample.from_dict({"query_id": "q1"})
        with self.assertRaises(ValueError):
            EvalSample.from_dict({"query_id": "q1", "query": "q", "ground_truth_answers": "abc"})
        with self.assertRaises(ValueError):
            EvalSample.from_dict({"query_id": "q1", "query": "q", "metadata": "not-an-object"})

    def test_save_dataset_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "dataset.jsonl"
            save_dataset([EvalSample("1", "Q", "c", [], [])], path)
            self.assertEqual(len(load_dataset(path)), 1)


if __name__ == "__main__":
    unittest.main()
