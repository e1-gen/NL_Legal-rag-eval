"""Tests for retrieval evaluation metrics."""

import unittest
from rag_eval.metrics.retrieval import (
    citation_hit_rate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_recall_at_k(self):
        retrieved = ["doc1", "doc2", "doc3", "doc4"]
        relevant = ["doc2", "doc4", "doc6"]
        # In top-2: only doc2 -> 1/3
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, k=2), 1.0 / 3.0)
        # In top-4: doc2 and doc4 -> 2/3
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, k=4), 2.0 / 3.0)

    def test_precision_at_k(self):
        retrieved = ["doc1", "doc2", "doc3", "doc4"]
        relevant = ["doc2", "doc4"]
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, k=2), 1.0 / 2.0)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, k=4), 2.0 / 4.0)

    def test_reciprocal_rank(self):
        self.assertAlmostEqual(reciprocal_rank(["a", "b", "c"], ["a"]), 1.0)
        self.assertAlmostEqual(reciprocal_rank(["x", "a", "c"], ["a"]), 0.5)
        self.assertAlmostEqual(reciprocal_rank(["x", "y", "a"], ["a"]), 1.0 / 3.0)
        self.assertAlmostEqual(reciprocal_rank(["x", "y", "z"], ["a"]), 0.0)

    def test_ndcg_at_k(self):
        # Perfect retrieval
        self.assertAlmostEqual(ndcg_at_k(["d1", "d2"], ["d1", "d2"], k=2), 1.0)
        # Empty relevant
        self.assertAlmostEqual(ndcg_at_k(["d1"], [], k=2), 0.0)

    def test_citation_hit_rate(self):
        self.assertEqual(citation_hit_rate(["d1", "d2"], ["d2"], k=2), 1.0)
        self.assertEqual(citation_hit_rate(["d1", "d3"], ["d2"], k=2), 0.0)

    def test_citation_hit_rate_with_non_positive_k_is_zero(self):
        self.assertEqual(citation_hit_rate(["d1", "d2"], ["d2"], k=0), 0.0)
        self.assertEqual(citation_hit_rate(["d1", "d2"], ["d2"], k=-1), 0.0)


if __name__ == "__main__":
    unittest.main()
