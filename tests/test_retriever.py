"""Tests for in-memory BM25, Dense, Hybrid and Rerank retrievers."""

import unittest
from rag_eval.synthetic.corpus import SYNTHETIC_CORPUS
from rag_eval.synthetic.in_memory_retriever import InMemoryRetriever


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.retriever = InMemoryRetriever(SYNTHETIC_CORPUS)

    def test_bm25_search(self):
        hits = self.retriever.search_bm25("Raft randomized election timers", top_k=3)
        self.assertGreater(len(hits), 0)
        top_doc_id = hits[0][0]
        self.assertEqual(top_doc_id, "doc_raft_01")

    def test_dense_search(self):
        hits = self.retriever.search_dense("HNSW approximate nearest neighbor search", top_k=3)
        self.assertGreater(len(hits), 0)
        self.assertEqual(hits[0][0], "doc_hnsw_03")

    def test_hybrid_search(self):
        hits = self.retriever.search_hybrid("circuit breaker pattern", top_k=3)
        self.assertGreater(len(hits), 0)
        self.assertEqual(hits[0][0], "doc_breaker_08")

    def test_rerank_search(self):
        hits = self.retriever.search_rerank("token bucket rate limiting HTTP 429", top_k=3)
        self.assertGreater(len(hits), 0)
        self.assertEqual(hits[0][0], "doc_rate_10")


if __name__ == "__main__":
    unittest.main()


class TestRetrieverEdgeCases(unittest.TestCase):
    def test_negative_top_k_and_empty_query_return_no_hits(self):
        retriever = InMemoryRetriever(SYNTHETIC_CORPUS)
        self.assertEqual(retriever.search_bm25("Raft", top_k=-1), [])
        self.assertEqual(retriever.search_dense("Raft", top_k=-1), [])
        self.assertEqual(retriever.search_hybrid("Raft", top_k=-1), [])
        self.assertEqual(retriever.search_rerank("Raft", top_k=-1), [])
        self.assertEqual(retriever.search_dense("", top_k=3), [])
        self.assertEqual(retriever.search_hybrid("", top_k=3), [])
