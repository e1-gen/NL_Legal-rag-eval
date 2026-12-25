"""Tests for generation and groundedness metrics."""

import unittest
from rag_eval.metrics.generation import (
    citation_precision_recall,
    exact_match_score,
    normalize_answer,
    token_f1_score,
    token_groundedness_ratio,
)


class TestGenerationMetrics(unittest.TestCase):
    def test_normalize_answer(self):
        self.assertEqual(normalize_answer("The Quick Brown Fox!"), "quick brown fox")

    def test_exact_match_score(self):
        self.assertEqual(exact_match_score("Paris", "paris"), 1.0)
        self.assertEqual(exact_match_score("Paris, France", "Paris"), 0.0)

    def test_token_f1_score(self):
        self.assertAlmostEqual(token_f1_score("Paris France", "Paris France"), 1.0)
        self.assertAlmostEqual(token_f1_score("Paris", "London"), 0.0)
        # 1 token shared out of 2 each -> F1 = 0.5
        self.assertAlmostEqual(token_f1_score("Paris France", "Paris Germany"), 0.5)

    def test_citation_precision_recall(self):
        prec, rec = citation_precision_recall(["doc1", "doc2"], ["doc1", "doc3"])
        self.assertAlmostEqual(prec, 0.5)
        self.assertAlmostEqual(rec, 0.5)

    def test_token_groundedness_ratio(self):
        answer = "Raft elects a leader using randomized timers."
        context = "Raft elects a leader using randomized timers and majority quorums."
        self.assertAlmostEqual(token_groundedness_ratio(answer, context), 1.0)

    def test_empty_answer_has_zero_groundedness(self):
        self.assertEqual(token_groundedness_ratio("", "Raft elects a leader."), 0.0)
        self.assertEqual(token_groundedness_ratio("a an the", "Raft elects a leader."), 0.0)


if __name__ == "__main__":
    unittest.main()
