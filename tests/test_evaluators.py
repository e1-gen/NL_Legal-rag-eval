"""Tests for deterministic and LLM-as-a-judge evaluators."""

import unittest
from rag_eval.evaluators.deterministic import DeterministicEvaluator
from rag_eval.evaluators.llm_judge import LLMJudgeAdapter


class TestEvaluators(unittest.TestCase):
    def test_deterministic_evaluator(self):
        evaluator = DeterministicEvaluator()
        ans = "The leader is elected via quorum [doc:doc_raft_01]."
        res = evaluator.evaluate_sample(
            query_id="q1",
            predicted_answer=ans,
            ground_truth_answers=["The leader is elected via quorum."],
            retrieved_doc_ids=["doc_raft_01", "doc_paxos_02"],
            retrieved_contexts=["Raft leader is elected via majority quorum."],
        )
        self.assertGreater(res.exact_match, 0.0)
        self.assertGreater(res.token_f1, 0.7)
        self.assertTrue(res.valid_citations)
        self.assertEqual(res.cited_doc_ids, ["doc_raft_01"])

    def test_invalid_citation_detection(self):
        evaluator = DeterministicEvaluator()
        ans = "Fake claim [doc:hallucinated_doc]."
        res = evaluator.evaluate_sample(
            query_id="q2",
            predicted_answer=ans,
            ground_truth_answers=["Real claim."],
            retrieved_doc_ids=["doc_real_01"],
            retrieved_contexts=["Real claim context."],
        )
        self.assertFalse(res.valid_citations)

    def test_mock_llm_judge(self):
        judge = LLMJudgeAdapter(mock_mode=True)
        score = judge.judge_answer(
            query="What is HNSW?",
            answer="HNSW is a graph-based vector search algorithm.",
            contexts=["HNSW is a graph-based approximate nearest neighbor search algorithm."],
        )
        self.assertGreaterEqual(score.faithfulness, 4.0)
        self.assertGreaterEqual(score.relevance, 4.0)
        self.assertGreater(score.tokens_used, 0)


if __name__ == "__main__":
    unittest.main()
