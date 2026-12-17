"""Deterministic rule-based evaluator for RAG outputs."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from rag_eval.metrics.generation import (
    exact_match_score,
    token_f1_score,
    token_groundedness_ratio,
)


@dataclass
class EvalResult:
    query_id: str
    exact_match: float
    token_f1: float
    groundedness: float
    valid_citations: bool
    cited_doc_ids: list[str] = field(default_factory=list)
    latency_sec: float = 0.0


class DeterministicEvaluator:
    """Evaluates answers using deterministic lexical and citation rules."""

    CITATION_REGEX = re.compile(r"\[(?:doc|chunk|docid|citation)[:\s]*([a-zA-Z0-9_\-\.]+)\]", re.IGNORECASE)

    def extract_citations(self, text: str) -> list[str]:
        """Extract document citation tags like [doc:intro_chunk1] from text."""
        return self.CITATION_REGEX.findall(text)

    def evaluate_sample(
        self,
        query_id: str,
        predicted_answer: str,
        ground_truth_answers: list[str],
        retrieved_doc_ids: list[str],
        retrieved_contexts: list[str],
        latency_sec: float = 0.0,
    ) -> EvalResult:
        # Best EM and F1 across acceptable ground truth answers
        best_em = 0.0
        best_f1 = 0.0
        for gt in ground_truth_answers:
            em = exact_match_score(predicted_answer, gt)
            f1 = token_f1_score(predicted_answer, gt)
            if em > best_em:
                best_em = em
            if f1 > best_f1:
                best_f1 = f1

        combined_context = " ".join(retrieved_contexts)
        groundedness = token_groundedness_ratio(predicted_answer, combined_context)

        # Citations check
        cited = self.extract_citations(predicted_answer)
        retrieved_set = set(retrieved_doc_ids)
        # Valid if every cited document was actually retrieved in context
        valid_citations = True
        if cited:
            valid_citations = all(c in retrieved_set for c in cited)

        return EvalResult(
            query_id=query_id,
            exact_match=best_em,
            token_f1=best_f1,
            groundedness=groundedness,
            valid_citations=valid_citations,
            cited_doc_ids=cited,
            latency_sec=latency_sec,
        )
