"""Information retrieval metrics."""
from __future__ import annotations

import math


def recall_at_k(retrieved_docs: list[str], relevant_docs: list[str], k: int) -> float:
    """Calculate Recall at k."""
    if not relevant_docs or k <= 0:
        return 0.0
    top_k = set(retrieved_docs[:k])
    rel_set = set(relevant_docs)
    hits = len(top_k.intersection(rel_set))
    return hits / len(rel_set)


def precision_at_k(retrieved_docs: list[str], relevant_docs: list[str], k: int) -> float:
    """Calculate Precision at k."""
    if k <= 0:
        return 0.0
    top_k = set(retrieved_docs[:k])
    rel_set = set(relevant_docs)
    hits = len(top_k.intersection(rel_set))
    return hits / k


def reciprocal_rank(retrieved_docs: list[str], relevant_docs: list[str]) -> float:
    """Calculate Reciprocal Rank (1/rank of first relevant doc)."""
    rel_set = set(relevant_docs)
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_docs: list[str], relevant_docs: list[str], k: int) -> float:
    """Calculate Normalized Discounted Cumulative Gain at k."""
    if not relevant_docs or k <= 0:
        return 0.0

    rel_set = set(relevant_docs)
    dcg = 0.0
    for i, doc in enumerate(retrieved_docs[:k]):
        if doc in rel_set:
            dcg += 1.0 / math.log2(i + 2)

    # Ideal DCG
    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def citation_hit_rate(retrieved_citations: list[str], expected_citations: list[str], k: int) -> float:
    """Return 1.0 if any expected citation appears in top-k retrieved citations, else 0.0."""
    if not expected_citations:
        return 1.0
    if k <= 0:
        return 0.0
    top_k = set(retrieved_citations[:k])
    for exp in expected_citations:
        if exp in top_k:
            return 1.0
    return 0.0
