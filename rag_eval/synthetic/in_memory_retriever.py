"""In-memory multi-strategy retriever (BM25, Dense, Hybrid, Rerank) with zero dependencies."""
from __future__ import annotations

import math
import re
from collections import Counter
from rag_eval.synthetic.corpus import SYNTHETIC_CORPUS, CorpusDocument


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z0-9_\-]+\b", text.lower())


class InMemoryRetriever:
    """Multi-stage retriever supporting BM25, Dense, Hybrid RRF, and Lexical Rerank."""

    def __init__(self, corpus: list[CorpusDocument] | None = None):
        self.corpus = corpus or SYNTHETIC_CORPUS
        self.doc_map = {d.doc_id: d for d in self.corpus}
        self.n_docs = len(self.corpus)

        # Precompute BM25 indices
        self.doc_lengths: dict[str, int] = {}
        self.doc_freqs: Counter[str] = Counter()
        self.doc_term_counts: dict[str, Counter[str]] = {}

        total_len = 0
        for doc in self.corpus:
            tokens = _tokenize(doc.title + " " + doc.content)
            self.doc_lengths[doc.doc_id] = len(tokens)
            total_len += len(tokens)
            counts = Counter(tokens)
            self.doc_term_counts[doc.doc_id] = counts
            for term in counts:
                self.doc_freqs[term] += 1

        self.avg_doc_len = total_len / max(1, self.n_docs)

    def search_bm25(self, query: str, top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[tuple[str, float]]:
        """Okapi BM25 scoring."""
        if top_k <= 0:
            return []
        query_terms = _tokenize(query)
        scores: dict[str, float] = {}

        for term in query_terms:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            # Lucene / Robertson IDF
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

            for doc_id, counts in self.doc_term_counts.items():
                tf = counts.get(term, 0)
                if tf > 0:
                    doc_len = self.doc_lengths[doc_id]
                    denom = tf + k1 * (1.0 - b + b * (doc_len / self.avg_doc_len))
                    score_gain = idf * (tf * (k1 + 1.0)) / denom
                    scores[doc_id] = scores.get(doc_id, 0.0) + score_gain

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def search_dense(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Simulated dense cosine similarity using TF-IDF vector embeddings."""
        if top_k <= 0:
            return []
        query_tokens = _tokenize(query)
        q_counter = Counter(query_tokens)
        q_norm = math.sqrt(sum(cnt * cnt for cnt in q_counter.values()))
        if q_norm == 0.0:
            return []

        scores: dict[str, float] = {}
        for doc_id, counts in self.doc_term_counts.items():
            dot = sum(q_counter[t] * counts.get(t, 0) for t in q_counter)
            d_norm = math.sqrt(sum(c * c for c in counts.values()))
            if d_norm > 0:
                scores[doc_id] = dot / (q_norm * d_norm)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def search_hybrid(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[tuple[str, float]]:
        """Reciprocal Rank Fusion of BM25 and Dense retrieval."""
        if top_k <= 0:
            return []
        bm25_hits = self.search_bm25(query, top_k=top_k * 2)
        dense_hits = self.search_dense(query, top_k=top_k * 2)

        rrf_scores: dict[str, float] = {}

        for rank, (doc_id, _) in enumerate(bm25_hits, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (doc_id, _) in enumerate(dense_hits, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def search_rerank(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Hybrid search followed by lexical proximity re-ranking."""
        if top_k <= 0:
            return []
        candidates = self.search_hybrid(query, top_k=top_k * 2)
        q_tokens = set(_tokenize(query))

        reranked: list[tuple[str, float]] = []
        for doc_id, hybrid_score in candidates:
            doc = self.doc_map[doc_id]
            doc_tokens = _tokenize(doc.title + " " + doc.content)
            # Match density bonus
            title_hits = sum(1 for t in _tokenize(doc.title) if t in q_tokens)
            content_hits = sum(1 for t in doc_tokens if t in q_tokens)
            score = hybrid_score + (title_hits * 0.15) + (content_hits * 0.02)
            reranked.append((doc_id, score))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[:top_k]
