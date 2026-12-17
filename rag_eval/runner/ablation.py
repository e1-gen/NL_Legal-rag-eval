"""Ablation and comparison runner across retrieval and generation pipelines."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable
from rag_eval.dataset.schema import EvalSample
from rag_eval.evaluators.deterministic import DeterministicEvaluator
from rag_eval.metrics.retrieval import (
    citation_hit_rate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval.synthetic.corpus import SYNTHETIC_CORPUS
from rag_eval.synthetic.in_memory_retriever import InMemoryRetriever


@dataclass
class MetricSummary:
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    citation_hit_rate_at_5: float
    exact_match: float
    token_f1: float
    groundedness: float
    mean_latency_ms: float
    total_queries: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineRunResult:
    pipeline_name: str
    metrics: MetricSummary
    per_query_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_name": self.pipeline_name,
            "metrics": self.metrics.to_dict(),
            "per_query_results": self.per_query_results,
        }


class AblationRunner:
    """Runs comparative benchmarking across retrieval and generation pipelines."""

    def __init__(self, retriever: InMemoryRetriever | None = None):
        self.retriever = retriever or InMemoryRetriever(SYNTHETIC_CORPUS)
        self.evaluator = DeterministicEvaluator()

    def run_pipeline(
        self,
        name: str,
        samples: list[EvalSample],
        retrieve_fn: Callable[[str, int], list[tuple[str, float]]],
        generate_fn: Callable[[str, list[str]], str] | None = None,
        top_k: int = 5,
    ) -> PipelineRunResult:
        recalls_1 = []
        recalls_3 = []
        recalls_5 = []
        mrrs = []
        ndcgs = []
        hit_rates = []
        ems = []
        f1s = []
        groundedness_scores = []
        latencies = []
        per_query = []

        doc_map = self.retriever.doc_map

        for s in samples:
            t0 = time.perf_counter()
            ranked_hits = retrieve_fn(s.query, top_k)
            retrieved_ids = [doc_id for doc_id, _ in ranked_hits]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            # Retrieval metrics
            r1 = recall_at_k(retrieved_ids, s.ground_truth_citations, k=1)
            r3 = recall_at_k(retrieved_ids, s.ground_truth_citations, k=3)
            r5 = recall_at_k(retrieved_ids, s.ground_truth_citations, k=5)
            rr = reciprocal_rank(retrieved_ids, s.ground_truth_citations)
            ndcg = ndcg_at_k(retrieved_ids, s.ground_truth_citations, k=5)
            chr5 = citation_hit_rate(retrieved_ids, s.ground_truth_citations, k=5)

            recalls_1.append(r1)
            recalls_3.append(r3)
            recalls_5.append(r5)
            mrrs.append(rr)
            ndcgs.append(ndcg)
            hit_rates.append(chr5)

            # Context extraction
            contexts = [doc_map[did].content for did in retrieved_ids if did in doc_map]

            # Generation simulation
            if generate_fn:
                pred_answer = generate_fn(s.query, contexts)
            else:
                # Default baseline synthesis: use primary sentence from top-1 hit
                top_ctx = contexts[0] if contexts else ""
                pred_answer = f"{top_ctx.split('.')[0]}. [doc:{retrieved_ids[0]}]" if retrieved_ids else ""

            eval_res = self.evaluator.evaluate_sample(
                query_id=s.query_id,
                predicted_answer=pred_answer,
                ground_truth_answers=s.ground_truth_answers,
                retrieved_doc_ids=retrieved_ids,
                retrieved_contexts=contexts,
                latency_sec=elapsed_ms / 1000.0,
            )

            ems.append(eval_res.exact_match)
            f1s.append(eval_res.token_f1)
            groundedness_scores.append(eval_res.groundedness)

            per_query.append({
                "query_id": s.query_id,
                "retrieved_ids": retrieved_ids,
                "recall@5": r5,
                "mrr": rr,
                "f1": eval_res.token_f1,
                "latency_ms": round(elapsed_ms, 2),
            })

        n = max(1, len(samples))
        summary = MetricSummary(
            recall_at_1=round(sum(recalls_1) / n, 4),
            recall_at_3=round(sum(recalls_3) / n, 4),
            recall_at_5=round(sum(recalls_5) / n, 4),
            mrr=round(sum(mrrs) / n, 4),
            ndcg_at_5=round(sum(ndcgs) / n, 4),
            citation_hit_rate_at_5=round(sum(hit_rates) / n, 4),
            exact_match=round(sum(ems) / n, 4),
            token_f1=round(sum(f1s) / n, 4),
            groundedness=round(sum(groundedness_scores) / n, 4),
            mean_latency_ms=round(sum(latencies) / n, 2),
            total_queries=len(samples),
        )

        return PipelineRunResult(pipeline_name=name, metrics=summary, per_query_results=per_query)

    def run_standard_ablation(self, samples: list[EvalSample], top_k: int = 5) -> dict[str, PipelineRunResult]:
        """Run standard ablation matrix: BM25, Dense, Hybrid, Rerank."""
        results = {}
        results["bm25"] = self.run_pipeline("BM25", samples, self.retriever.search_bm25, top_k=top_k)
        results["dense"] = self.run_pipeline("Dense", samples, self.retriever.search_dense, top_k=top_k)
        results["hybrid"] = self.run_pipeline("Hybrid (RRF)", samples, self.retriever.search_hybrid, top_k=top_k)
        results["rerank"] = self.run_pipeline("Hybrid + Rerank", samples, self.retriever.search_rerank, top_k=top_k)
        return results
