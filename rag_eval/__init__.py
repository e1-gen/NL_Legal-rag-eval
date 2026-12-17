"""RAG Evaluation Harness: Production evaluation, benchmarking, and CI regression framework."""

__version__ = "1.0.0"

from rag_eval.dataset.schema import EvalSample, load_dataset, save_dataset
from rag_eval.evaluators.deterministic import DeterministicEvaluator, EvalResult
from rag_eval.evaluators.llm_judge import JudgeScore, LLMJudgeAdapter
from rag_eval.metrics.generation import exact_match_score, token_f1_score
from rag_eval.metrics.retrieval import citation_hit_rate, ndcg_at_k, recall_at_k, reciprocal_rank
from rag_eval.runner.ablation import AblationRunner, MetricSummary, PipelineRunResult
from rag_eval.runner.gate import RegressionGate

__all__ = [
    "EvalSample",
    "load_dataset",
    "save_dataset",
    "recall_at_k",
    "reciprocal_rank",
    "ndcg_at_k",
    "citation_hit_rate",
    "exact_match_score",
    "token_f1_score",
    "DeterministicEvaluator",
    "EvalResult",
    "LLMJudgeAdapter",
    "JudgeScore",
    "AblationRunner",
    "MetricSummary",
    "PipelineRunResult",
    "RegressionGate",
]
