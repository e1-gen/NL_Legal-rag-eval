"""Markdown and JSON report formatting for evaluation results."""
from __future__ import annotations

from typing import Any
from rag_eval.runner.ablation import MetricSummary, PipelineRunResult


def generate_ablation_markdown_table(results: dict[str, PipelineRunResult]) -> str:
    """Generate Markdown comparison table across multiple ablation pipelines."""
    headers = [
        "Pipeline",
        "Recall@1",
        "Recall@5",
        "MRR",
        "NDCG@5",
        "Citation Hit@5",
        "Token F1",
        "Groundedness",
        "Latency (ms)",
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for name, res in results.items():
        m = res.metrics
        row = [
            res.pipeline_name,
            f"{m.recall_at_1:.3f}",
            f"{m.recall_at_5:.3f}",
            f"{m.mrr:.3f}",
            f"{m.ndcg_at_5:.3f}",
            f"{m.citation_hit_rate_at_5:.3f}",
            f"{m.token_f1:.3f}",
            f"{m.groundedness:.3f}",
            f"{m.mean_latency_ms:.1f}",
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _format_diff_row(label: str, key: str, b_val: float, c_val: float) -> str:
    delta = c_val - b_val
    pct_str = f"{(delta / b_val) * 100.0:+.1f}%" if b_val > 0.0 else "N/A"
    fmt = ".1f" if "latency" in key else ".4f"
    delta_str = f"{'+' if delta > 0 else ''}{delta:{fmt}}"

    is_latency = "latency" in key
    if abs(delta) < 1e-4:
        emoji = "⚪"
    elif (delta < 0) if is_latency else (delta > 0):
        emoji = "🟢"
    else:
        emoji = "🔴"

    return f"| {label} | {b_val:{fmt}} | {c_val:{fmt}} | {delta_str} | {emoji} {pct_str} |"


def generate_diff_markdown(
    baseline_name: str,
    baseline_metrics: MetricSummary | dict[str, Any],
    candidate_name: str,
    candidate_metrics: MetricSummary | dict[str, Any],
) -> str:
    """Generate Markdown diff comparison with explicit Deltas between two runs."""
    base_dict = baseline_metrics if isinstance(baseline_metrics, dict) else baseline_metrics.to_dict()
    cand_dict = candidate_metrics if isinstance(candidate_metrics, dict) else candidate_metrics.to_dict()

    metrics_to_show = [
        ("Recall@1", "recall_at_1"),
        ("Recall@5", "recall_at_5"),
        ("MRR", "mrr"),
        ("NDCG@5", "ndcg_at_5"),
        ("Citation Hit@5", "citation_hit_rate_at_5"),
        ("Exact Match", "exact_match"),
        ("Token F1", "token_f1"),
        ("Groundedness", "groundedness"),
        ("Latency (ms)", "mean_latency_ms"),
    ]

    lines = [
        f"### RAG Evaluation Diff: {candidate_name} vs {baseline_name}",
        "",
        "| Metric | Baseline | Candidate | Delta | Change |",
        "| --- | --- | --- | --- | --- |",
    ]

    for label, key in metrics_to_show:
        b_val = float(base_dict.get(key, 0.0))
        c_val = float(cand_dict.get(key, 0.0))
        lines.append(_format_diff_row(label, key, b_val, c_val))

    return "\n".join(lines)

    return "\n".join(lines)
