"""Ablation runner, CI regression gates, and report generation."""
from rag_eval.runner.ablation import (
    AblationRunner,
    MetricSummary,
    PipelineRunResult,
)
from rag_eval.runner.gate import (
    GateCheckResult,
    RegressionGate,
    parse_thresholds,
)
from rag_eval.runner.report import (
    generate_ablation_markdown_table,
    generate_diff_markdown,
)

__all__ = [
    "AblationRunner",
    "MetricSummary",
    "PipelineRunResult",
    "RegressionGate",
    "GateCheckResult",
    "parse_thresholds",
    "generate_ablation_markdown_table",
    "generate_diff_markdown",
]
