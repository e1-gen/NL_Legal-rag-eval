"""CI Regression Gate for RAG pipelines."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from rag_eval.runner.ablation import MetricSummary


@dataclass
class GateCheckResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    checked_metrics: dict[str, float] = field(default_factory=dict)


def parse_thresholds(threshold_str: str) -> list[tuple[str, str, float]]:
    """Parse comma-separated thresholds like 'recall@5>=0.80,mrr>=0.70'.

    Returns list of (metric_key, operator, threshold_value).
    """
    rules = []
    for item in threshold_str.split(","):
        item = item.strip()
        if not item:
            continue
        m = re.match(r"^([a-zA-Z0-9_@]+)\s*(>=|<=|>|<|==)\s*([0-9\.]+)$", item)
        if not m:
            raise ValueError(f"Invalid threshold format: '{item}'. Expected format like 'recall@5>=0.80'")
        key, op, val = m.groups()
        rules.append((key.lower(), op, float(val)))
    return rules


def _eval_op(val: float, op: str, target: float) -> bool:
    if op == ">=":
        return val >= target
    if op == "<=":
        return val <= target
    if op == ">":
        return val > target
    if op == "<":
        return val < target
    return abs(val - target) < 1e-6


class RegressionGate:
    """Evaluates pipeline metrics against fixed thresholds or baseline regression limits."""

    @staticmethod
    def _get_metric_val(metrics: MetricSummary | dict[str, Any], key: str) -> float | None:
        key_norm = key.lower().replace("@", "_at_").replace("-", "_")
        d = metrics if isinstance(metrics, dict) else metrics.to_dict()
        for k, v in d.items():
            if k.lower() == key_norm or k.lower() == key.lower():
                return float(v)
        return None

    def check_thresholds(
        self,
        metrics: MetricSummary | dict[str, Any],
        threshold_rules: list[tuple[str, str, float]],
    ) -> GateCheckResult:
        failures = []
        checked = {}

        for key, op, target in threshold_rules:
            val = self._get_metric_val(metrics, key)
            if val is None:
                failures.append(f"Metric '{key}' not found in results")
                continue

            checked[key] = val
            if not _eval_op(val, op, target):
                failures.append(f"{key}: {val:.4f} failed rule '{op} {target:.4f}'")

        return GateCheckResult(passed=len(failures) == 0, failures=failures, checked_metrics=checked)

    def check_regression(
        self,
        candidate_metrics: MetricSummary | dict[str, Any],
        baseline_metrics: MetricSummary | dict[str, Any],
        max_regression_pct: float = 5.0,
        keys_to_check: tuple[str, ...] = ("recall_at_5", "mrr", "ndcg_at_5", "token_f1"),
    ) -> GateCheckResult:
        """Ensure candidate metrics do not degrade beyond max_regression_pct vs baseline."""
        failures = []
        checked = {}

        for key in keys_to_check:
            cand_val = self._get_metric_val(candidate_metrics, key)
            base_val = self._get_metric_val(baseline_metrics, key)
            if cand_val is None or base_val is None:
                continue

            checked[key] = cand_val
            # If baseline is > 0, calculate drop percentage
            if base_val > 0.0:
                drop_pct = ((base_val - cand_val) / base_val) * 100.0
                if drop_pct > max_regression_pct:
                    failures.append(
                        f"{key} regressed by {drop_pct:.1f}% (baseline: {base_val:.4f}, candidate: {cand_val:.4f}, max allowed: {max_regression_pct}%)"
                    )

        return GateCheckResult(passed=len(failures) == 0, failures=failures, checked_metrics=checked)
