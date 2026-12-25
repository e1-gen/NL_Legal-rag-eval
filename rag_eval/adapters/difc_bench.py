"""DIFC benchmark config and reference-free evaluation for `questions_phase2.json`.

Why reference-free: the competition benchmark carries `id`, `question`, `answer_type` and no gold answers,
so this layer measures what is knowable without a labelled answer key — abstention/refusal behaviour, grounding
of the answer in the returned quotes (hallucination proxy), citation coverage/validity against retrieved pages,
answer-type shape and latency. It reuses `token_groundedness_ratio` from the harness and the `EvalSample`
schema, so the benchmark file stays the source of truth and the DIFC API stays behind the connector seam.
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_eval.adapters.difc import DEFAULT_BASE_URL, DifcAPIError, DifcAnswer
from rag_eval.dataset.schema import EvalSample
from rag_eval.metrics.generation import token_groundedness_ratio

REFUSAL_PHRASES = (
    "could not find",
    "couldn't find",
    "cannot find",
    "can't find",
    "unable to find",
    "could not locate",
    "not found in the legal database",
    "no relevant information",
    "no information available",
    "failed to generate answer",
)
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
DATE_PATTERN = re.compile(
    r"\b(?:" + "|".join(MONTHS) + r"|(?:19|20)\d{2})\b|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"
)


@dataclass(frozen=True)
class DifcBenchmarkConfig:
    name: str
    questions_path: Path
    base_url: str = DEFAULT_BASE_URL
    timeout_sec: float = 120.0
    groundedness_threshold: float = 0.5
    expected_questions: int | None = None
    description: str = ""


def _required_str(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"config field '{key}' must be a non-empty string")
    return value.strip()


def _number(
    raw: Mapping[str, Any],
    key: str,
    default: float,
    *,
    upper: float | None = None,
    allow_zero: bool = False,
) -> float:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config field '{key}' must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"config field '{key}' must be finite")
    if (number < 0 if allow_zero else number <= 0) or (upper is not None and number > upper):
        raise ValueError(f"config field '{key}' is out of range")
    return number


def _config_base_url(raw: Mapping[str, Any]) -> str:
    base_url = raw.get("base_url")
    if base_url in (None, ""):
        base_url = DEFAULT_BASE_URL
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("config field 'base_url' must be a non-empty string")
    return base_url.strip().rstrip("/")


def load_config(path: str | Path) -> DifcBenchmarkConfig:
    """Read the benchmark JSON; a relative `questions_path` is resolved against the config file."""
    config_path = Path(path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("benchmark config must be a JSON object")
    questions = Path(_required_str(raw, "questions_path"))
    if not questions.is_absolute():
        questions = (config_path.parent / questions).resolve()
    expected = raw.get("expected_questions")
    if expected is not None and (isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0):
        raise ValueError("config field 'expected_questions' must be a positive integer")
    return DifcBenchmarkConfig(
        name=_required_str(raw, "name"),
        questions_path=questions,
        base_url=_config_base_url(raw),
        timeout_sec=_number(raw, "timeout_sec", 120.0),
        groundedness_threshold=_number(raw, "groundedness_threshold", 0.5, upper=1.0, allow_zero=True),
        expected_questions=expected,
        description=str(raw.get("description") or ""),
    )


def _question_row(index: int, item: Any, seen: set[str]) -> EvalSample:
    if not isinstance(item, Mapping):
        raise ValueError(f"question #{index} is not an object")
    fields = {}
    for key in ("id", "question", "answer_type"):
        value = item.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"question #{index} has empty '{key}'")
        fields[key] = value.strip()
    if fields["id"] in seen:
        raise ValueError(f"duplicate question id: {fields['id']}")
    seen.add(fields["id"])
    return EvalSample(
        query_id=fields["id"],
        query=fields["question"],
        category=fields["answer_type"],
        ground_truth_answers=[],
        ground_truth_citations=[],
        metadata={"answer_type": fields["answer_type"]},
    )


def load_questions(path: str | Path, expected_count: int | None = None) -> list[EvalSample]:
    """Read `questions_phase2.json` (`id`/`question`/`answer_type`) into the harness sample schema."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("questions file must be a JSON array")
    if expected_count is not None and len(raw) != expected_count:
        raise ValueError(f"expected {expected_count} questions, got {len(raw)}")
    seen: set[str] = set()
    return [_question_row(index, item, seen) for index, item in enumerate(raw)]


def select_sample(samples: Sequence[EvalSample], count: int | None, seed: int = 0) -> list[EvalSample]:
    """Deterministic random subset in the original file order (None or >= len means all)."""
    if count is None or count >= len(samples):
        return list(samples)
    if count <= 0:
        return []
    indices = sorted(random.Random(seed).sample(range(len(samples)), count))
    return [samples[index] for index in indices]


def is_refusal(answer: str, confidence: str = "") -> bool:
    if (confidence or "").strip().lower() == "none":
        return True
    text = " ".join((answer or "").lower().split())
    if not text:
        return False
    return any(phrase in text for phrase in REFUSAL_PHRASES)


def answer_type_matches(answer_type: str, answer: str) -> bool:
    text = (answer or "").strip().lower()
    if not text:
        return False
    if answer_type == "boolean":
        return bool(re.match(r"^(yes|no|true|false)\b", text))
    if answer_type == "number":
        return bool(re.search(r"\d", text))
    if answer_type == "date":
        return bool(DATE_PATTERN.search(text))
    return True


def _evidence(answer: DifcAnswer) -> tuple[str, str | None]:
    quotes = " ".join(quote.text for quote in answer.quotes if quote.text).strip()
    if quotes:
        return quotes, "quotes"
    previews = " ".join(page.preview for page in answer.retrieved_pages if page.preview).strip()
    if previews:
        return previews, "retrieved_previews"
    return "", None


def _quotes_linked(answer: DifcAnswer, chunk_ids: set[str]) -> bool:
    if not answer.quotes:
        return True
    return all(quote.page_id in chunk_ids for quote in answer.quotes)


def _sources_linked(answer: DifcAnswer, pages: set[int]) -> bool:
    if not answer.sources or not answer.retrieved_pages:
        return False
    return all(
        bool(source.title) and isinstance(source.page, int) and source.page in pages
        for source in answer.sources
    )


def _citations(answer: DifcAnswer) -> tuple[bool, bool]:
    chunk_ids = {page.chunk_id for page in answer.retrieved_pages if page.chunk_id}
    pages = {page.page for page in answer.retrieved_pages if isinstance(page.page, int)}
    coverage = bool(answer.sources)
    valid = coverage and _quotes_linked(answer, chunk_ids) and _sources_linked(answer, pages)
    return coverage, valid


def _sources_payload(answer: DifcAnswer) -> list[dict[str, Any]]:
    return [{"title": s.title, "page": s.page, "article": s.article} for s in answer.sources]


def _ok_fields(sample: EvalSample, answer: DifcAnswer, threshold: float) -> dict[str, Any]:
    refusal = is_refusal(answer.answer, answer.confidence)
    answered = (not refusal) and bool(answer.answer.strip())
    empty_answer = (not refusal) and not answer.answer.strip()
    evidence_text, evidence_source = _evidence(answer)
    groundedness = token_groundedness_ratio(answer.answer, evidence_text) if answered else None
    if answered and groundedness is None:
        groundedness = 0.0
    coverage, valid = _citations(answer) if answered else (None, None)
    return {
        "answer": answer.answer,
        "confidence": answer.confidence,
        "session_id": answer.session_id,
        "refusal": refusal,
        "empty_answer": empty_answer,
        "answered": answered,
        "contract_ok": not answer.contract_problems,
        "contract_problems": list(answer.contract_problems),
        "sources_count": len(answer.sources),
        "sources": _sources_payload(answer),
        "quotes_count": len(answer.quotes),
        "quote_pages": [quote.page_id for quote in answer.quotes],
        "retrieved_count": len(answer.retrieved_pages),
        "evidence_source": evidence_source,
        "groundedness": groundedness,
        "unsupported": (groundedness < threshold) if answered else None,
        "citation_coverage": coverage,
        "citation_valid": valid,
        "answer_type_ok": answer_type_matches(sample.category, answer.answer) if answered else None,
        "latency_ms": answer.latency_ms,
        "reported_total_time_sec": answer.reported_total_time,
    }


def _base_record(sample: EvalSample) -> dict[str, Any]:
    return {
        "query_id": sample.query_id,
        "answer_type": sample.category,
        "question": sample.query,
        "status": "ok",
        "error": None,
        "answer": "",
        "confidence": None,
        "session_id": None,
        "refusal": False,
        "empty_answer": False,
        "answered": False,
        "contract_ok": None,
        "contract_problems": [],
        "sources_count": 0,
        "sources": [],
        "quotes_count": 0,
        "quote_pages": [],
        "retrieved_count": 0,
        "evidence_source": None,
        "groundedness": None,
        "unsupported": None,
        "citation_coverage": None,
        "citation_valid": None,
        "answer_type_ok": None,
        "latency_ms": None,
        "reported_total_time_sec": None,
    }


def build_record(
    sample: EvalSample,
    answer: DifcAnswer | None,
    error: DifcAPIError | None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """One question's measurement; a refused/empty/errored answer never leaks into the answered denominators."""
    record = _base_record(sample)
    if error is not None or answer is None:
        exc = error or DifcAPIError("missing answer")
        record["status"] = "error"
        record["error"] = exc.to_dict()
        record["latency_ms"] = exc.latency_ms
        return record
    record.update(_ok_fields(sample, answer, threshold))
    return record


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile / 100.0 * len(ordered)) - 1))
    return round(ordered[index], 4)


def _expected_int(records: Sequence[Mapping[str, Any]], key: str) -> int:
    return sum(1 for record in records if record.get(key) is True)


def _values(records: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    return [float(record[key]) for record in records if record.get(key) is not None]


def _confidence_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(Counter(record["confidence"] or "unknown" for record in records))


def _metric_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ok = [record for record in records if record["status"] == "ok"]
    failed_count = len(records) - len(ok)
    answered = [record for record in ok if record["answered"]]
    refusals = _expected_int(ok, "refusal")
    empty = _expected_int(ok, "empty_answer")
    grounded = _values(answered, "groundedness")
    latencies = _values(ok, "latency_ms")
    api_times = _values(ok, "reported_total_time_sec")
    return {
        "total": len(records),
        "ok": len(ok),
        "failed": failed_count,
        "error_rate": _ratio(failed_count, len(records)),
        "refusals": refusals,
        "refusal_rate": _ratio(refusals, len(ok)),
        "empty_answers": empty,
        "empty_answer_rate": _ratio(empty, len(ok)),
        "answered": len(answered),
        "answered_rate": _ratio(len(answered), len(ok)),
        "groundedness_mean": _mean(grounded),
        "unsupported_answer_rate": _ratio(_expected_int(answered, "unsupported"), len(answered)),
        "citation_coverage_rate": _ratio(_expected_int(answered, "citation_coverage"), len(answered)),
        "citation_valid_rate": _ratio(_expected_int(answered, "citation_valid"), len(answered)),
        "contract_ok_rate": _ratio(_expected_int(ok, "contract_ok"), len(ok)),
        "answer_type_match_rate": _ratio(_expected_int(answered, "answer_type_ok"), len(answered)),
        "latency_ms_p50": _percentile(latencies, 50),
        "latency_ms_p95": _percentile(latencies, 95),
        "latency_ms_mean": _mean(latencies),
        "api_total_time_sec_p50": _percentile(api_times, 50),
        "api_total_time_sec_p95": _percentile(api_times, 95),
        "confidence_counts": _confidence_counts(ok),
    }


def _error_summary(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str]] = Counter()
    for record in records:
        error = record.get("error")
        if not isinstance(error, Mapping):
            continue
        status = str(error.get("status") or "network")
        detail = str(error.get("detail") or error.get("message") or "error")
        counts[(status, detail)] += 1
    return [
        {"status": status, "detail": detail, "count": count}
        for (status, detail), count in sorted(counts.items())
    ]


def _breakdown(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    types = sorted({str(record["answer_type"]) for record in records})
    return {
        answer_type: _metric_block([record for record in records if record["answer_type"] == answer_type])
        for answer_type in types
    }


def _status(metrics: Mapping[str, Any], error_summary: Sequence[Mapping[str, Any]]) -> tuple[str, str | None]:
    if metrics["total"] == 0:
        return "empty", None
    if metrics["ok"] == 0:
        details = "; ".join(f"{item['status']} {item['detail']} x{item['count']}" for item in error_summary)
        return "blocked", f"all {metrics['failed']}/{metrics['total']} requests failed: {details}"
    return "completed", None


def evaluate_records(
    records: Sequence[Mapping[str, Any]],
    *,
    benchmark: str,
    endpoint: str,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Summarize per-question records into the machine-readable benchmark result."""
    metrics = _metric_block(records)
    errors = _error_summary(records)
    status, blocker = _status(metrics, errors)
    return {
        "schema": "difc_benchmark_eval_v1",
        "benchmark": benchmark,
        "endpoint": endpoint,
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "blocker": blocker,
        "metrics": metrics,
        "per_answer_type": _breakdown(records),
        "error_summary": errors,
        "records": list(records),
    }


def evaluate(
    samples: Sequence[EvalSample],
    outcomes: Sequence[tuple[DifcAnswer | None, DifcAPIError | None]],
    config: DifcBenchmarkConfig,
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Evaluate pre-fetched (answer, error) outcomes; no network here."""
    records = [
        build_record(sample, answer, error, config.groundedness_threshold)
        for sample, (answer, error) in zip(samples, outcomes)
    ]
    return evaluate_records(
        records,
        benchmark=config.name,
        endpoint=config.base_url,
        generated_at=generated_at,
    )


def run_benchmark(
    client: Any,
    samples: Sequence[EvalSample],
    config: DifcBenchmarkConfig,
    *,
    session_prefix: str = "difc-eval",
    progress: Callable[[int, int], None] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Ask the DIFC API each sample in order, recording errors per question instead of aborting."""
    outcomes: list[tuple[DifcAnswer | None, DifcAPIError | None]] = []
    total = len(samples)
    for index, sample in enumerate(samples):
        session_id = f"{session_prefix}-{index:04d}"
        try:
            answer = client.ask(sample.query, session_id=session_id)
        except DifcAPIError as exc:
            outcomes.append((None, exc))
        else:
            outcomes.append((answer, None))
        if progress is not None:
            progress(index, total)
    return evaluate(samples, outcomes, config, generated_at=generated_at)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    return f"{value:.4f}"


def _header_lines(result: Mapping[str, Any]) -> list[str]:
    lines = [
        f"Benchmark: {result.get('benchmark')}",
        f"Endpoint: {result.get('endpoint')}",
        f"Generated: {result.get('generated_at')}",
        f"Status: {result.get('status')}",
    ]
    if result.get("blocker"):
        lines.append(f"Blocker: {result['blocker']}")
    return lines


def _metric_lines(result: Mapping[str, Any]) -> list[str]:
    m = result.get("metrics") or {}
    rows = [
        ("total", "total", _fmt(m.get("total"))),
        ("ok", "ok", _fmt(m.get("ok"))),
        ("failed", "failed", _fmt(m.get("failed"))),
        ("error_rate", "error_rate", _fmt(m.get("error_rate"))),
        ("refusals", "refusals", _fmt(m.get("refusals"))),
        ("refusal_rate", "refusal_rate", _fmt(m.get("refusal_rate"))),
        ("empty_answers", "empty_answers", _fmt(m.get("empty_answers"))),
        ("answered", "answered", _fmt(m.get("answered"))),
        ("answered_rate", "answered_rate", _fmt(m.get("answered_rate"))),
        ("groundedness_mean", "groundedness_mean", _fmt(m.get("groundedness_mean"))),
        ("unsupported_answer_rate", "unsupported_answer_rate", _fmt(m.get("unsupported_answer_rate"))),
        ("citation_coverage_rate", "citation_coverage_rate", _fmt(m.get("citation_coverage_rate"))),
        ("citation_valid_rate", "citation_valid_rate", _fmt(m.get("citation_valid_rate"))),
        ("contract_ok_rate", "contract_ok_rate", _fmt(m.get("contract_ok_rate"))),
        ("answer_type_match_rate", "answer_type_match_rate", _fmt(m.get("answer_type_match_rate"))),
        ("latency_ms_p50", "latency_ms_p50", _fmt(m.get("latency_ms_p50"))),
        ("latency_ms_p95", "latency_ms_p95", _fmt(m.get("latency_ms_p95"))),
        ("latency_ms_mean", "latency_ms_mean", _fmt(m.get("latency_ms_mean"))),
        ("api_total_time_sec_p50", "api_total_time_sec_p50", _fmt(m.get("api_total_time_sec_p50"))),
        ("api_total_time_sec_p95", "api_total_time_sec_p95", _fmt(m.get("api_total_time_sec_p95"))),
    ]
    lines = ["## Metrics", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {label} | {value} |" for label, _key, value in rows]
    return lines


def _type_rows(result: Mapping[str, Any]) -> list[str]:
    lines = [
        "## By answer type",
        "",
        "| Type | Total | Ok | Failed | Answered | Refusals | Refusal rate | Groundedness | "
        "Unsupported rate | Citation valid | Type match | Latency p50 ms | Latency p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for answer_type, m in (result.get("per_answer_type") or {}).items():
        lines.append(
            f"| {answer_type} | {_fmt(m.get('total'))} | {_fmt(m.get('ok'))} | {_fmt(m.get('failed'))} | "
            f"{_fmt(m.get('answered'))} | {_fmt(m.get('refusals'))} | {_fmt(m.get('refusal_rate'))} | "
            f"{_fmt(m.get('groundedness_mean'))} | {_fmt(m.get('unsupported_answer_rate'))} | "
            f"{_fmt(m.get('citation_valid_rate'))} | {_fmt(m.get('answer_type_match_rate'))} | "
            f"{_fmt(m.get('latency_ms_p50'))} | {_fmt(m.get('latency_ms_p95'))} |"
        )
    return lines


def _error_lines(result: Mapping[str, Any]) -> list[str]:
    lines = ["## Errors", ""]
    errors = result.get("error_summary") or []
    if not errors:
        return lines + ["_none_"]
    lines += ["| Status | Detail | Count |", "|---|---|---|"]
    lines += [f"| {item['status']} | {item['detail']} | {item['count']} |" for item in errors]
    return lines


DEFINITIONS = [
    "refusal: `confidence: none` or a standard «could not find / no relevant information» message; "
    "excluded from answered denominators.",
    "answered: successful response that is not a refusal and has a non-empty `answer`.",
    "groundedness: `token_groundedness_ratio(answer, quotes)` (falls back to retrieved previews; 0.0 with "
    "no evidence) over answered responses; `unsupported_answer_rate` is the share below the configured threshold.",
    "citation_coverage_rate / citation_valid_rate: share of answered responses with non-empty `sources` / "
    "every source linked to a retrieved page and every quote page_id present in `retrieved_pages`.",
    "answer_type_match_rate: heuristic shape check against `answer_type` (yes/no for boolean, a digit for "
    "number, a date pattern for date, non-empty for name/names/free_text).",
    "latency_ms: client wall time of `POST /api/ask`, p50/p95 nearest-rank over successful responses; "
    "`api_total_time_sec` is the server-reported `total_time`.",
]


def render_markdown(result: Mapping[str, Any], title: str = "DIFC baseline evaluation") -> str:
    """Human-readable report body from `evaluate()` / `run_benchmark()`."""
    lines = [f"# {title}", "", *_header_lines(result), "", *_metric_lines(result), ""]
    lines += [*_type_rows(result), "", *_error_lines(result), "", "## Definitions", ""]
    lines += [f"- {item}" for item in DEFINITIONS]
    return "\n".join(lines) + "\n"
