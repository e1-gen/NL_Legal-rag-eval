"""DIFC benchmark config, reference-free metrics, runner and markdown report."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_eval.adapters import difc, difc_bench
from rag_eval.dataset.schema import EvalSample

REPO = Path(__file__).resolve().parents[1]
CHUNK = "law_0c4fd9e616ef_court_law_15"
QUOTE_TEXT = "The limitation period is six years. Article 38 applies to a DIFC Court claim."
GOOD_ANSWER = {
    "answer": "The limitation period is six years.",
    "sources": [{"title": "Court Law, Art. 38", "page": 15, "article": "38"}],
    "session_id": "s1",
    "confidence": "high",
    "retrieved_pages": [
        {"chunk_id": CHUNK, "doc_id": "law_0c4fd9e616ef_court_law", "page": 15, "score": 0.9,
         "relevant": True, "preview": QUOTE_TEXT}
    ],
    "quotes": [{"page_id": CHUNK, "text": QUOTE_TEXT}],
    "used_pages": [CHUNK],
    "total_time": 1.2,
}


def sample(qid="q1", answer_type="free_text", question="What is the limitation period?"):
    return EvalSample(
        query_id=qid,
        query=question,
        category=answer_type,
        ground_truth_answers=[],
        ground_truth_citations=[],
        metadata={"answer_type": answer_type},
    )


def answer(payload=None, latency_ms=100.0, question="What is the limitation period?"):
    return difc.parse_answer(question, payload if payload is not None else GOOD_ANSWER, latency_ms=latency_ms)


def config(**overrides):
    values = dict(
        name="difc_questions_phase2",
        questions_path=Path("questions_phase2.json"),
        base_url="http://localhost:8000",
        timeout_sec=120.0,
        groundedness_threshold=0.5,
        expected_questions=900,
        description="test",
    )
    values.update(overrides)
    return difc_bench.DifcBenchmarkConfig(**values)


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_questions_maps_the_phase2_file_and_rejects_bad_shapes(tmp_path):
    path = write_json(
        tmp_path / "q.json",
        [
            {"id": "a", "question": "Q1?", "answer_type": "boolean"},
            {"id": "b", "question": "Q2?", "answer_type": "number"},
        ],
    )
    samples = difc_bench.load_questions(path, expected_count=2)
    assert [s.query_id for s in samples] == ["a", "b"]
    assert samples[0].query == "Q1?" and samples[0].category == "boolean"
    assert samples[0].metadata == {"answer_type": "boolean"}
    assert samples[0].ground_truth_answers == [] and samples[0].ground_truth_citations == []

    with pytest.raises(ValueError, match="expected 3 questions"):
        difc_bench.load_questions(path, expected_count=3)
    dup = write_json(tmp_path / "dup.json", [
        {"id": "a", "question": "Q", "answer_type": "name"},
        {"id": "a", "question": "Q2", "answer_type": "name"},
    ])
    with pytest.raises(ValueError, match="duplicate"):
        difc_bench.load_questions(dup)
    bad = write_json(tmp_path / "bad.json", [{"id": "a", "question": "", "answer_type": "name"}])
    with pytest.raises(ValueError, match="question"):
        difc_bench.load_questions(bad)
    not_list = write_json(tmp_path / "obj.json", {"id": "a"})
    with pytest.raises(ValueError, match="JSON array"):
        difc_bench.load_questions(not_list)


def test_load_config_resolves_relative_questions_path_and_validates_fields(tmp_path):
    cfg_path = write_json(
        tmp_path / "bench.json",
        {
            "name": "difc_questions_phase2",
            "questions_path": "questions_phase2.json",
            "base_url": "http://localhost:8000/",
            "timeout_sec": 30,
            "groundedness_threshold": 0.4,
            "expected_questions": 900,
        },
    )
    cfg = difc_bench.load_config(cfg_path)
    assert cfg.questions_path == (tmp_path / "questions_phase2.json").resolve()
    assert cfg.base_url == "http://localhost:8000"
    assert cfg.timeout_sec == 30.0 and cfg.groundedness_threshold == 0.4

    defaults = write_json(tmp_path / "defaults.json", {"name": "n", "questions_path": "q.json"})
    parsed = difc_bench.load_config(defaults)
    assert parsed.base_url == difc.DEFAULT_BASE_URL
    assert parsed.timeout_sec == 120.0 and parsed.groundedness_threshold == 0.5
    assert parsed.expected_questions is None

    for payload in (
        [],
        {"questions_path": "q.json"},
        {"name": "n", "questions_path": "q.json", "timeout_sec": 0},
        {"name": "n", "questions_path": "q.json", "groundedness_threshold": 2},
        {"name": "n", "questions_path": "q.json", "expected_questions": 0},
    ):
        broken = write_json(tmp_path / "broken.json", payload)
        with pytest.raises(ValueError):
            difc_bench.load_config(broken)


def test_the_repo_benchmark_config_points_at_questions_phase2():
    cfg = difc_bench.load_config(REPO / "benchmarks" / "difc_questions_phase2.json")
    assert cfg.name == "difc_questions_phase2"
    assert cfg.questions_path.name == "questions_phase2.json"
    assert cfg.questions_path.parent == (REPO / "benchmarks").resolve()
    assert cfg.expected_questions == 900
    assert cfg.base_url == "http://localhost:8000"


def test_select_sample_is_deterministic_and_keeps_original_order():
    samples = [sample(qid=f"q{i}") for i in range(10)]
    first = difc_bench.select_sample(samples, 4, seed=7)
    second = difc_bench.select_sample(samples, 4, seed=7)
    assert [s.query_id for s in first] == [s.query_id for s in second]
    assert len(first) == 4
    assert [samples.index(s) for s in first] == sorted(samples.index(s) for s in first)
    assert difc_bench.select_sample(samples, None) == samples
    assert difc_bench.select_sample(samples, 99) == samples
    assert difc_bench.select_sample(samples, 0) == []


def test_refusal_detection_covers_confidence_none_and_standard_messages():
    assert difc_bench.is_refusal("The answer is six years.", "none")
    assert difc_bench.is_refusal("I could not find relevant documents in the legal database for this question.", "low")
    assert difc_bench.is_refusal("No relevant information was found in the available documents.", "medium")
    assert not difc_bench.is_refusal("The limitation period is six years.", "high")
    assert not difc_bench.is_refusal("", "")


def test_answer_type_heuristics_check_the_expected_shape():
    matches = difc_bench.answer_type_matches
    assert matches("boolean", "Yes, it applies.") and matches("boolean", "No.")
    assert not matches("boolean", "The court held that it applies.")
    assert matches("number", "USD 25,000") and not matches("number", "None.")
    assert matches("date", "12 March 2024") and matches("date", "2024-03-12") and matches("date", "March 2024")
    assert not matches("date", "yes")
    assert matches("name", "SCT 169/2025") and matches("names", "A, B")
    assert matches("free_text", "A sentence.") and matches("unknown", "x")
    assert not matches("free_text", "")


def test_build_record_measures_grounding_citations_and_type_shape():
    record = difc_bench.build_record(sample(answer_type="number"), answer(), None, 0.5)
    assert record["status"] == "ok" and record["answered"] is True and record["refusal"] is False
    assert record["contract_ok"] is True and record["sources_count"] == 1
    assert record["evidence_source"] == "quotes"
    assert record["groundedness"] == 1.0 and record["unsupported"] is False
    assert record["citation_coverage"] is True and record["citation_valid"] is True
    assert record["answer_type_ok"] is False  # "The limitation period..." has no digits
    assert record["latency_ms"] == 100.0 and record["reported_total_time_sec"] == 1.2


def test_build_record_flags_missing_evidence_and_unlinked_citations():
    no_quotes = dict(GOOD_ANSWER)
    no_quotes["quotes"] = []
    no_quotes["answer"] = "Completely invented claim about damages."
    no_quotes["retrieved_pages"] = [dict(GOOD_ANSWER["retrieved_pages"][0], page=99, preview="unrelated text")]
    record = difc_bench.build_record(sample(), answer(no_quotes), None, 0.5)
    assert record["evidence_source"] == "retrieved_previews"
    assert record["groundedness"] == 0.0 and record["unsupported"] is True
    assert record["citation_valid"] is False  # page 99 != retrieved page 99? source page 15 vs retrieved 99

    no_sources = dict(GOOD_ANSWER, sources=[])
    record = difc_bench.build_record(sample(), answer(no_sources), None, 0.5)
    assert record["citation_coverage"] is False and record["citation_valid"] is False

    wrong_quote = dict(GOOD_ANSWER, quotes=[{"page_id": "other", "text": QUOTE_TEXT}])
    record = difc_bench.build_record(sample(), answer(wrong_quote), None, 0.5)
    assert record["citation_valid"] is False

    no_pages = dict(GOOD_ANSWER, retrieved_pages=[])
    record = difc_bench.build_record(sample(), answer(no_pages), None, 0.5)
    assert record["groundedness"] == 1.0 and record["citation_valid"] is False

    no_answer_text = dict(GOOD_ANSWER, answer="not matching quote words at all")
    record = difc_bench.build_record(sample(), answer(no_answer_text), None, 0.5)
    assert record["groundedness"] == 0.0 and record["unsupported"] is True


def test_build_record_separates_refusal_empty_answer_error_and_contract_problems():
    refusal_payload = dict(GOOD_ANSWER, answer="I could not find relevant information.", confidence="none")
    record = difc_bench.build_record(sample(), answer(refusal_payload), None, 0.5)
    assert record["answered"] is False and record["refusal"] is True
    assert record["groundedness"] is None and record["citation_valid"] is None and record["answer_type_ok"] is None

    empty = difc_bench.build_record(sample(), answer(dict(GOOD_ANSWER, answer="")), None, 0.5)
    assert empty["empty_answer"] is True and empty["answered"] is False

    error = difc.DifcAPIError("HTTP 502", status=502, detail="Ask pipeline failed", latency_ms=0.2)
    failed = difc_bench.build_record(sample(), None, error, 0.5)
    assert failed["status"] == "error" and failed["error"]["detail"] == "Ask pipeline failed"
    assert failed["latency_ms"] == 0.2 and failed["answered"] is False and failed["contract_ok"] is None

    broken = dict(GOOD_ANSWER, sources="legacy string")
    record = difc_bench.build_record(sample(), answer(broken), None, 0.5)
    assert record["contract_ok"] is False
    assert "sources_not_array" in record["contract_problems"]


def test_summarize_counts_rates_errors_breakdown_and_latency_percentiles():
    records = [
        difc_bench.build_record(sample("q1", "free_text"), answer(latency_ms=100.0), None, 0.5),
        difc_bench.build_record(
            sample("q2", "boolean"),
            answer(dict(GOOD_ANSWER, answer="I could not find relevant information.", confidence="none"),
                   latency_ms=300.0),
            None,
            0.5,
        ),
        difc_bench.build_record(
            sample("q3", "number"),
            None,
            difc.DifcAPIError("HTTP 502", status=502, detail="Ask pipeline failed", latency_ms=0.1),
            0.5,
        ),
        difc_bench.build_record(
            sample("q4", "number"),
            answer(dict(GOOD_ANSWER, answer="invented unreferenced words", quotes=[], retrieved_pages=[]),
                   latency_ms=200.0),
            None,
            0.5,
        ),
    ]
    result = difc_bench.evaluate_records(
        records,
        benchmark="b",
        endpoint="http://x",
        generated_at="2026-12-16T00:00:00+00:00",
    )
    m = result["metrics"]
    assert result["schema"] == "difc_benchmark_eval_v1"
    assert result["generated_at"] == "2026-12-16T00:00:00+00:00"
    assert result["status"] == "completed" and result["blocker"] is None
    assert (m["total"], m["ok"], m["failed"]) == (4, 3, 1)
    assert m["error_rate"] == 0.25
    assert m["refusals"] == 1 and m["refusal_rate"] == round(1 / 3, 4)
    assert m["answered"] == 2 and m["answered_rate"] == round(2 / 3, 4)
    assert m["groundedness_mean"] == 0.5
    assert m["unsupported_answer_rate"] == 0.5  # q4 ungrounded; q1 grounded
    assert m["citation_coverage_rate"] == 1.0 and m["citation_valid_rate"] == 0.5
    assert m["contract_ok_rate"] == 1.0
    assert m["answer_type_match_rate"] == 0.5
    assert m["latency_ms_p50"] == 200.0 and m["latency_ms_p95"] == 300.0
    assert m["latency_ms_mean"] == 200.0
    assert m["confidence_counts"]["high"] == 2 and m["confidence_counts"]["none"] == 1
    assert set(result["per_answer_type"]) == {"free_text", "boolean", "number"}
    assert result["per_answer_type"]["number"]["total"] == 2
    assert result["error_summary"] == [{"status": "502", "detail": "Ask pipeline failed", "count": 1}]
    assert result["records"][0]["query_id"] == "q1"


def test_evaluate_marks_blocked_and_empty_runs_instead_of_hiding_them():
    error = difc.DifcAPIError("HTTP 502", status=502, detail="Ask pipeline failed", latency_ms=0.1)
    blocked = difc_bench.evaluate([sample("q1")], [(None, error)], config())
    assert blocked["status"] == "blocked"
    assert "all 1/1 requests failed" in blocked["blocker"]
    assert blocked["metrics"]["error_rate"] == 1.0
    assert blocked["metrics"]["refusal_rate"] is None
    assert blocked["metrics"]["groundedness_mean"] is None

    empty = difc_bench.evaluate_records([], benchmark="b", endpoint="http://x")
    assert empty["status"] == "empty" and empty["blocker"] is None
    assert empty["metrics"]["total"] == 0 and empty["metrics"]["error_rate"] is None


def test_evaluate_pairs_samples_with_answers_and_errors():
    result = difc_bench.evaluate(
        [sample("q1"), sample("q2", "boolean")],
        [(answer(), None), (None, difc.DifcAPIError("HTTP 502", status=502, detail="x"))],
        config(),
    )
    assert [r["query_id"] for r in result["records"]] == ["q1", "q2"]
    assert result["metrics"]["total"] == 2 and result["metrics"]["ok"] == 1


def test_runner_calls_client_with_session_ids_and_reports_progress():
    calls = []
    progress = []

    class _Client:
        base_url = "http://fake"

        def ask(self, question, session_id=None):
            calls.append((question, session_id))
            if question == "bad":
                raise difc.DifcAPIError("HTTP 502", status=502, detail="Ask pipeline failed")
            return answer(question=question)

    samples = [sample("q1", question="good"), sample("q2", question="bad")]
    result = difc_bench.run_benchmark(
        _Client(),
        samples,
        config(),
        session_prefix="sess",
        progress=lambda index, total: progress.append((index, total)),
    )
    assert calls == [("good", "sess-0000"), ("bad", "sess-0001")]
    assert progress == [(0, 2), (1, 2)]
    assert result["metrics"]["ok"] == 1 and result["metrics"]["failed"] == 1


def test_markdown_names_metrics_types_errors_and_the_blocker():
    error = difc.DifcAPIError("HTTP 502", status=502, detail="Ask pipeline failed")
    blocked = difc_bench.evaluate([sample("q1", "boolean")], [(None, error)], config())
    text = difc_bench.render_markdown(blocked, "Baseline")
    assert "# Baseline" in text
    assert "Benchmark: difc_questions_phase2" in text and "Endpoint: http://localhost:8000" in text
    assert "Status: blocked" in text and "Blocker: all 1/1 requests failed" in text
    assert "| groundedness_mean | — |" in text
    assert "| boolean | 1 | 0 | 1 |" in text
    assert "| 502 | Ask pipeline failed | 1 |" in text
    assert "## Definitions" in text


def test_config_allows_zero_threshold_but_rejects_nan_and_bad_base_url(tmp_path):
    zero = write_json(
        tmp_path / "zero.json",
        {"name": "n", "questions_path": "q.json", "groundedness_threshold": 0},
    )
    assert difc_bench.load_config(zero).groundedness_threshold == 0.0

    nan_cfg = tmp_path / "nan.json"
    nan_cfg.write_text(
        '{"name": "n", "questions_path": "q.json", "timeout_sec": NaN}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        difc_bench.load_config(nan_cfg)

    bad_url = write_json(
        tmp_path / "url.json",
        {"name": "n", "questions_path": "q.json", "base_url": 123},
    )
    with pytest.raises(ValueError, match="base_url"):
        difc_bench.load_config(bad_url)
