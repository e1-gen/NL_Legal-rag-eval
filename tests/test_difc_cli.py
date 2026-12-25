"""CLI seams for DIFC smoke and benchmark runs."""
from __future__ import annotations

import json
from unittest.mock import patch

from rag_eval.adapters import difc
from rag_eval.cli import main

PAYLOAD = {
    "answer": "The limitation period is six years.",
    "sources": [{"title": "Court Law", "page": 15, "article": "38"}],
    "session_id": "s",
    "confidence": "high",
    "retrieved_pages": [
        {"chunk_id": "c15", "doc_id": "d", "page": 15, "score": 0.9, "relevant": True,
         "preview": "The limitation period is six years."}
    ],
    "quotes": [{"page_id": "c15", "text": "The limitation period is six years."}],
    "used_pages": ["c15"],
    "total_time": 0.5,
}


class FakeClient:
    instances = []
    mode = "ok"

    def __init__(self, base_url, timeout=120.0, transport=None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.calls = []
        FakeClient.instances.append(self)

    def health(self):
        return {"status": "ok", "pages": 42, "embeddings": 42}

    def ask(self, question, session_id=None):
        self.calls.append((question, session_id))
        if FakeClient.mode == "blocked":
            raise difc.DifcAPIError("HTTP 502", status=502, detail="Ask pipeline failed", latency_ms=0.1)
        if FakeClient.mode == "flaky" and len(self.calls) == 2:
            raise difc.DifcAPIError("HTTP 502", status=502, detail="Ask pipeline failed", latency_ms=0.1)
        return difc.parse_answer(question, PAYLOAD, latency_ms=5.0)


def reset(mode="ok"):
    FakeClient.instances = []
    FakeClient.mode = mode


def test_difc_smoke_cli_records_a_blocked_ask_and_exits_2(tmp_path):
    reset("blocked")
    out = tmp_path / "smoke.json"
    with patch("rag_eval.cli.DifcClient", FakeClient):
        code = main(["difc-smoke", "--url", "http://localhost:8000", "--output", str(out)])
    assert code == 2
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["ok"] is False and data["health_ok"] is True
    assert data["error"]["detail"] == "Ask pipeline failed" and data["error"]["status"] == 502
    assert data["generated_at"]


def test_difc_smoke_cli_returns_0_when_the_live_ask_answers(tmp_path):
    reset("ok")
    out = tmp_path / "smoke.json"
    with patch("rag_eval.cli.DifcClient", FakeClient):
        code = main(["difc-smoke", "--output", str(out)])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["ok"] is True and data["answer"]["sources"][0]["article"] == "38"


def _write_bench_files(tmp_path):
    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([
        {"id": "q1", "question": "What is the limitation period?", "answer_type": "free_text"},
        {"id": "q2", "question": "Is it six years?", "answer_type": "boolean"},
    ]), encoding="utf-8")
    cfg = tmp_path / "bench.json"
    cfg.write_text(json.dumps({
        "name": "difc_test",
        "questions_path": "q.json",
        "base_url": "http://localhost:8000",
        "expected_questions": 2,
        "timeout_sec": 10,
        "groundedness_threshold": 0.5,
    }), encoding="utf-8")
    return cfg


def test_difc_eval_cli_writes_artifacts_and_exits_2_on_a_partial_failure(tmp_path):
    reset("flaky")
    cfg = _write_bench_files(tmp_path)
    out_json = tmp_path / "run.json"
    out_md = tmp_path / "run.md"
    with patch("rag_eval.cli.DifcClient", FakeClient):
        code = main([
            "difc-eval", "--config", str(cfg), "--output", str(out_json),
            "--markdown-out", str(out_md), "--quiet",
        ])
    assert code == 2
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["status"] == "completed"
    assert data["metrics"]["total"] == 2 and data["metrics"]["ok"] == 1 and data["metrics"]["failed"] == 1
    assert data["health"]["ok"] is True
    assert [r["query_id"] for r in data["records"]] == ["q1", "q2"]
    text = out_md.read_text(encoding="utf-8")
    assert "# DIFC baseline evaluation" in text and "Ask pipeline failed" in text


def test_difc_eval_cli_applies_overrides_and_exits_0_when_all_asks_succeed(tmp_path):
    reset("ok")
    cfg = _write_bench_files(tmp_path)
    out_json = tmp_path / "run.json"
    with patch("rag_eval.cli.DifcClient", FakeClient):
        code = main([
            "difc-eval", "--config", str(cfg), "--output", str(out_json), "--quiet",
            "--url", "http://api.example.invalid", "--timeout", "3.5", "--threshold", "0.25",
            "--sample", "1", "--seed", "2", "--session-prefix", "runx",
        ])
    assert code == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["endpoint"] == "http://api.example.invalid"
    assert data["metrics"]["total"] == 1 and data["metrics"]["ok"] == 1
    client = FakeClient.instances[-1]
    assert client.base_url == "http://api.example.invalid" and client.timeout == 3.5
    assert client.calls[0][1] == "runx-0000"
    sample_id = data["records"][0]["query_id"]
    assert sample_id in {"q1", "q2"}

    with patch("rag_eval.cli.DifcClient", FakeClient):
        code = main(["difc-eval", "--config", str(cfg), "--questions", str(cfg.parent / "q.json"),
                     "--output", str(tmp_path / "q.json.out"), "--quiet", "--sample", "1"])
    assert code == 0


def test_difc_eval_cli_validates_overrides_and_missing_config(tmp_path, capsys):
    import pytest

    cfg = _write_bench_files(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["difc-eval", "--config", str(cfg), "--timeout", "0"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["difc-eval", "--config", str(cfg), "--threshold", "1.5"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["difc-eval", "--config", str(cfg), "--sample", "0"])
    assert exc.value.code == 2

    capsys.readouterr()
    assert main(["difc-eval", "--config", str(tmp_path / "missing.json")]) == 1
    assert "Error" in capsys.readouterr().err

    missing_questions = tmp_path / "missing_q.json"
    missing_questions.write_text(json.dumps({
        "name": "difc_test",
        "questions_path": "absent.json",
        "expected_questions": 2,
    }), encoding="utf-8")
    capsys.readouterr()
    assert main(["difc-eval", "--config", str(missing_questions)]) == 1
    assert "Error" in capsys.readouterr().err
