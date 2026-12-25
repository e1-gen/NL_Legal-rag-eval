"""DIFC connector: API contract parsing and the HTTP client transport seam."""
from __future__ import annotations

import io
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest

from rag_eval.adapters import difc


VALID_PAYLOAD = {
    "answer": "The limitation period is six years.",
    "sources": [
        {"title": "Court Law (DIFC Law No. 10 of 2004), Art. 38", "page": 15, "article": "38"}
    ],
    "session_id": "s_test",
    "confidence": "high",
    "sources_text": "DIFC Court Law Art. 38",
    "page_convention": "pdf",
    "retrieved_pages": [
        {
            "chunk_id": "law_0c4fd9e616ef_court_law_15",
            "doc_id": "law_0c4fd9e616ef_court_law",
            "page": 15,
            "printed_page": 11,
            "score": 0.91,
            "relevant": True,
            "preview": "Article 38: A claim may not be brought after six years.",
        }
    ],
    "quotes": [
        {
            "page_id": "law_0c4fd9e616ef_court_law_15",
            "text": "Article 38: A claim may not be brought after six years.",
        }
    ],
    "used_pages": ["law_0c4fd9e616ef_court_law_15"],
    "total_time": 1.2,
}


def test_parse_answer_keeps_the_contract_fields_and_no_problems():
    parsed = difc.parse_answer("q", VALID_PAYLOAD, latency_ms=12.5)
    assert parsed.answer == "The limitation period is six years."
    assert parsed.confidence == "high"
    assert parsed.session_id == "s_test"
    assert parsed.sources == (
        difc.DifcSource(title="Court Law (DIFC Law No. 10 of 2004), Art. 38", page=15, article="38"),
    )
    assert parsed.quotes[0].page_id == "law_0c4fd9e616ef_court_law_15"
    assert parsed.retrieved_pages[0].page == 15
    assert parsed.retrieved_pages[0].relevant is True
    assert parsed.used_pages == ("law_0c4fd9e616ef_court_law_15",)
    assert parsed.reported_total_time == 1.2
    assert parsed.latency_ms == 12.5
    assert parsed.contract_problems == ()


def test_parse_answer_flags_contract_violations_instead_of_crashing():
    parsed = difc.parse_answer(
        "q",
        {"sources": "not-an-array", "confidence": None},
        latency_ms=1.0,
    )
    assert parsed.answer == ""
    assert parsed.sources == ()
    assert "answer_missing" in parsed.contract_problems
    assert "sources_not_array" in parsed.contract_problems

    legacy = difc.parse_answer(
        "q",
        {"answer": "ok", "sources": [{"title": "T", "page": "7"}, "bad"]},
        latency_ms=1.0,
    )
    assert legacy.answer == "ok"
    assert legacy.sources[0].page == 7
    assert "source_not_object" in legacy.contract_problems
    assert "source_missing_fields:article" in legacy.contract_problems


def test_parse_answer_accepts_legacy_scalar_types_and_rejects_non_object():
    parsed = difc.parse_answer(
        "q",
        {
            "answer": "ok",
            "sources": [{"title": "T", "page": True, "article": None}],
            "quotes": [{"page_id": "p1", "text": "x"}, "skip"],
            "retrieved_pages": [{"chunk_id": "p1", "page": "3", "score": "0.5", "relevant": 1}, "skip"],
            "used_pages": ["p1", 3],
            "total_time": "2.5",
        },
        latency_ms=0.0,
    )
    assert parsed.sources[0].page is None
    assert parsed.retrieved_pages[0].page == 3
    assert parsed.retrieved_pages[0].score == 0.5
    assert parsed.reported_total_time == 2.5

    with pytest.raises(difc.DifcProtocolError) as exc:
        difc.parse_answer("q", ["not", "an", "object"], latency_ms=0.0)
    assert exc.value.detail == "response_not_object"


def test_client_ask_posts_question_and_session_id_and_measures_latency():
    calls = []

    def transport(method, url, payload, timeout):
        calls.append((method, url, payload, timeout))
        return VALID_PAYLOAD

    client = difc.DifcClient("http://localhost:8000/", timeout=7)
    client._transport = transport  # inject the seam for the HTTP boundary
    answer = client.ask("What is the limitation period?", session_id="s_1")
    assert calls == [
        (
            "POST",
            "http://localhost:8000/api/ask",
            {"question": "What is the limitation period?", "session_id": "s_1"},
            7.0,
        )
    ]
    assert answer.answer.startswith("The limitation period")
    assert answer.latency_ms is not None and answer.latency_ms >= 0


def test_client_attaches_the_elapsed_time_to_a_failed_ask():
    def transport(method, url, payload, timeout):
        raise difc.DifcAPIError("request failed", status=502, detail="Ask pipeline failed")

    client = difc.DifcClient("http://localhost:8000")
    client._transport = transport
    with pytest.raises(difc.DifcAPIError) as exc:
        client.ask("q")
    assert exc.value.status == 502
    assert exc.value.detail == "Ask pipeline failed"
    assert exc.value.latency_ms is not None and exc.value.latency_ms >= 0
    assert exc.value.to_dict()["detail"] == "Ask pipeline failed"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        return

    def do_GET(self):
        self._send(200, {"status": "ok", "pages": 42})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if body.get("question") == "boom":
            self._send(502, {"detail": "Ask pipeline failed"})
        else:
            self._send(200, {"answer": "yes", "sources": [], "session_id": body.get("session_id")})

    def _send(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _serve():
    server = ThreadingHTTPServer(("localhost", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_client_and_default_transport_speak_real_http_and_read_detail():
    server = _serve()
    base_url = f"http://localhost:{server.server_address[1]}"
    try:
        client = difc.DifcClient(base_url, timeout=5)
        assert client.health()["pages"] == 42
        answer = client.ask("q", session_id="s_echo")
        assert answer.answer == "yes"
        assert answer.session_id == "s_echo"
        with pytest.raises(difc.DifcAPIError) as exc:
            client.ask("boom")
        assert exc.value.status == 502 and exc.value.detail == "Ask pipeline failed"
        health = difc.check_health(client)
        assert health["ok"] is True and health["payload"]["pages"] == 42
    finally:
        server.shutdown()
        server.server_close()


def test_default_transport_maps_network_and_invalid_json_errors():
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("no route")):
        with pytest.raises(difc.DifcAPIError) as exc:
            difc.DifcClient("http://localhost:9", timeout=1).health()
    assert exc.value.status is None and "no route" in exc.value.detail

    class _BadBody:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"not json"

    with patch("urllib.request.urlopen", return_value=_BadBody()):
        with pytest.raises(difc.DifcAPIError) as exc:
            difc.DifcClient("http://localhost:9", timeout=1).health()
    assert exc.value.detail == "invalid JSON response"


def test_check_health_and_smoke_record_a_blocked_ask():
    class _Client(difc.DifcClient):
        def __init__(self):
            super().__init__("http://localhost:8000")

        def health(self):
            return {"status": "ok", "pages": 42}

        def ask(self, question, session_id=None):
            raise difc.DifcAPIError("request failed", status=502, detail="Ask pipeline failed", latency_ms=0.1)

    result = difc.run_smoke(_Client(), "q?")
    assert result["health_ok"] is True
    assert result["ok"] is False
    assert result["error"]["status"] == 502
    assert result["error"]["detail"] == "Ask pipeline failed"

    class _BrokenHealth(_Client):
        def health(self):
            raise difc.DifcAPIError("GET failed", status=503)

    broken = difc.check_health(_BrokenHealth())
    assert broken["ok"] is False and broken["error"]["status"] == 503


def test_http_error_detail_handles_plain_text_and_nested_error_message():
    for body, expected in (
        (b"plain failure", "plain failure"),
        (b'{"error": {"message": "nested detail"}}', "nested detail"),
        (b"[1, 2]", "[1, 2]"),
    ):
        error = urllib.error.HTTPError("u", 500, "err", {}, io.BytesIO(body))
        with patch("urllib.request.urlopen", side_effect=error):
            with pytest.raises(difc.DifcAPIError) as exc:
                difc.DifcClient("http://localhost:9", timeout=1).health()
        assert exc.value.detail == expected


def test_default_transport_maps_os_error_and_non_mapping_health():
    with patch("urllib.request.urlopen", side_effect=OSError("timed out")):
        with pytest.raises(difc.DifcAPIError) as exc:
            difc.DifcClient("http://localhost:9", timeout=1).health()
    assert exc.value.detail == "timed out"

    client = difc.DifcClient("http://x", transport=lambda *args: ["not", "object"])
    with pytest.raises(difc.DifcProtocolError) as exc:
        client.health()
    assert exc.value.detail == "health_not_object"


def test_check_health_reports_a_non_ok_status_as_an_error():
    client = difc.DifcClient("http://x", transport=lambda *args: {"status": "degraded"})
    health = difc.check_health(client)
    assert health["ok"] is False
    assert health["payload"]["status"] == "degraded"
    assert "degraded" in health["error"]["detail"]


def test_check_health_reports_an_error_when_only_health_fails():
    class _Client(difc.DifcClient):
        def __init__(self):
            super().__init__("http://x")

        def health(self):
            return {"status": "degraded"}

        def ask(self, question, session_id=None):
            return difc.parse_answer(question, VALID_PAYLOAD, latency_ms=1.0)

    result = difc.run_smoke(_Client(), "q?")
    assert result["ok"] is False and result["health_ok"] is False
    assert "degraded" in result["error"]["detail"]
