"""DIFC API connector: call the DIFC API and parse its answer at the boundary.

Why this lives here: the harness owns the metric vocabulary, while the DIFC API owns retrieval, quotes and the
LLM answer. This module is the seam — one HTTP call (`POST /api/ask`) and one normalized `DifcAnswer`, so the
benchmark evaluator never touches raw JSON. The connector uses the standard library only and carries no keys.

Contract: request `{"question": str, "session_id"?: str}`; response has `answer`, `sources`
(`[{title, page, article}]`), `session_id`, `confidence`, `page_convention`, `sources_text`, `retrieved_pages`,
`quotes`, `used_pages`, `total_time`. A response that breaks the contract is still parsed, with the violations
named in `contract_problems`, because an API regression is a measurement, not a crash.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_BASE_URL = os.environ.get("RAG_API_URL", "http://localhost:8000")
Transport = Callable[[str, str, "Mapping[str, Any] | None", float], Any]


@dataclass(frozen=True)
class DifcSource:
    title: str
    page: int | None
    article: str | None


@dataclass(frozen=True)
class DifcQuote:
    page_id: str
    text: str


@dataclass(frozen=True)
class DifcRetrievedPage:
    chunk_id: str
    doc_id: str
    page: int | None
    score: float | None
    relevant: bool
    preview: str


@dataclass(frozen=True)
class DifcAnswer:
    question: str
    answer: str
    confidence: str
    session_id: str
    sources: tuple[DifcSource, ...]
    quotes: tuple[DifcQuote, ...]
    retrieved_pages: tuple[DifcRetrievedPage, ...]
    used_pages: tuple[str, ...]
    sources_text: str
    page_convention: str
    reported_total_time: float | None
    latency_ms: float | None
    contract_problems: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": self.confidence,
            "session_id": self.session_id,
            "sources": [{"title": s.title, "page": s.page, "article": s.article} for s in self.sources],
            "quotes": [{"page_id": q.page_id, "text": q.text} for q in self.quotes],
            "retrieved_pages": [
                {
                    "chunk_id": p.chunk_id,
                    "doc_id": p.doc_id,
                    "page": p.page,
                    "score": p.score,
                    "relevant": p.relevant,
                    "preview": p.preview,
                }
                for p in self.retrieved_pages
            ],
            "used_pages": list(self.used_pages),
            "sources_text": self.sources_text,
            "page_convention": self.page_convention,
            "reported_total_time": self.reported_total_time,
            "latency_ms": self.latency_ms,
            "contract_problems": list(self.contract_problems),
        }


class DifcAPIError(RuntimeError):
    """A call that did not produce a usable answer (HTTP, network, timeout or protocol error)."""

    def __init__(
        self,
        message: str = "request failed",
        *,
        status: int | None = None,
        detail: str = "",
        latency_ms: float | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status = status
        self.detail = detail or message
        self.latency_ms = latency_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "detail": self.detail,
            "message": self.message,
            "latency_ms": self.latency_ms,
        }


class DifcProtocolError(DifcAPIError):
    """The API answered with a shape the connector cannot read."""

    def __init__(self, message: str = "invalid response", *, detail: str = "invalid_response", latency_ms=None):
        super().__init__(message, detail=detail, latency_ms=latency_ms)


def _as_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _parse_sources(raw: Any, problems: set[str]) -> tuple[DifcSource, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        problems.add("sources_not_array")
        return ()
    out: list[DifcSource] = []
    for item in raw:
        if not isinstance(item, Mapping):
            problems.add("source_not_object")
            continue
        missing = [key for key in ("title", "page", "article") if key not in item]
        if missing:
            problems.add("source_missing_fields:" + ",".join(missing))
        out.append(
            DifcSource(
                title=_as_str(item.get("title")),
                page=_as_int(item.get("page")),
                article=_as_str(item.get("article")) or None,
            )
        )
    return tuple(out)


def _parse_quotes(raw: Any) -> tuple[DifcQuote, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(
        DifcQuote(page_id=_as_str(item.get("page_id")), text=_as_str(item.get("text")))
        for item in raw
        if isinstance(item, Mapping)
    )


def _parse_retrieved(raw: Any) -> tuple[DifcRetrievedPage, ...]:
    if not isinstance(raw, list):
        return ()
    out = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        out.append(
            DifcRetrievedPage(
                chunk_id=_as_str(item.get("chunk_id")),
                doc_id=_as_str(item.get("doc_id")),
                page=_as_int(item.get("page")),
                score=_as_float(item.get("score")),
                relevant=_as_bool(item.get("relevant")),
                preview=_as_str(item.get("preview")),
            )
        )
    return tuple(out)


def _parse_str_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(str(item) for item in raw if isinstance(item, str) and item.strip())


def parse_answer(question: str, payload: Any, latency_ms: float | None) -> DifcAnswer:
    """Normalize one `/api/ask` JSON object; a non-object is a protocol error."""
    if not isinstance(payload, Mapping):
        raise DifcProtocolError(detail="response_not_object", latency_ms=latency_ms)
    problems: set[str] = set()
    answer = payload.get("answer")
    if not isinstance(answer, str):
        problems.add("answer_missing")
        answer = ""
    if "sources" not in payload or not isinstance(payload.get("sources"), list):
        problems.add("sources_not_array")
    return DifcAnswer(
        question=question,
        answer=answer.strip(),
        confidence=_as_str(payload.get("confidence")),
        session_id=_as_str(payload.get("session_id")),
        sources=_parse_sources(payload.get("sources"), problems),
        quotes=_parse_quotes(payload.get("quotes")),
        retrieved_pages=_parse_retrieved(payload.get("retrieved_pages")),
        used_pages=_parse_str_tuple(payload.get("used_pages")),
        sources_text=_as_str(payload.get("sources_text")),
        page_convention=_as_str(payload.get("page_convention")),
        reported_total_time=_as_float(payload.get("total_time")),
        latency_ms=latency_ms,
        contract_problems=tuple(sorted(problems)),
    )


def _message_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()[:300]
    if isinstance(value, Mapping) and isinstance(value.get("message"), str):
        return value["message"].strip()[:300] or None
    return None


def _error_detail(body: str) -> str:
    text = (body or "").strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        return text[:300]
    if isinstance(parsed, Mapping):
        for key in ("detail", "error", "message"):
            message = _message_text(parsed.get(key))
            if message:
                return message
    return text[:300]


def _default_transport(method: str, url: str, payload: Mapping[str, Any] | None, timeout: float) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        try:
            detail = _error_detail(exc.read().decode("utf-8", "replace"))
        except OSError:
            detail = str(exc.reason)
        raise DifcAPIError(f"HTTP {exc.code}", status=int(exc.code), detail=detail) from None
    except urllib.error.URLError as exc:
        raise DifcAPIError("request failed", detail=str(exc.reason)) from None
    except OSError as exc:
        raise DifcAPIError("request failed", detail=str(exc)) from None
    try:
        return json.loads(body)
    except ValueError:
        raise DifcAPIError("request failed", detail="invalid JSON response") from None


class DifcClient:
    """Minimal client for the DIFC API; the transport seam keeps tests off the network."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: float = 120.0, transport: Transport | None = None):
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = float(timeout)
        self._transport = transport or _default_transport

    def health(self) -> dict[str, Any]:
        payload = self._transport("GET", f"{self.base_url}/api/health", None, self.timeout)
        if not isinstance(payload, Mapping):
            raise DifcProtocolError(detail="health_not_object")
        return dict(payload)

    def ask(self, question: str, session_id: str | None = None) -> DifcAnswer:
        payload: dict[str, Any] = {"question": question}
        if session_id:
            payload["session_id"] = session_id
        started = time.perf_counter()
        try:
            data = self._transport("POST", f"{self.base_url}/api/ask", payload, self.timeout)
        except DifcAPIError as exc:
            if exc.latency_ms is None:
                exc.latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            raise
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return parse_answer(question, data, latency_ms)


def check_health(client: DifcClient) -> dict[str, Any]:
    try:
        payload = client.health()
    except DifcAPIError as exc:
        return {"ok": False, "error": exc.to_dict()}
    if payload.get("status") == "ok":
        return {"ok": True, "payload": payload}
    return {
        "ok": False,
        "payload": payload,
        "error": {
            "status": None,
            "detail": f"health status={payload.get('status')!r}",
            "message": "health check failed",
            "latency_ms": None,
        },
    }


def run_smoke(client: DifcClient, question: str) -> dict[str, Any]:
    """One health check and one ask, recording a blocker instead of raising."""
    health = check_health(client)
    result: dict[str, Any] = {
        "url": client.base_url,
        "question": question,
        "health_ok": bool(health.get("ok")),
        "health": health,
        "ok": False,
        "answer": None,
        "error": None,
    }
    try:
        answer = client.ask(question, session_id="difc-eval-smoke")
    except DifcAPIError as exc:
        result["error"] = exc.to_dict()
        return result
    result["answer"] = answer.to_dict()
    result["ok"] = result["health_ok"]
    if not result["health_ok"]:
        result["error"] = health.get("error")
    return result
