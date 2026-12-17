"""Pluggable LLM-as-a-judge adapter."""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class JudgeScore:
    faithfulness: float  # 1.0 to 5.0 scale
    relevance: float     # 1.0 to 5.0 scale
    explanation: str
    tokens_used: int = 0
    estimated_cost_usd: float = 0.0


class LLMJudgeAdapter:
    """Evaluates answer groundedness and relevance via an LLM judge."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        mock_mode: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.mock_mode = mock_mode or not bool(api_key)

    def _judge_mock(self, query: str, answer: str, contexts: list[str]) -> JudgeScore:
        combined_ctx = " ".join(contexts).lower()
        ans_lower = answer.lower()
        words = [w for w in ans_lower.split() if len(w) > 3]
        overlap = sum(1 for w in words if w in combined_ctx) / max(1, len(words))

        clean_query_words = re.findall(r"\b[a-zA-Z0-9_\-]+\b", query.lower())
        relevance_terms = [q for q in clean_query_words if len(q) > 2 and q not in ("what", "how", "why", "when", "where", "which")]

        faithfulness = 5.0 if overlap > 0.6 else (3.0 if overlap > 0.3 else 1.0)
        relevance = 5.0 if (not relevance_terms or any(q in ans_lower for q in relevance_terms)) else 3.0
        return JudgeScore(
            faithfulness=faithfulness,
            relevance=relevance,
            explanation="Heuristic score computed in offline mock mode.",
            tokens_used=120,
            estimated_cost_usd=0.00005,
        )

    def _judge_api(self, query: str, answer: str, contexts: list[str]) -> JudgeScore:
        prompt = (
            "You are an impartial RAG evaluation judge.\n"
            f"Query: {query}\nContext: {' '.join(contexts)}\nAnswer: {answer}\n\n"
            "Evaluate:\n1. Faithfulness: Is the answer supported? (1 to 5)\n2. Relevance: Does it answer? (1 to 5)\n"
            "Return JSON: {\"faithfulness\": float, \"relevance\": float, \"explanation\": string}"
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(data["choices"][0]["message"]["content"])
                tokens = data.get("usage", {}).get("total_tokens", 0)
                return JudgeScore(
                    faithfulness=float(parsed.get("faithfulness", 3.0)),
                    relevance=float(parsed.get("relevance", 3.0)),
                    explanation=parsed.get("explanation", ""),
                    tokens_used=tokens,
                    estimated_cost_usd=(tokens / 1_000_000.0) * 0.60,
                )
        except Exception as e:
            return JudgeScore(faithfulness=1.0, relevance=1.0, explanation=f"Judge API request failed: {str(e)}")

    def judge_answer(
        self,
        query: str,
        answer: str,
        contexts: list[str],
    ) -> JudgeScore:
        """Score answer faithfulness and relevance."""
        if self.mock_mode:
            return self._judge_mock(query, answer, contexts)
        return self._judge_api(query, answer, contexts)
