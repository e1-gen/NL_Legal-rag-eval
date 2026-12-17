"""Dataset schema for evaluation queries and ground truth."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvalSample:
    query_id: str
    query: str
    category: str
    ground_truth_answers: list[str]
    ground_truth_citations: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalSample:
        return cls(
            query_id=str(data["query_id"]),
            query=str(data["query"]),
            category=str(data.get("category", "general")),
            ground_truth_answers=list(data.get("ground_truth_answers", [])),
            ground_truth_citations=list(data.get("ground_truth_citations", [])),
            metadata=dict(data.get("metadata", {})),
        )


def load_dataset(path: str | Path) -> list[EvalSample]:
    """Load JSONL dataset containing evaluation samples."""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(EvalSample.from_dict(json.loads(line)))
    return samples


def save_dataset(samples: list[EvalSample], path: str | Path) -> None:
    """Save evaluation samples to JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.to_dict()) + "\n")
