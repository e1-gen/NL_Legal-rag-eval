"""Dataset schema for evaluation queries and ground truth."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _string_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError(f"dataset field '{field_name}' must be a list of strings")
    return [str(item) for item in value]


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
        if not isinstance(data, Mapping):
            raise ValueError("dataset sample must be a JSON object")
        for key in ("query_id", "query"):
            if key not in data:
                raise ValueError(f"dataset sample missing required field '{key}'")
        metadata = data.get("metadata")
        if metadata is None:
            metadata = {}
        elif not isinstance(metadata, Mapping):
            raise ValueError("dataset field 'metadata' must be an object")
        return cls(
            query_id=str(data["query_id"]),
            query=str(data["query"]),
            category=str(data.get("category", "general")),
            ground_truth_answers=_string_list(data.get("ground_truth_answers"), "ground_truth_answers"),
            ground_truth_citations=_string_list(data.get("ground_truth_citations"), "ground_truth_citations"),
            metadata=dict(metadata),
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
    """Save evaluation samples to JSONL file, creating missing parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.to_dict()) + "\n")
