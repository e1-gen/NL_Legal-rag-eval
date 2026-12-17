"""Inspect AI (MIT) dataset export — the trajectory only, the metrics stay in the harness."""
from __future__ import annotations

import json

from rag_eval.adapters import inspect_ai


def test_a_sample_is_an_inspect_row_with_the_trajectory_in_metadata():
    row = inspect_ai.inspect_sample("case:01", "q", target=["doc:1"],
                                    steps=[{"run": 1, "plan": {"queries_count": 1}}], metadata={"kind": "case"})
    assert row["id"] == "case:01" and row["input"] == "q" and row["target"] == ["doc:1"]
    assert row["metadata"]["steps"][0]["plan"]["queries_count"] == 1
    assert row["metadata"]["kind"] == "case"
    assert "target" not in inspect_ai.inspect_sample("refusal", "q")


def test_the_export_is_plain_jsonl_that_inspect_can_load_without_this_package(tmp_path):
    path = tmp_path / "nested" / "inspect_export.jsonl"
    written = inspect_ai.write_jsonl([inspect_ai.inspect_sample("a", "q1"), inspect_ai.inspect_sample("b", "q2")], path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert written == len(rows) == 2
    assert [row["id"] for row in rows] == ["a", "b"]
    assert all("metrics" not in row for row in rows)
