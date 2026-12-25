"""Fast cold-audit/regression gate for the public repository contract."""
from __future__ import annotations

import json
import re
from pathlib import Path

from rag_eval.adapters import inspect_ai
from rag_eval.cli import main
from rag_eval.metrics.generation import token_groundedness_ratio

REPO = Path(__file__).resolve().parents[1]


def _write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_license_and_project_metadata_are_not_placeholders():
    license_text = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 Ihor Butenko (e1-gen)" in license_text
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "Ihor Butenko (e1-gen)"' in pyproject
    assert "fixtures.jsonl" in pyproject


def test_readme_commands_exist_in_the_cli():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for command in ("demo", "compare", "check-gate", "validate", "difc-smoke", "difc-eval"):
        assert f"rag-eval {command}" in readme


def test_demo_output_works_with_check_gate_and_compare(tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    assert main(["demo", "--top-k", "5", "--output", str(baseline)]) == 0
    assert main(["check-gate", "--results", str(baseline), "--thresholds", "recall@5>=0.80,mrr>=0.70"]) == 0

    data = json.loads(baseline.read_text(encoding="utf-8"))
    first_pipeline = next(iter(data))
    data[first_pipeline]["metrics"]["recall_at_5"] = 0.5
    _write_json(candidate, data)

    capsys.readouterr()
    assert main(["compare", "--baseline", str(baseline), "--candidate", str(candidate)]) == 0
    output = capsys.readouterr().out
    assert "Recall@5" in output and "0.5000" in output
    assert main(["check-gate", "--results", str(candidate), "--thresholds", "recall@5>=0.80"]) == 2


def test_demo_and_compare_create_missing_output_directories(tmp_path):
    out = tmp_path / "nested" / "run.json"
    assert main(["demo", "--top-k", "5", "--output", str(out)]) == 0
    assert out.is_file()
    diff = tmp_path / "reports" / "diff.md"
    assert main(["compare", "-b", str(out), "-c", str(out), "--markdown-out", str(diff)]) == 0
    assert diff.is_file()


def test_cli_reports_malformed_inputs_instead_of_tracebacks(tmp_path, capsys):
    bad_dataset = tmp_path / "bad.jsonl"
    bad_dataset.write_text("{bad", encoding="utf-8")
    assert main(["validate", str(bad_dataset)]) == 1
    assert "Error" in capsys.readouterr().err

    results = _write_json(tmp_path / "run.json", {"recall_at_5": 1.0})
    capsys.readouterr()
    assert main(["check-gate", "--results", str(results), "--thresholds", "recall@5=>=0.8"]) == 1
    assert "Error" in capsys.readouterr().err

    broken_json = tmp_path / "broken.json"
    broken_json.write_text("{bad", encoding="utf-8")
    capsys.readouterr()
    assert main(["compare", "-b", str(broken_json), "-c", str(results)]) == 1
    assert "Error" in capsys.readouterr().err


def test_trajectory_steps_cannot_be_overwritten_by_metadata():
    row = inspect_ai.inspect_sample(
        "case:1",
        "q",
        steps=[{"run": 1}],
        metadata={"steps": [{"wrong": True}], "kind": "case"},
    )
    assert row["metadata"]["steps"] == [{"run": 1}]
    assert row["metadata"]["kind"] == "case"


def test_empty_answer_is_not_fully_grounded():
    assert token_groundedness_ratio("", "any context") == 0.0
    assert token_groundedness_ratio("the and a", "any context") == 0.0


def test_public_snapshot_has_no_secret_shapes_or_internal_markers():
    patterns = (
        r"\bsk-[A-Za-z0-9]{10,}",
        r"\bAKIA[0-9A-Z]{12,}",
        r"\b(?:10|192\.168|172\.(?:1[6-9]|2[0-9]|3[01]))\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
        "/" + "home/" + "dev/",
        "/" + "tmp/" + "opencode/",
        "E1" + "GEN-" + r"\d+",
        "BEGIN " + r"(?:RSA |EC |OPENSSH )?" + "PRIVATE KEY",
    )
    scanned = 0
    for path in REPO.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(REPO)
        if any(part in {".git", "__pycache__", ".pytest_cache", ".metrics"} for part in relative.parts):
            continue
        if relative.as_posix() == "tests/test_cold_audit.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        for pattern in patterns:
            assert not re.search(pattern, text), f"{pattern} matched in {relative}"
    assert scanned > 0
