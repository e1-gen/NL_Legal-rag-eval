"""Command-Line Interface for RAG Evaluation Harness."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_eval.adapters import difc_bench
from rag_eval.adapters.difc import DEFAULT_BASE_URL, DifcClient, check_health, run_smoke
from rag_eval.dataset.schema import load_dataset
from rag_eval.runner.ablation import AblationRunner
from rag_eval.runner.gate import RegressionGate, parse_thresholds
from rag_eval.runner.report import (
    generate_ablation_markdown_table,
    generate_diff_markdown,
)
from rag_eval.synthetic import FIXTURES_PATH


def cmd_demo(args: argparse.Namespace) -> int:
    """Run end-to-end ablation demo on bundled synthetic corpus (0 API keys required)."""
    print("=" * 60)
    print("RAG Evaluation Harness — Live Multi-Pipeline Ablation Demo")
    print("=" * 60)

    samples = load_dataset(FIXTURES_PATH)
    print(f"Loaded {len(samples)} benchmark queries from bundled fixtures.\n")

    runner = AblationRunner()
    results = runner.run_standard_ablation(samples, top_k=args.top_k)

    table = generate_ablation_markdown_table(results)
    print(table)
    print()

    if args.output:
        data = {name: res.to_dict() for name, res in results.items()}
        _write_json(args.output, data)
        print(f"Ablation results saved to: {args.output}")

    return 0


def _metric_runs(data: Any) -> dict[str, tuple[str, dict[str, Any]]]:
    """Map run key -> (label, metrics dict) for flat, single-pipeline, or demo multi-pipeline JSON."""
    if not isinstance(data, dict):
        raise ValueError("results JSON must be an object")
    metrics = data.get("metrics")
    if isinstance(metrics, dict):
        return {"run": (str(data.get("pipeline_name") or "run"), metrics)}
    if data and all(isinstance(value, dict) and isinstance(value.get("metrics"), dict) for value in data.values()):
        return {
            str(key): (str(value.get("pipeline_name") or key), value["metrics"])
            for key, value in data.items()
        }
    return {"run": ("run", data)}


def _read_metric_runs(path: Path) -> dict[str, tuple[str, dict[str, Any]]]:
    return _metric_runs(json.loads(path.read_text(encoding="utf-8")))


def _diff_sections(
    base_stem: str,
    base_runs: dict[str, tuple[str, dict[str, Any]]],
    cand_stem: str,
    cand_runs: dict[str, tuple[str, dict[str, Any]]],
) -> list[str]:
    common = [key for key in base_runs if key in cand_runs]
    if not common:
        return []
    multi = not (len(base_runs) == 1 and len(cand_runs) == 1 and common == ["run"])
    sections = []
    for key in common:
        base_label, base_metrics = base_runs[key]
        cand_label, cand_metrics = cand_runs[key]
        baseline_name = f"{base_stem} ({base_label})" if multi else base_stem
        candidate_name = f"{cand_stem} ({cand_label})" if multi else cand_stem
        sections.append(
            generate_diff_markdown(
                baseline_name=baseline_name,
                baseline_metrics=base_metrics,
                candidate_name=candidate_name,
                candidate_metrics=cand_metrics,
            )
        )
    return sections


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare baseline run against candidate run and print markdown diff."""
    base_file = Path(args.baseline)
    cand_file = Path(args.candidate)

    if not base_file.exists() or not cand_file.exists():
        print("Error: Both --baseline and --candidate JSON files must exist.", file=sys.stderr)
        return 1

    try:
        base_runs = _read_metric_runs(base_file)
        cand_runs = _read_metric_runs(cand_file)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    sections = _diff_sections(base_file.stem, base_runs, cand_file.stem, cand_runs)
    if not sections:
        print("Error: No matching pipelines or runs found in baseline and candidate files.", file=sys.stderr)
        return 1

    diff_md = "\n\n".join(sections)
    print(diff_md)

    if args.markdown_out:
        _write_text(args.markdown_out, diff_md + "\n")
        print(f"\nMarkdown diff saved to: {args.markdown_out}")

    return 0


def _report_gate(runs: dict[str, tuple[str, dict[str, Any]]], rules: list[tuple[str, str, float]]) -> list[str]:
    gate = RegressionGate()
    multi = not (len(runs) == 1 and "run" in runs)
    print("CI Regression Gate Evaluation")
    print("-" * 40)
    failures: list[str] = []
    for _key, (label, metrics) in runs.items():
        check_res = gate.check_thresholds(metrics, rules)
        if multi:
            print(f"[{label}]")
        for k, v in check_res.checked_metrics.items():
            print(f"  {k}: {v:.4f}")
        failures.extend(f"[{label}] {failure}" if multi else failure for failure in check_res.failures)
    return failures


def cmd_check_gate(args: argparse.Namespace) -> int:
    """Check evaluation results against threshold criteria for CI gates."""
    run_file = Path(args.results)
    if not run_file.exists():
        print(f"Error: Results file {run_file} does not exist.", file=sys.stderr)
        return 1

    try:
        runs = _read_metric_runs(run_file)
        rules = parse_thresholds(args.thresholds)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    failures = _report_gate(runs, rules)
    if failures:
        print("\nGATE STATUS: FAILED")
        for failure in failures:
            print(f"  ❌ {failure}")
        return 2

    print("\nGATE STATUS: PASSED 🟢")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate a JSONL evaluation dataset."""
    path = Path(args.dataset)
    if not path.exists():
        print(f"Error: Dataset {path} not found.", file=sys.stderr)
        return 1

    try:
        samples = load_dataset(path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Error: Invalid dataset {path}: {exc}", file=sys.stderr)
        return 1
    print(f"Dataset valid! Loaded {len(samples)} sample(s).")
    categories = set(s.category for s in samples)
    print(f"Categories ({len(categories)}): {', '.join(sorted(categories))}")
    return 0


def _write_json(path: str, data: object) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_text(path: str, text: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cmd_difc_smoke(args: argparse.Namespace) -> int:
    """Check DIFC API health and ask one question, recording a blocker instead of raising."""
    client = DifcClient(args.url, timeout=args.timeout)
    result = run_smoke(client, args.question)
    result["generated_at"] = _now_iso()
    if args.output:
        _write_json(args.output, result)
    state = "ok" if result["ok"] else "blocked"
    print(f"DIFC smoke: {state} | url={result['url']} | health_ok={result['health_ok']}")
    error = result.get("error")
    if error:
        print(f"error: status={error.get('status')} detail={error.get('detail')}")
    if args.output:
        print(f"Saved: {args.output}")
    return 0 if result["ok"] else 2


def _eval_config(args: argparse.Namespace, config: difc_bench.DifcBenchmarkConfig):
    changes = {}
    if args.url:
        changes["base_url"] = args.url.rstrip("/")
    if args.timeout is not None:
        changes["timeout_sec"] = float(args.timeout)
    if args.threshold is not None:
        changes["groundedness_threshold"] = float(args.threshold)
    return replace(config, **changes) if changes else config


def _eval_samples(args: argparse.Namespace, config: difc_bench.DifcBenchmarkConfig):
    path = Path(args.questions) if args.questions else config.questions_path
    expected = None if args.questions else config.expected_questions
    samples = difc_bench.load_questions(path, expected_count=expected)
    return difc_bench.select_sample(samples, args.sample, seed=args.seed)


def _progress_callback(quiet: bool):
    if quiet:
        return None

    def report(index: int, total: int) -> None:
        if (index + 1) % 10 == 0 or index + 1 == total:
            print(f"progress: {index + 1}/{total}", file=sys.stderr)

    return report


def cmd_difc_eval(args: argparse.Namespace) -> int:
    """Run the DIFC benchmark config through the connector and save JSON/Markdown artifacts."""
    try:
        config = _eval_config(args, difc_bench.load_config(args.config))
        samples = _eval_samples(args, config)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    client = DifcClient(config.base_url, timeout=config.timeout_sec)
    result = difc_bench.run_benchmark(
        client,
        samples,
        config,
        session_prefix=args.session_prefix,
        progress=_progress_callback(args.quiet),
    )
    result["health"] = check_health(client)
    markdown = difc_bench.render_markdown(result)
    if args.output:
        _write_json(args.output, result)
        print(f"Saved: {args.output}")
    if args.markdown_out:
        _write_text(args.markdown_out, markdown)
        print(f"Markdown: {args.markdown_out}")
    print(markdown)
    return 0 if result["metrics"]["failed"] == 0 else 2


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got '{raw}'") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got '{raw}'")
    return value


def _positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number, got '{raw}'") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got '{raw}'")
    return value


def _unit_interval(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number in 0..1, got '{raw}'") from None
    if not math.isfinite(value) or value < 0 or value > 1:
        raise argparse.ArgumentTypeError(f"expected a number in 0..1, got '{raw}'")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-eval",
        description="Production RAG Evaluation and Benchmarking Framework",
    )
    sub = parser.add_subparsers(dest="command")

    # demo
    p_demo = sub.add_parser("demo", help="Run ablation study on synthetic mini-corpus")
    p_demo.add_argument("--top-k", type=_positive_int, default=5, help="Top-K documents to retrieve")
    p_demo.add_argument("--output", "-o", help="Optional path to save JSON results")

    # compare
    p_comp = sub.add_parser("compare", help="Compare two evaluation runs with Markdown diff")
    p_comp.add_argument("--baseline", "-b", required=True, help="Baseline JSON run file")
    p_comp.add_argument("--candidate", "-c", required=True, help="Candidate JSON run file")
    p_comp.add_argument("--markdown-out", help="Path to write Markdown diff report")

    # check-gate
    p_gate = sub.add_parser("check-gate", help="Verify CI quality gate thresholds")
    p_gate.add_argument("--results", "-r", required=True, help="JSON results file to verify")
    p_gate.add_argument("--thresholds", "-t", required=True, help="Comma-separated rules (e.g. 'recall@5>=0.80,mrr>=0.65')")

    # validate
    p_val = sub.add_parser("validate", help="Validate JSONL dataset schema")
    p_val.add_argument("dataset", help="Path to JSONL dataset")

    # difc-smoke
    p_smoke = sub.add_parser("difc-smoke", help="Check DIFC API health and ask one smoke question")
    p_smoke.add_argument("--url", default=DEFAULT_BASE_URL, help="DIFC API base URL")
    p_smoke.add_argument("--question", default="What is the limitation period for a DIFC Court claim?")
    p_smoke.add_argument("--timeout", type=_positive_float, default=120.0)
    p_smoke.add_argument("--output", "-o", help="Optional path to save the smoke JSON artifact")

    # difc-eval
    p_eval = sub.add_parser("difc-eval", help="Run the DIFC questions_phase2 benchmark")
    p_eval.add_argument("--config", "-c", required=True, help="DIFC benchmark config JSON")
    p_eval.add_argument("--questions", help="Override the questions JSON path")
    p_eval.add_argument("--url", help="Override the DIFC API base URL")
    p_eval.add_argument("--timeout", type=_positive_float, help="Override per-question timeout in seconds")
    p_eval.add_argument("--threshold", type=_unit_interval, help="Override groundedness threshold (0..1)")
    p_eval.add_argument("--sample", type=_positive_int, help="Evaluate a deterministic sample of N questions")
    p_eval.add_argument("--seed", type=int, default=0, help="Sample seed")
    p_eval.add_argument("--session-prefix", default="difc-eval", help="Prefix for per-question session_id")
    p_eval.add_argument("--quiet", action="store_true", help="Suppress progress output on stderr")
    p_eval.add_argument("--output", "-o", help="Path to save the result JSON artifact")
    p_eval.add_argument("--markdown-out", help="Path to save the Markdown report")

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    commands = {
        "demo": cmd_demo,
        "compare": cmd_compare,
        "check-gate": cmd_check_gate,
        "validate": cmd_validate,
        "difc-smoke": cmd_difc_smoke,
        "difc-eval": cmd_difc_eval,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
