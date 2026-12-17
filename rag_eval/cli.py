"""Command-Line Interface for RAG Evaluation Harness."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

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
        out_path = Path(args.output)
        data = {name: res.to_dict() for name, res in results.items()}
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Ablation results saved to: {out_path}")

    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare baseline run against candidate run and print markdown diff."""
    base_file = Path(args.baseline)
    cand_file = Path(args.candidate)

    if not base_file.exists() or not cand_file.exists():
        print("Error: Both --baseline and --candidate JSON files must exist.", file=sys.stderr)
        return 1

    base_data = json.loads(base_file.read_text(encoding="utf-8"))
    cand_data = json.loads(cand_file.read_text(encoding="utf-8"))

    # Extract metrics dict if full PipelineRunResult structure
    b_metrics = base_data.get("metrics", base_data)
    c_metrics = cand_data.get("metrics", cand_data)

    diff_md = generate_diff_markdown(
        baseline_name=base_file.stem,
        baseline_metrics=b_metrics,
        candidate_name=cand_file.stem,
        candidate_metrics=c_metrics,
    )
    print(diff_md)

    if args.markdown_out:
        Path(args.markdown_out).write_text(diff_md + "\n", encoding="utf-8")
        print(f"\nMarkdown diff saved to: {args.markdown_out}")

    return 0


def cmd_check_gate(args: argparse.Namespace) -> int:
    """Check evaluation results against threshold criteria for CI gates."""
    run_file = Path(args.results)
    if not run_file.exists():
        print(f"Error: Results file {run_file} does not exist.", file=sys.stderr)
        return 1

    data = json.loads(run_file.read_text(encoding="utf-8"))
    metrics = data.get("metrics", data)

    gate = RegressionGate()
    rules = parse_thresholds(args.thresholds)
    check_res = gate.check_thresholds(metrics, rules)

    print("CI Regression Gate Evaluation")
    print("-" * 40)
    for k, v in check_res.checked_metrics.items():
        print(f"  {k}: {v:.4f}")

    if not check_res.passed:
        print("\nGATE STATUS: FAILED")
        for f in check_res.failures:
            print(f"  ❌ {f}")
        return 2

    print("\nGATE STATUS: PASSED 🟢")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate a JSONL evaluation dataset."""
    path = Path(args.dataset)
    if not path.exists():
        print(f"Error: Dataset {path} not found.", file=sys.stderr)
        return 1

    samples = load_dataset(path)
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
    config = _eval_config(args, difc_bench.load_config(args.config))
    samples = _eval_samples(args, config)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-eval",
        description="Production RAG Evaluation and Benchmarking Framework",
    )
    sub = parser.add_subparsers(dest="command")

    # demo
    p_demo = sub.add_parser("demo", help="Run ablation study on synthetic mini-corpus")
    p_demo.add_argument("--top-k", type=int, default=5, help="Top-K documents to retrieve")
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
    p_smoke.add_argument("--timeout", type=float, default=120.0)
    p_smoke.add_argument("--output", "-o", help="Optional path to save the smoke JSON artifact")

    # difc-eval
    p_eval = sub.add_parser("difc-eval", help="Run the DIFC questions_phase2 benchmark")
    p_eval.add_argument("--config", "-c", required=True, help="DIFC benchmark config JSON")
    p_eval.add_argument("--questions", help="Override the questions JSON path")
    p_eval.add_argument("--url", help="Override the DIFC API base URL")
    p_eval.add_argument("--timeout", type=float, help="Override per-question timeout in seconds")
    p_eval.add_argument("--threshold", type=float, help="Override groundedness threshold (0..1)")
    p_eval.add_argument("--sample", type=int, help="Evaluate a deterministic sample of N questions")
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
