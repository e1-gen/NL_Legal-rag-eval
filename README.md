# RAG Evaluation Harness

**Production Evaluation, Benchmarking & CI Regression Framework for Retrieval-Augmented Generation**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

A modular Python framework for benchmarking RAG pipelines, measuring retrieval fidelity, evaluating generated answers, and gating regressions in continuous integration.

---

## Architecture

```
                       Evaluation Dataset (JSONL)
                                  │
                                  ▼
                     Ablation Runner (Multi-Stage)
                                  │
            ┌─────────────────────┼─────────────────────┐
            ▼                     ▼                     ▼
       BM25 Lexical         Dense Vector           Hybrid (RRF)
            │                     │                     │
            └─────────────────────┬─────────────────────┘
                                  ▼
                       Reranker
                                  │
            ┌─────────────────────┴─────────────────────┐
            ▼                                           ▼
   Retrieval Metrics                             Answer Evaluator
   - Recall@k, Precision@k                       - Exact Match & Token F1
   - MRR (Mean Reciprocal Rank)                  - Groundedness Ratio
   - NDCG@k                                      - Citation Validation
   - Citation Hit Rate@k                         - LLM-as-a-Judge Adapter
            │                                           │
            └─────────────────────┬─────────────────────┘
                                  ▼
                     CI Gate & Markdown Diff Report
```

---

## Core Capabilities

1. **Standardized Dataset Schema (`JSONL`)**:
   - Supports query, category, ground truth answers, expected citation IDs, and metadata tags.
2. **Comprehensive Retrieval Metrics**:
   - `Recall@k`, `Precision@k`, `MRR`, `NDCG@k`, and `Citation Hit Rate@k`.
3. **Deterministic & LLM Evaluation**:
   - Lexical Exact Match and Token F1 overlap.
   - Groundedness ratio scoring against retrieved contexts.
   - Citation integrity check (verifying cited doc tags exist in retrieved contexts).
   - Pluggable OpenAI-compatible LLM-as-a-Judge adapter with offline fallback mode.
4. **Multi-Strategy Ablation**:
   - Compare BM25, Dense embeddings, Hybrid (Reciprocal Rank Fusion), and Re-ranking in a single command.
5. **CI Regression Gate**:
   - Enforce quality criteria via thresholds (e.g., `--thresholds "recall@5>=0.80,mrr>=0.70"`).
   - Compare candidate runs against production baselines with Delta markdown diffs.
6. **Multi-Run Stability (`rag_eval.metrics.stability`)**
   - `Pass@k` vs `Pass^k` (Adobe methodology) and the gap `Pass@k − Pass^k` over repeated runs of the same cases.
   - `planner_drift`: did the planner repeat its search queries — count, wording, acts and articles (pairwise Jaccard).
   - `autopsy`: the first broken pipeline stage of a failed case (`timeout`, `plan`, `retrieval`, `refusal`, `synthesis`, `grounding`).
7. **Inspect AI Export (`rag_eval.adapters.inspect_ai`)**
   - A JSONL dataset with the trajectory in `metadata.steps`; no dependency on `inspect_ai` and no metric copied.
8. **Zero-Dependency Built-in Demo**:
   - Bundles a 15-document synthetic technical corpus and 12 curated benchmark queries.
   - Runs out of the box with zero external API keys or vector databases.

---

## Quickstart

### Installation

```bash
git clone https://github.com/e1-gen/NL_Legal-rag-eval.git
cd NL_Legal-rag-eval
pip install -e .
```

### Run Instant Ablation Demo

Run all retrieval pipelines on the bundled corpus:

```bash
rag-eval demo --top-k 5 --output benchmark_results.json
```

Output:

```markdown
| Pipeline | Recall@1 | Recall@5 | MRR | NDCG@5 | Citation Hit@5 | Token F1 | Groundedness | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.323 | 1.000 | 0.1 |
| Dense | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.323 | 1.000 | 0.1 |
| Hybrid (RRF) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.323 | 1.000 | 0.3 |
| Hybrid + Rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.323 | 1.000 | 0.3 |
```

(Latencies are wall-clock timings and vary per machine.)

### Compare Candidate vs Baseline

```bash
rag-eval compare --baseline prod_run.json --candidate candidate_run.json --markdown-out diff.md
```

### Enforce CI Quality Gate

```bash
rag-eval check-gate --results benchmark_results.json --thresholds "recall@5>=0.80,mrr>=0.70"
```

`check-gate` and `compare` accept flat metric JSON, a single pipeline result (`{"metrics": ...}`),
or the multi-pipeline JSON written by `demo --output` (all pipelines are checked/compared).

---

## DIFC Benchmark (`questions_phase2.json`)

`rag_eval.adapters.difc` is the HTTP seam to the DIFC API (`POST /api/ask`; base URL from `--url` or the `RAG_API_URL` environment variable, default `http://localhost:8000`), and
`rag_eval.adapters.difc_bench` evaluates the 900-question Phase 2 benchmark configured by
`benchmarks/difc_questions_phase2.json` without gold answers: refusal/abstention, groundedness of the
answer in returned quotes (hallucination proxy), citation coverage/validity against retrieved pages,
answer-type shape and latency p50/p95. The config expects a `benchmarks/questions_phase2.json` file
(`id`/`question`/`answer_type`, 900 questions) that is not bundled in this repository — pass it via
`--questions /path/to/questions_phase2.json` or place it next to the config. A blocked live API is
recorded as `status: blocked` with the error summary instead of being hidden.

```bash
# health + one live question
rag-eval difc-smoke --url http://localhost:8000 --output smoke.json
# full benchmark (--sample N --seed S for a deterministic subset)
rag-eval difc-eval --config benchmarks/difc_questions_phase2.json \
  --output baseline.json --markdown-out baseline.md
```

## Dataset Format

Datasets are stored as JSON Lines (`.jsonl`):

```json
{
  "query_id": "q01",
  "query": "How does Raft elect a leader?",
  "category": "distributed_consensus",
  "ground_truth_answers": ["Raft elects a leader using randomized election timers."],
  "ground_truth_citations": ["doc_raft_01"],
  "metadata": {"difficulty": "easy"}
}
```

Validate any dataset with:

```bash
rag-eval validate dataset.jsonl
```

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

---

## License

Licensed under the [MIT License](LICENSE).
