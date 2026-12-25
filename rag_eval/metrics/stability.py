"""Multi-run stability: Pass@k vs Pass^k (Adobe methodology) and the drift of the search planner.

One run of a model-driven RAG is a sample, not a fact. A case solved in two runs of three has **Pass@3 = 1** — it can be
solved — and **Pass^3 = 0** — it is not solved every time. The gap `Pass@k − Pass^k` is the share of cases whose result
depends on the draw rather than on the system, so it is the number to shrink, not the single-run average.

`planner_drift` measures the other half of the same problem: whether the planner wrote the same number and the same set
of search queries in every run. A query set that moves between runs makes one run's score meaningless even when every
run is scored correctly, and it says which case to open first.

The metrics here are pure: no corpus, no model, no network. The caller hands in per-run flags and per-run plans.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

# Pipeline order of a failed case. `autopsy` returns the first stage that broke, because a later stage cannot be
# blamed for what an earlier one did not deliver.
STEPS = ("timeout", "plan", "retrieval", "refusal", "synthesis", "grounding")


def _first_k(flags: Sequence[bool], k: int) -> tuple[bool, ...]:
    return tuple(bool(flag) for flag in flags[:k])


def _measured(outcomes: Mapping[str, Sequence[bool]], k: int) -> dict[str, tuple[bool, ...]]:
    if k < 1:
        raise ValueError("k must be at least 1")
    return {case_id: _first_k(flags, k) for case_id, flags in outcomes.items() if len(flags) >= k}


def pass_at_k(outcomes: Mapping[str, Sequence[bool]], k: int) -> float | None:
    """Share of cases solved in at least one of their first k runs; None when no case has k runs."""
    measured = _measured(outcomes, k)
    return sum(any(flags) for flags in measured.values()) / len(measured) if measured else None


def pass_pow_k(outcomes: Mapping[str, Sequence[bool]], k: int) -> float | None:
    """Share of cases solved in every one of their first k runs; None when no case has k runs."""
    measured = _measured(outcomes, k)
    return sum(all(flags) for flags in measured.values()) / len(measured) if measured else None


@dataclass(frozen=True)
class Stability:
    k: int
    cases: int
    skipped: int
    pass_at_k: float | None
    pass_pow_k: float | None
    gap: float | None
    solved_any: int
    solved_all: int
    unstable: tuple[str, ...]
    never_solved: tuple[str, ...]


def stability_report(outcomes: Mapping[str, Sequence[bool]], k: int) -> Stability:
    """Both numbers, their gap, and the case names behind the gap (sorted, so two reports compare line by line)."""
    measured = _measured(outcomes, k)
    at_k = sum(any(flags) for flags in measured.values()) / len(measured) if measured else None
    every = sum(all(flags) for flags in measured.values()) / len(measured) if measured else None
    unstable = tuple(sorted(case for case, flags in measured.items() if any(flags) and not all(flags)))
    never = tuple(sorted(case for case, flags in measured.items() if not any(flags)))
    return Stability(k=k, cases=len(measured), skipped=len(outcomes) - len(measured),
                     pass_at_k=at_k, pass_pow_k=every,
                     gap=(at_k - every) if at_k is not None and every is not None else None,
                     solved_any=sum(any(flags) for flags in measured.values()),
                     solved_all=sum(all(flags) for flags in measured.values()),
                     unstable=unstable, never_solved=never)


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    """|A∩B| / |A∪B|. Two empty sets are identical (1.0), not incomparable: «no query» is a plan too."""
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class PlanRun:
    """What one run's planner produced, normalized by the caller: queries, content tokens, acts, articles.

    `tokens` is what the drift is judged on when the caller supplies it: a re-worded query that names the same norms is
    not a new plan, and exact wording alone marks almost every LLM plan as drifted. Without tokens the queries are used.
    """
    queries: tuple[str, ...] = ()
    acts: tuple[str, ...] = ()
    articles: tuple[str, ...] = ()
    status: str = "ok"
    tokens: tuple[str, ...] = ()


def _pairwise(values: Sequence[Iterable[str]]) -> dict:
    pairs = [(jaccard(values[i], values[j]), i, j)
             for i in range(len(values)) for j in range(i + 1, len(values))]
    if not pairs:
        return {"min": None, "mean": None, "pairs": 0}
    return {"min": min(score for score, _, _ in pairs),
            "mean": sum(score for score, _, _ in pairs) / len(pairs),
            "pairs": len(pairs)}


def _common(sets: Sequence[Iterable[str]]) -> list[str]:
    common = set(sets[0]) if sets else set()
    for item in sets[1:]:
        common &= set(item)
    return sorted(common)


def planner_drift(plans: Sequence[PlanRun]) -> dict:
    """Did the planner repeat itself: the count and the composition of its search queries between runs.

    `size_stable` — the same number of queries every run; `queries_jaccard`/`acts_jaccard`/`articles_jaccard` — the
    pairwise Jaccard of the sets (min and mean) over the wording, the acts and the articles named; `core` — the queries
    that stood in every run; `unstable` — a changed count OR a changed query set.
    """
    queries = [p.queries for p in plans]
    sizes = [len(q) for q in queries]
    size_stable = len(set(sizes)) <= 1
    by_query = _pairwise(queries)
    by_tokens = _pairwise([p.tokens or p.queries for p in plans])
    by_act = _pairwise([p.acts for p in plans])
    by_article = _pairwise([p.articles for p in plans])
    # Composition = the norms the plan reaches for. With no act/article given, the caller's own query/token set is it;
    # with acts/articles, the query/token set is still checked so changed queries cannot hide behind stable acts.
    effective_queries = [p.tokens or p.queries for p in plans]
    groups = [effective_queries]
    if any(p.acts or p.articles for p in plans):
        groups.extend(([p.acts for p in plans], [p.articles for p in plans]))
    moved = [pair["min"] for group in groups for pair in [_pairwise(group)]
             if pair["min"] is not None and pair["min"] < 1.0]
    unstable = not size_stable or bool(moved)
    return {"runs": len(plans), "sizes": sizes, "size_stable": size_stable,
            "queries_jaccard": by_query, "tokens_jaccard": by_tokens,
            "acts_jaccard": by_act, "articles_jaccard": by_article,
            "union": len(set().union(*queries)) if queries else 0, "core": _common(queries),
            "unstable": unstable, "statuses": sorted({p.status for p in plans})}


def drift_summary(drifts: Mapping[str, Mapping]) -> dict:
    """The case list behind `planner_drift` for a whole bench: stable, moved, count-changed."""
    unstable = sorted(case for case, row in drifts.items() if row.get("unstable"))
    size_mismatch = sorted(case for case, row in drifts.items() if not row.get("size_stable"))
    return {"cases": len(drifts), "stable": len(drifts) - len(unstable),
            "unstable": unstable, "size_mismatch": size_mismatch}


def autopsy(checks: Mapping[str, bool]) -> str | None:
    """The first stage whose check is explicitly False, in `STEPS` order; None when every given check passed."""
    for step in STEPS:
        if checks.get(step) is False:
            return step
    return None
