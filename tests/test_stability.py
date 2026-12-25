"""Multi-run stability — Pass@k vs Pass^k, planner drift, autopsy (Adobe methodology)."""
from __future__ import annotations

import pytest

from rag_eval.metrics import stability


def plan(*queries, acts=(), articles=(), status="ok"):
    return stability.PlanRun(queries=tuple(queries), acts=tuple(acts), articles=tuple(articles), status=status)


def test_pass_at_k_is_solved_once_out_of_three_and_pass_pow_k_is_solved_every_time():
    outcomes = {"a": (True, True, True), "b": (True, True, False), "c": (True, False, False), "d": (False, False, False)}
    assert stability.pass_at_k(outcomes, 3) == 0.75
    assert stability.pass_pow_k(outcomes, 3) == 0.25
    row = stability.stability_report(outcomes, 3)
    assert row.gap == 0.5
    assert row.solved_any == 3 and row.solved_all == 1
    assert row.unstable == ("b", "c")
    assert row.never_solved == ("d",)


def test_a_case_with_fewer_observed_runs_than_k_is_skipped_not_counted_as_a_miss():
    outcomes = {"a": (True, True, True, True), "b": (True, False), "c": (True, True, True)}
    row = stability.stability_report(outcomes, 3)
    assert row.cases == 2 and row.skipped == 1
    assert row.pass_at_k == 1.0 and row.pass_pow_k == 1.0
    assert row.gap == 0.0


def test_k_equals_one_makes_the_two_metrics_the_same_number():
    outcomes = {"a": (True,), "b": (False,), "c": (True,)}
    assert stability.pass_at_k(outcomes, 1) == stability.pass_pow_k(outcomes, 1) == 2 / 3
    assert stability.stability_report(outcomes, 1).gap == 0.0


def test_k_below_one_is_refused_and_an_empty_set_reports_no_number_instead_of_zero():
    with pytest.raises(ValueError):
        stability.stability_report({"a": (True,)}, 0)
    row = stability.stability_report({}, 3)
    assert row.cases == 0 and row.pass_at_k is None and row.pass_pow_k is None and row.gap is None


def test_jaccard_two_empty_sets_are_identical_and_a_partial_overlap_is_measured_on_the_union():
    assert stability.jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert stability.jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert stability.jaccard({"a"}, {"b"}) == 0.0
    assert stability.jaccard(set(), set()) == 1.0
    assert stability.jaccard({"a"}, set()) == 0.0


def test_a_planner_that_lists_two_articles_then_one_is_unstable_even_when_every_run_answers():
    stable = [plan("article 257"), plan("article 257"), plan("article 257")]
    row = stability.planner_drift(stable)
    assert row["size_stable"] is True and row["unstable"] is False
    assert row["sizes"] == [1, 1, 1] and row["queries_jaccard"]["min"] == 1.0
    assert row["core"] == ["article 257"]

    drifting = [plan("article 257"), plan("article 257"), plan("article 256", "article 257")]
    row = stability.planner_drift(drifting)
    assert row["size_stable"] is False and row["unstable"] is True
    assert row["sizes"] == [1, 1, 2]
    assert row["queries_jaccard"]["min"] == pytest.approx(0.5)
    assert row["core"] == ["article 257"] and row["union"] == 2

    replaced = [plan("article 257"), plan("article 256")]
    row = stability.planner_drift(replaced)
    assert row["size_stable"] is True and row["unstable"] is True
    assert row["queries_jaccard"]["min"] == 0.0 and row["core"] == []


def test_the_act_set_is_compared_apart_from_the_query_wording():
    same = [plan("q one", acts=("statute-15",)), plan("q two", acts=("statute-15",))]
    assert stability.planner_drift(same)["acts_jaccard"]["min"] == 1.0
    moving = [plan("q", acts=("statute-15",)), plan("q", acts=("statute-10",))]
    row = stability.planner_drift(moving)
    assert row["acts_jaccard"]["min"] == 0.0 and row["queries_jaccard"]["min"] == 1.0


def test_drift_summary_names_the_cases_the_planner_did_not_repeat():
    drifts = {"stable": stability.planner_drift([plan("a"), plan("a")]),
              "moved": stability.planner_drift([plan("a"), plan("b")]),
              "count": stability.planner_drift([plan("a"), plan("a", "b")])}
    summary = stability.drift_summary(drifts)
    assert summary["cases"] == 3 and summary["stable"] == 1
    assert summary["unstable"] == ["count", "moved"]
    assert summary["size_mismatch"] == ["count"]


def test_autopsy_names_the_first_broken_stage_in_pipeline_order():
    ok = {step: True for step in stability.STEPS}
    assert stability.autopsy(ok) is None
    assert stability.autopsy({**ok, "timeout": False, "plan": False}) == "timeout"
    assert stability.autopsy({**ok, "retrieval": False, "grounding": False}) == "retrieval"
    assert stability.autopsy({**ok, "refusal": False, "synthesis": False}) == "refusal"
    assert stability.autopsy({**ok, "grounding": False}) == "grounding"
    assert stability.autopsy({"timeout": True}) is None


def test_reworded_queries_with_the_same_content_words_are_not_planner_drift():
    first = stability.PlanRun(queries=("article 257: general limitation period",),
                              tokens=("257", "general", "limitation", "period"), articles=("statute-15:257",))
    second = stability.PlanRun(queries=("what is the general limitation period — article 257",),
                               tokens=("257", "general", "limitation", "period"), articles=("statute-15:257",))
    row = stability.planner_drift([first, second])
    assert row["queries_jaccard"]["min"] == 0.0
    assert row["tokens_jaccard"]["min"] == 1.0  # same content tokens after rewording
    assert row["articles_jaccard"]["min"] == 1.0 and row["unstable"] is False


def test_tokens_let_the_same_plan_survive_a_rewording_and_a_changed_article_is_still_drift():
    same = [stability.PlanRun(queries=("a",), tokens=("257", "period"), articles=("statute-15:257",)),
            stability.PlanRun(queries=("b",), tokens=("257", "period"), articles=("statute-15:257",))]
    assert stability.planner_drift(same)["unstable"] is False
    moved = same + [stability.PlanRun(queries=("c",), tokens=("256", "period"), articles=("statute-15:256",))]
    row = stability.planner_drift(moved)
    assert row["unstable"] is True and row["tokens_jaccard"]["min"] < 1.0


def test_an_act_that_changes_between_runs_is_drift_even_with_one_identical_query():
    plans = [stability.PlanRun(queries=("q",), acts=("statute-15",)),
             stability.PlanRun(queries=("q",), acts=("statute-10",))]
    row = stability.planner_drift(plans)
    assert row["queries_jaccard"]["min"] == 1.0 and row["acts_jaccard"]["min"] == 0.0
    assert row["unstable"] is True


def test_changed_queries_or_tokens_are_drift_even_when_acts_and_articles_repeat():
    with_tokens = [
        stability.PlanRun(queries=("a",), tokens=("257",), acts=("statute-15",), articles=("art-1",)),
        stability.PlanRun(queries=("b",), tokens=("256",), acts=("statute-15",), articles=("art-1",)),
    ]
    row = stability.planner_drift(with_tokens)
    assert row["tokens_jaccard"]["min"] == 0.0 and row["unstable"] is True

    without_tokens = [
        stability.PlanRun(queries=("article 257",), acts=("statute-15",)),
        stability.PlanRun(queries=("article 256",), acts=("statute-15",)),
    ]
    assert stability.planner_drift(without_tokens)["unstable"] is True
