"""Cached plan rows drop assessment conditions (sanitize strips the key); the run stage must
re-derive them from the query the way plan() does, or the R-set never exercises the filter."""

from scripts.v4.run_e2e import with_query_assessment
from scripts.v5.make_plans import plan_row
from src.v4.planner import Plan, with_assessment


def test_cached_plan_loses_assessment_without_restore():
    live = with_assessment(Plan(need="統計"), "統計課，不要期中考，要有小考")
    cached = Plan.from_dict(plan_row("q1", live))
    assert live.assess_must == ("小考",) and live.assess_not == ("期中考",)
    assert cached.assess_must == () and cached.assess_not == ()


def test_restore_rederives_assessment_from_query():
    cached = {"q1": Plan(need="統計"), "q2": Plan(need="會計")}
    rows = [{"qid": "q1", "query": "統計課，不要期中考，要有小考"}, {"qid": "q2", "query": "會計學推薦"}]
    out = with_query_assessment(cached, rows)
    assert out["q1"].assess_must == ("小考",) and out["q1"].assess_not == ("期中考",)
    assert out["q2"].assess_must == () and out["q2"].assess_not == ()
    assert cached["q1"].assess_must == ()  # input left unchanged
