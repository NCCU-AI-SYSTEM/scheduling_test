from types import SimpleNamespace

from scripts.v4.run_e2e import ScoreContext, query_metrics

M = {"lang": "中文", "sessions": [{"weekday": 3, "start": 13, "end": 16}], "point": 3.0,
     "lmt_kind": "", "unit": "資科"}


def course(name, teacher):
    return SimpleNamespace(course=SimpleNamespace(name=name, teacher=teacher))


def make_ctx(meta, names=None, qrels=None, aspects=None):
    names = names or {cid: ("課", "師") for cid in meta}
    return ScoreContext(meta=meta, cmap={cid: course(*nt) for cid, nt in names.items()},
                        aspects=aspects or {}, qrels=qrels or {},
                        key_of={cid: (cid,) for cid in meta}, members={(cid,): [cid] for cid in meta})


def ref(**kw):
    base = {"need": "", "named_course": None, "named_teacher": None, "must": {}, "must_not": {},
            "prefs": [], "intents": ["search"]}
    return base | kw


def test_query_metrics_lookup_hit_at_rank_two():
    ctx = make_ctx({"a": M, "b": M}, names={"a": ("統計學", "王"), "b": ("藏語", "黃")})
    r = {"qid": "q1", "ref": ref(named_course="藏語", named_teacher="黃", intents=["lookup"])}
    groups, m = query_metrics(r, ["a", "b"], ctx)
    assert groups == ["ALL", "lookup"] and m["mrr"] == 0.5 and m["hit1"] == 0.0


def test_query_metrics_skips_out_of_scope():
    r = {"qid": "q2", "ref": ref(need="x", intents=["out_of_scope"])}
    assert query_metrics(r, ["a"], make_ctx({"a": M})) is None


def test_topic_with_condition_zeroes_violators():
    other = M | {"sessions": [{"weekday": 1, "start": 8, "end": 10}]}
    ctx = make_ctx({"a": M, "b": other}, qrels={"q3": {"a": 3, "b": 3}})
    r = {"qid": "q3", "ref": ref(need="資料分析", must={"weekday": [3]})}
    groups, m = query_metrics(r, ["b", "a"], ctx)
    assert groups == ["ALL", "topic", "has_cond"]
    assert m["p_cond"] == 0.5 and 0 < m["ndcg"] < 1 and m["success"] == 1.0


def test_pref_only_without_evidence_has_no_groups():
    r = {"qid": "q4", "ref": ref(prefs=[{"aspect": "workload", "want": "low"}])}
    assert query_metrics(r, ["a"], make_ctx({"a": M})) == ([], {})


def test_lookup_named_teachers_missing_counts_any_offering():
    """r193: neither named teacher teaches 統計學, so another teacher's 統計學 is the hit (2026/11/30)."""
    ctx = make_ctx({"a": M, "b": M, "c": M},
                   names={"a": ("法制史", "黃琴唐"), "b": ("統計學", "李大華"), "c": ("土耳其文史專題", "徐漢陽")})
    r = {"qid": "q9", "ref": ref(named_course="統計學", named_teacher="黃琴唐、徐漢陽", intents=["lookup"])}
    _, m = query_metrics(r, ["a", "b", "c"], ctx)
    assert m["mrr"] == 0.5


def test_lookup_one_named_teacher_offers_course():
    ctx = make_ctx({"a": M, "b": M}, names={"a": ("統計學", "李大華"), "b": ("統計學", "黃琴唐")})
    r = {"qid": "q10", "ref": ref(named_course="統計學", named_teacher="黃琴唐、徐漢陽", intents=["lookup"])}
    _, m = query_metrics(r, ["a", "b"], ctx)
    assert m["mrr"] == 0.5
