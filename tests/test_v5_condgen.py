from types import SimpleNamespace

from src.eval.conditions import satisfies
from src.v5.condgen import period_code, sample_specs
from src.v5.slots import extract


def course(day, start, end, lang="中文", point=3.0, lmt="", unit="法律三", kind="選"):
    return SimpleNamespace(meta={"sessions": [{"weekday": day, "start": start, "end": end}], "lang": lang,
                                 "point": point, "lmt_kind": lmt, "unit": unit, "kind": kind})


CATALOG = [course(d, s, s + 3, lang, p, lmt, unit)
           for d in range(1, 6) for s in (8, 10, 13, 15, 18)
           for lang in ("中文", "英文") for p in (2.0, 3.0)
           for lmt, unit in (("", "法律三"), ("社會通識", "通識"), ("人文通識", "會計二"))]


def test_period_code_round_trips_through_rules():
    assert period_code(13, 16) == "D56" and period_code(18, 21) == "EFG" and period_code(8, 10) == "12"
    assert extract(f"三 {period_code(13, 16)} 有什麼課").must == {"weekday": [3], "hour_range": [13, 16]}


def test_specs_have_matches_and_ids():
    specs = sample_specs(CATALOG, ["行銷", "心理學"], min_match=3,
                         strata={"neg_time": 5, "period_code": 5, "lang": 5, "unit": 5, "self_distractor": 3})
    assert len(specs) == 23 and len({s.sid for s in specs}) == 23
    for s in specs:
        assert s.n_match == sum(satisfies(c.meta, s.cond()) for c in CATALOG) >= 3


def test_distractors_have_no_conditions():
    specs = sample_specs(CATALOG, ["行銷"], strata={"self_distractor": 4, "topic_distractor": 4})
    assert all(not s.must and not s.must_not for s in specs)
    assert all(s.n_match == len(CATALOG) for s in specs)


def test_same_seed_same_specs():
    a = sample_specs(CATALOG, ["行銷", "心理學"], strata={"multi": 5})
    b = sample_specs(CATALOG, ["行銷", "心理學"], strata={"multi": 5})
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]


def test_weekend_sessions_are_skipped():
    cat = CATALOG + [course(6, 9, 12), course(7, 9, 12)]
    specs = sample_specs(cat, ["行銷"], min_match=1, strata={"period_code": 20})
    assert all(s.must["weekday"][0] <= 5 for s in specs)
