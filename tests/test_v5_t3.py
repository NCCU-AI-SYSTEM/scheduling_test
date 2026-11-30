from scripts.v5.t3_annotate import pick, to_plan


def test_to_plan_reads_both_sides():
    lab = {"need": ["行銷"], "m_day": ["2", "4"], "m_hour": ["13-18"], "m_point": ["3"],
           "n_hour": ["8-9"], "m_lmt": ["社會通識"]}
    p = to_plan(lab)
    assert p["need"] == "行銷" and p["named_course"] is None
    assert p["must"] == {"weekday": [2, 4], "hour_range": [13, 18], "point": 3.0, "lmt_kind": ["社會通識"]}
    assert p["must_not"] == {"hour_range": [8, 9]}


def test_empty_label_is_empty_plan():
    assert to_plan({}) == {"need": "", "named_course": None, "named_teacher": None, "must": {}, "must_not": {}}


def test_pick_is_fixed_and_balanced():
    a, b = pick(), pick()
    assert [g["qid"] for g in a] == [g["qid"] for g in b] and len(a) == 60
    assert sum(bool(g["ref"]["must"] or g["ref"]["must_not"]) for g in a) == 30
