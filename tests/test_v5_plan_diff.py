from src.parsers.base import ConditionResult
from src.v5.plan_diff import DimError, canonical, diff_conditions, is_closed


def C(must=None, not_=None):
    return ConditionResult(must=must or {}, must_not=not_ or {})


def test_missing_extra_wrong():
    gold = C({"weekday": [3], "hour_range": [13, 18]})
    pred = C({"weekday": [4], "course_lang": ["英文"]})
    assert set(diff_conditions(gold, pred)) == {
        DimError("weekday", "wrong", "must"), DimError("hour_range", "missing", "must"),
        DimError("course_lang", "extra", "must")}


def test_flipped_and_equal_lists():
    gold = C({"weekday": [2, 4]}, {"hour_range": [8, 9]})
    pred = C({"weekday": [4, 2], "hour_range": [8, 9]})
    assert diff_conditions(gold, pred) == [DimError("hour_range", "flipped", "must_not")]


def test_point_float_equal():
    assert diff_conditions(C({"point": 2}), C({"point": 2.0})) == []


def test_canonical_drops_redundant_kind():
    gold = C({"lmt_kind": ["社會通識"]})
    pred = C({"kind": ["通識"], "lmt_kind": ["社會通識"]})
    assert diff_conditions(canonical(gold), canonical(pred)) == []
    assert canonical(C({"kind": ["通識"]})).must == {"kind": ["通識"]}


def test_kind_closed_or_open():
    assert is_closed("kind", C({"kind": ["通識"]}), C())
    assert not is_closed("kind", C(), C({"kind": ["必修"]}))
    assert not is_closed("unit", C({"unit": ["法律"]}), C())
