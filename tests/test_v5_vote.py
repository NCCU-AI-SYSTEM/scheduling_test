from src.parsers.base import ConditionResult
from src.v4.planner import Plan
from src.v5.vote import vote_conditions


def C(must=None, not_=None):
    return ConditionResult(must=must or {}, must_not=not_ or {})


def test_majority_hard_minority_soft():
    s = [C({"weekday": [3], "course_lang": ["英文"]}), C({"weekday": [3]}), C({"weekday": [3]}, {"hour_range": [8, 9]})]
    v = vote_conditions(s, min_agree=2)
    assert v.must == {"weekday": [3]} and v.must_not == {} and v.should == {"course_lang": ["英文"]}


def test_failed_sample_counts_as_empty():
    s = [C({"point": 2.0}), C(), C()]
    v = vote_conditions(s, 2)
    assert v.must == {} and v.should == {"point": 2.0}


def test_value_order_does_not_split_votes():
    s = [C({"weekday": [2, 4]}), C({"weekday": [4, 2]}), C()]
    assert vote_conditions(s, 2).must == {"weekday": [2, 4]}


def test_split_values_on_one_dimension():
    s = [C({"hour_range": [13, 18]}), C({"hour_range": [13, 18]}), C({"hour_range": [12, 18]})]
    v = vote_conditions(s, 2)
    assert v.must == {"hour_range": [13, 18]} and v.should == {}


def test_from_dict_reads_should():
    p = Plan.from_dict({"need": "", "must": {}, "must_not": {}, "should": {"weekday": [3]}, "prefs": [], "intents": []})
    assert p.cond.should == {"weekday": [3]}
