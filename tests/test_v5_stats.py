import pytest

from src.v5.stats import paired_bootstrap, pair_rows, randomization_test


def test_identical_runs():
    a = [0.2, 0.5, 0.9, 0.4]
    r = paired_bootstrap(a, a)
    assert (r.diff, r.lo, r.hi, r.n) == (0.0, 0.0, 0.0, 4)
    assert randomization_test(a, a) == 1.0


def test_constant_shift():
    a = [i / 100 for i in range(50)]
    b = [x + 0.1 for x in a]
    r = paired_bootstrap(a, b)
    assert r.diff == pytest.approx(0.1) and r.lo == pytest.approx(0.1) and r.hi == pytest.approx(0.1)
    assert randomization_test(a, b) < 0.001


def test_noisy_difference_has_interval_around_mean():
    a = [0.5] * 40
    b = [0.6, 0.4] * 20
    r = paired_bootstrap(a, b)
    assert r.diff == pytest.approx(0.0) and r.lo < 0 < r.hi
    assert randomization_test(a, b) > 0.5


def test_length_mismatch_and_empty():
    with pytest.raises(ValueError):
        paired_bootstrap([0.1], [0.1, 0.2])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])
    with pytest.raises(ValueError):
        randomization_test([], [])


def test_pair_rows_intersection():
    rows = [{"system": "a", "qid": "q1", "groups": ["ALL"], "ndcg": 0.5},
            {"system": "a", "qid": "q2", "groups": ["ALL"], "ndcg": 0.1},
            {"system": "b", "qid": "q2", "groups": ["ALL"], "ndcg": 0.3},
            {"system": "b", "qid": "q3", "groups": ["ALL"], "ndcg": 0.9}]
    assert pair_rows(rows, "a", "b", "ndcg", "ALL") == (["q2"], [0.1], [0.3])


def test_pair_rows_group_and_missing_metric():
    rows = [{"system": "a", "qid": "q1", "groups": ["ALL", "lookup"], "mrr": 1.0},
            {"system": "b", "qid": "q1", "groups": ["ALL", "lookup"], "mrr": 0.5},
            {"system": "a", "qid": "q2", "groups": ["ALL", "topic"], "ndcg": 0.4},
            {"system": "b", "qid": "q2", "groups": ["ALL", "topic"], "ndcg": 0.4}]
    assert pair_rows(rows, "a", "b", "mrr", "lookup") == (["q1"], [1.0], [0.5])
    assert pair_rows(rows, "a", "b", "mrr", "topic") == ([], [], [])
