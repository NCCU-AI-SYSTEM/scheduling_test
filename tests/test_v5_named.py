from src.v4.pipeline import Hit
from src.v5.named import fuse_named


def H(cid):
    return Hit(cid, 1.0)


def test_targets_first_then_filtered():
    out = fuse_named([H("x"), H("t1"), H("t2")], [H("a"), H("t1"), H("b")], lambda c: c.startswith("t"), 4)
    assert [h.course_id for h in out] == ["t1", "t2", "a", "b"]


def test_no_target_returns_filtered():
    out = fuse_named([H("x")], [H("a"), H("b")], lambda c: False, 10)
    assert [h.course_id for h in out] == ["a", "b"]


def test_k_cuts_after_fusion():
    out = fuse_named([H("t1")], [H("a"), H("b")], lambda c: c == "t1", 2)
    assert [h.course_id for h in out] == ["t1", "a"]
