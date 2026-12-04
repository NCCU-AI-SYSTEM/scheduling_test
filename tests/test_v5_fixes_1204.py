"""2026/12/04 MRR fixes (r211, r193).

- 考 inside 參考 / 思考 / 考古題 is not an exam: 有參考書的課 and 土地法(二)有考古題嗎 were read as
  要有考試. 不要考試 and 要有考試 still cover every exam; 備考 still counts.
- A named teacher is checked against plan.need when the planner leaves named_course empty:
  統計學黃琴唐跟徐漢陽選誰 came back as need=統計學 with no named_course and returned 法制史.
"""

from types import SimpleNamespace

from src.parsers.base import ConditionResult
from src.v4.assessment import parse_query
from src.v4.pipeline import Config, V4Search
from src.v4.planner import Plan


ALL = ("小考", "期中考", "期末考")


def test_kao_inside_other_words_is_not_an_exam():
    for q in ("有參考書的課", "要有參考資料", "需要思考的課", "土地法(二)有考古題嗎"):
        assert parse_query(q) == ((), ()), q


def test_exam_words_still_count():
    assert parse_query("不要考試") == ((), ALL)
    assert parse_query("要有考試") == (ALL, ())
    assert parse_query("有備考的課") == (ALL, ())


CFG = Config(rerank=False)
R193 = "統計學黃琴唐跟徐漢陽選誰"


def _search(rows):
    cat = [SimpleNamespace(course=SimpleNamespace(course_id=cid, name=name, teacher=teacher, evaluation=""),
                           course_id=cid, meta={}, grading={}) for cid, name, teacher in rows]
    return V4Search(cat, doc_fn=lambda c: c.course.name)


BASE = [("1", "統計學", "李大華"), ("2", "法制史", "黃琴唐"), ("3", "土耳其文史專題", "徐漢陽"),
        ("4", "經濟學", "陳一")]
PLAN = Plan(need="統計學", named_teacher="黃琴唐, 徐漢陽", cond=ConditionResult())


def test_need_stands_in_for_named_course():
    s = _search(BASE)
    ids = [h.course_id for h in s.search(PLAN, R193, cfg=CFG)]
    assert ids[0] == "1"   # the teachers do not offer 統計學, so the filter is dropped
    assert s.last_notice == "黃琴唐、徐漢陽 這學期沒開統計學"


def test_need_keeps_the_teacher_who_offers_it():
    s = _search(BASE + [("5", "統計學", "黃琴唐")])
    ids = [h.course_id for h in s.search(PLAN, R193, cfg=CFG)]
    assert sorted(ids) == ["2", "5"]   # 黃琴唐 offers 統計學 and stays in the filter; 徐漢陽 leaves it
    assert s.last_notice == "徐漢陽 這學期沒開統計學"


def test_need_that_is_no_course_name_keeps_teacher_filter():
    s = _search(BASE)
    plan = Plan(need="人工智慧", named_teacher="徐漢陽", cond=ConditionResult())
    assert [h.course_id for h in s.search(plan, "q", cfg=CFG)] == ["3"]
    assert s.last_notice == ""
