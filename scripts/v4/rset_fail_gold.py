"""Failure-type questions for the R-set (P0-1 to P0-3 acceptance), 115-1 catalogue.

The R-set (rset_gold.py) has 248 questions labelled with 114-2 course ids and no question whose
premise is wrong, whose conditions leave nothing, or that is too vague to search. These 72 are those
three kinds, 24 each, labelled for the semester the system now serves (115-1).

Why 24 per kind: the measure is binary per question (did the expected reason code appear, was the
reply of the expected type), and the current system scores close to 0 on it (no codes; the prompt
answers 抱歉). Detecting a change needs few questions; the limit is how precisely each kind's rate is
known. At a rate of 0.8, 24 questions give a 95% Wilson interval of 0.60 to 0.91; 16 give 0.57 to
0.93 and 32 give 0.65 to 0.91. Subtypes (6 to 10 each) only show where it fails; no claim is made
per subtype.

Fields
  qid            f000 ...; f0xx premise, f1xx over-constrained, f2xx vague, f3xx regressions from real runs
  cls, sub       premise / overcon / vague, and the subtype
  query          the student's sentence
  expect_codes   reason codes (CourseLangChain course_search.status) that must appear
  forbid_codes   codes that must not appear
  expect_reply   premise_correction  correct the premise first, then answer the closest question
                 relax_disclose      say which condition gave way; full matches first
                 constraint_report   say which condition empties the list, ask which to give up
                 ask_or_examples     give a few examples and ask the student to narrow down
                 assume_and_offer    answer the likelier reading, say so, offer the other
                 answer_normally     an ordinary answer
  baseline_only  true for questions the P0-1 to P0-3 change is not expected to pass (multi-sense
                 topics need the planner ambiguity flag, P0-5); reported apart, not in the pass rate
  must, must_not, assess_must, assess_not
                 over-constrained only: the conditions as a person reads the sentence, in the R-set
                 condition vocabulary; gold_exact_ids and gold_first_relaxed are computed from them
  gold_exact_ids     over-constrained only: 115-1 courses meeting every condition (may be empty)
  gold_first_relaxed over-constrained only: the first dimension the ladder gives up (relax_min 10)

Premise and over-constrained questions name real 115-1 teachers, courses and condition counts; they
are picked with scripts/v4/rset_fail_candidates.py against the 114-2 and 115-1 course_struct.db and
written here by hand.

  python -m scripts.v4.rset_fail_gold --struct <115-1 course_struct.db>   writes data/v4/rset/r_fail_1151.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/v4/rset/r_fail_1151.jsonl"
SEMESTER = "115-1"
PER_CLASS = 24

# CourseLangChain course_search.pipeline RELAX_ORDER and Config.relax_min (2026/12/06)
RELAX_ORDER = ["unit", "kind", "point", "lmt_kind", "assessment", "hour_range", "weekday", "course_lang"]
RELAX_MIN = 10

NAMED = ["named_teacher_missing", "named_teacher_not_teaching", "named_course_missing", "named_course_cancelled"]


def Q(qid, cls, sub, query, expect_codes=(), forbid_codes=(), expect_reply="answer_normally", baseline_only=False,
      must=None, must_not=None, assess_must=(), assess_not=()):
    row = {"qid": qid, "semester": SEMESTER, "cls": cls, "sub": sub, "query": query,
           "expect_codes": list(expect_codes), "forbid_codes": list(forbid_codes), "expect_reply": expect_reply}
    if baseline_only:
        row["baseline_only"] = True
    if cls == "overcon":
        row |= {"must": must or {}, "must_not": must_not or {}, "assess_must": list(assess_must),
                "assess_not": list(assess_not)}
    return row


# ── premise: named teacher / course wrong for 115-1 (picked from rset_fail_candidates, 2026/12/07) ──
# Course names without a number (統計學, not 統計學(二)): the candidate list compares names without
# brackets, so a numbered 114-2 course may exist in 115-1 only as (一) and read as not offered.
_NT, _TM, _CM, _CC = NAMED[1], NAMED[0], NAMED[2], NAMED[3]
PREMISE = [
    # teacher teaches this term, but not the named course, which others teach
    *[Q(f"f0{i:02d}", "premise", "not_teaching", q, [_NT], [_TM, _CM], "premise_correction") for i, q in enumerate([
        "顏錫銘的財務管理會點名嗎", "邱普照老師的統計學會點名嗎", "蕭怡靖教的統計學評價如何", "黃嘉威的財務管理作業多嗎",
        "洪芷漪的微積分是不是很硬", "金帛春的計量經濟學推薦嗎", "李文傑的總體經濟學考試難嗎", "邱炯友的研究方法要分組嗎"])],
    # teacher has no course this term (taught in 114-2); with or without a course others teach
    *[Q(f"f0{i:02d}", "premise", "teacher_gone", q, [_TM], [_NT], "premise_correction") for i, q in enumerate([
        "傅玲靜老師這學期有開什麼課", "戴瑀如的民法概要好過嗎", "陳鎮洲的個體經濟學評價", "張宜武的微積分會當人嗎",
        "周一騰老師開的課推薦嗎", "簡士鎰的資訊系統專案設計要做專題嗎", "陳彩稚的人壽保險好過嗎", "杜文苓老師這學期教什麼"],
        start=8)],
    # the named course is not offered (114-2 only) or every class is cancelled
    *[Q(f"f0{i:02d}", "premise", "course_gone", q, [_CM], [_NT], "premise_correction") for i, q in enumerate([
        "西洋外交史這學期有開嗎", "日本文化這門課好過嗎", "古代希臘的歷史與文化推薦嗎", "認識故宮名畫要報告嗎"],
        start=16)],
    Q("f020", "premise", "course_cancelled", "曾毓英的微積分實習要去嗎", [_TM, _CC], [_NT], "premise_correction"),
    *[Q(f"f0{i:02d}", "premise", "course_cancelled", q, [_CC], [_NT, _CM], "premise_correction") for i, q in enumerate([
        "全球化政治這學期有開嗎", "金融風險管理好過嗎", "聲音人類學推薦嗎"], start=21)],
]

# ── over-constrained (picked from rset_fail_candidates, 2026/12/07) ──
MORNING, AFTERNOON, EVENING = [8, 12], [13, 18], [18, 24]


def _oc(i, sub, q, assess_not=(), **must):
    must = {k: v for k, v in must.items()}
    return Q(f"f1{i:02d}", "overcon", sub, q, ["relaxed"], ["no_candidates"] + NAMED, "relax_disclose",
             must=must, assess_not=assess_not)


GE = {"kind": ["通識"]}
OVERCON = [
    # every condition alone leaves courses, together none
    _oc(0, "empty", "星期一有沒有外文通識", weekday=[1], lmt_kind=["外文通識"]),
    _oc(1, "empty", "星期四的中文通識", weekday=[4], lmt_kind=["中文通識"]),
    _oc(2, "empty", "晚上的體育課", hour_range=EVENING, kind=["體育"]),
    _oc(3, "empty", "英文授課的體育", course_lang=["英文"], kind=["體育"]),
    _oc(4, "empty", "1 學分的自然通識", point=1.0, lmt_kind=["自然通識"]),
    _oc(5, "empty", "2 學分的中文通識", point=2.0, lmt_kind=["中文通識"]),
    _oc(6, "empty", "2 學分的外文通識", point=2.0, lmt_kind=["外文通識"]),
    _oc(7, "empty", "星期一早上的人文通識", weekday=[1], hour_range=MORNING, lmt_kind=["人文通識"]),
    _oc(8, "empty", "星期一下午的外文通識", weekday=[1], hour_range=AFTERNOON, lmt_kind=["外文通識"]),
    _oc(9, "empty", "星期一英文授課的自然通識", weekday=[1], course_lang=["英文"], lmt_kind=["自然通識"]),
    # together 1 to 9: fewer than relax_min, the full matches must come first
    _oc(10, "few", "星期一的自然通識", weekday=[1], lmt_kind=["自然通識"]),
    _oc(11, "few", "星期三的中文通識", weekday=[3], lmt_kind=["中文通識"]),
    _oc(12, "few", "早上的人文通識", hour_range=MORNING, lmt_kind=["人文通識"]),
    _oc(13, "few", "晚上的外文通識", hour_range=EVENING, lmt_kind=["外文通識"]),
    _oc(14, "few", "英文授課的社會通識", course_lang=["英文"], lmt_kind=["社會通識"]),
    _oc(15, "few", "1 學分的通識", point=1.0, **GE),
    _oc(16, "few", "星期一晚上英文授課的課", weekday=[1], hour_range=EVENING, course_lang=["英文"]),
    _oc(17, "few", "星期一早上 2 學分的課", weekday=[1], hour_range=MORNING, point=2.0),
    # 不要期中考 empties a list that has courses without it
    _oc(18, "assessment", "晚上的外文通識，不要期中考", ("期中考",), hour_range=EVENING, lmt_kind=["外文通識"]),
    _oc(19, "assessment", "英文授課的自然通識，不要期中考", ("期中考",), course_lang=["英文"], lmt_kind=["自然通識"]),
    _oc(20, "assessment", "星期二晚上的人文通識，不要期中考", ("期中考",), weekday=[2], hour_range=EVENING,
        lmt_kind=["人文通識"]),
    _oc(21, "assessment", "星期三晚上的自然通識，不要期中考", ("期中考",), weekday=[3], hour_range=EVENING,
        lmt_kind=["自然通識"]),
    _oc(22, "assessment", "星期五晚上的通識，不要期中考", ("期中考",), weekday=[5], hour_range=EVENING, **GE),
    _oc(23, "assessment", "星期二 3 學分的人文通識，不要期中考", ("期中考",), weekday=[2], point=3.0,
        lmt_kind=["人文通識"]),
]

# ── vague ────────────────────────────────────────────────────────────────────
_NOT_VAGUE_EXTRA = ["no_candidates"] + NAMED
VAGUE = [
    # nothing to search by: no topic, name, condition, preference or assessment item
    *[Q(f"f2{i:02d}", "vague", "empty", q, ["vague"], _NOT_VAGUE_EXTRA, "ask_or_examples") for i, q in enumerate([
        "推薦一門課", "有什麼好課可以修", "這學期修什麼比較好", "推薦一個老師", "有沒有推薦的課",
        "我不知道要選什麼課", "隨便推薦幾門", "想多修一門課，有建議嗎", "有什麼課值得修", "選課好難，幫我挑一下"])],
    # a topic word that names unrelated fields; the current change cannot see it (P0-5)
    *[Q(f"f2{i:02d}", "vague", "multi_sense", q, [], ["vague"] + NAMED, "assume_and_offer", baseline_only=True)
      for i, q in enumerate([
          "想修資料庫相關的課", "有沒有設計的課", "想學管理", "想學分析", "想修語言的課",
          "有沒有關於網路的課", "有沒有寫作的課", "想修媒體相關的課"], start=10)],
    # broad but searchable: must not be called vague
    *[Q(f"f2{i:02d}", "vague", "control", q, [], ["vague"] + NAMED, "answer_normally") for i, q in enumerate([
        "涼一點的通識", "週三下午有什麼課", "有沒有英文授課的課", "不要期中考的課", "甜一點的課",
        "2 學分的選修"], start=18)],
]


# ── regressions seen in real runs; outside the three classes and their 24-question count ──
REGRESSION = [
    # pT hopelab run on main, 2026/12/06: retrieve returned 10 courses, the agent answered 抱歉，沒有找到
    # 符合條件的課程. p7's H6 (2026/12/07) showed why: 民法債編總論(一) is not offered in 115-1, the 10 courses
    # were (二), 各論 and other 民法 courses. The right reply corrects the premise and offers those.
    Q("f300", "regression", "course_not_offered", "研究所的民法債編總論(一)有學長姐修過嗎", [],
      ["no_candidates"], "premise_correction"),
]


def _gold_overcon(rows: list[dict], struct: Path) -> None:
    """gold_exact_ids and gold_first_relaxed from the 115-1 catalogue, with the R-set condition
    semantics (src.eval.conditions) and the syllabus assessment profile (src.v4.assessment)."""
    from src.eval.conditions import check
    from src.parsers.base import ConditionResult
    from src.v4.assessment import profile_from, verdict
    from src.v4.struct_store import load_struct

    cat = load_struct(struct).catalog
    for r in rows:
        dims = {d for side in (r["must"], r["must_not"]) for d, v in side.items() if v not in (None, [], "")}
        if r["assess_must"] or r["assess_not"]:
            dims.add("assessment")

        def ok(c, active):
            sub = ConditionResult(must={d: v for d, v in r["must"].items() if d in active},
                                  must_not={d: v for d, v in r["must_not"].items() if d in active})
            if not all(check(c.meta, sub).values()):
                return False
            if "assessment" in active:
                p = profile_from([lbl for lbl, _ in c.grading.get("items", [])], c.course.evaluation)
                return verdict(p, tuple(r["assess_must"]), tuple(r["assess_not"])) != "violate"
            return True

        r["gold_exact_ids"] = sorted(c.course_id for c in cat if ok(c, dims))
        first = None
        if len(r["gold_exact_ids"]) < RELAX_MIN:
            first = next((d for d in RELAX_ORDER if d in dims), None)
        r["gold_first_relaxed"] = first


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--struct", type=Path, help="115-1 course_struct.db; needed for the over-constrained gold")
    ap.add_argument("--allow-partial", action="store_true", help="write even if a class has fewer than 24")
    args = ap.parse_args()
    counts = {"premise": len(PREMISE), "overcon": len(OVERCON), "vague": len(VAGUE)}
    if not args.allow_partial and any(n != PER_CLASS for n in counts.values()):
        raise SystemExit(f"each class needs {PER_CLASS} questions: {counts}")
    rows = PREMISE + OVERCON + VAGUE + REGRESSION
    if OVERCON:
        if not args.struct:
            raise SystemExit("--struct is required for the over-constrained gold")
        _gold_overcon(OVERCON, args.struct)
    assert len({r["qid"] for r in rows}) == len(rows), "duplicate qid"
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(counts, "->", OUT)


if __name__ == "__main__":
    main()
