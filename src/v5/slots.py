"""Rule extraction for the closed-vocabulary conditions: weekday, time, language, credits,
course kind and general-education category.

The same lesson as the assessment rules (v4 LAB_NOTEBOOK 2026/10/19 10:00): every rule added
to the planner prompt costs the other fields, and these words form a closed set. The planner
keeps the open parts (topic, named course and teacher, department, preferences).

Negation is decided per clause (split on punctuation, not on spaces, so 早八 不要 體育 stays
one clause) and applies only to weekday, time and language; 不要分組 is a preference, and
nobody says 不要通識 when asking for a course.
"""

from __future__ import annotations

import re

from src.loader.time_parser import PERIOD_CHARS, _end_hour, _start_hour
from src.parsers.base import ConditionResult
from src.v5.plan_diff import CLOSED_DIMS, OPEN_KINDS

DAYS = "一二三四五六日"
TIME_WORDS = [("早八", (8, 9)), ("早上", (8, 12)), ("中午", (12, 13)), ("下午", (13, 18)), ("晚上", (18, 24))]
LMT = ("人文", "社會", "自然", "中文", "外文", "資訊", "書院")
NEGATIVE = re.compile(r"不要|不想|避開|除了|以外|不在|不是|沒課|放假|滿了")
_CLAUSE = re.compile(r"[，,。；;、？?！!]")
_CODE = r"[1-8A-HCD]{1,5}"
_DAY_WORD = re.compile(rf"(?:週|周|星期|禮拜)([{DAYS}天])(?:(?:到|至|~|-)(?:週|周|星期|禮拜)?([{DAYS}天]))?")
_NOT_CREDIT = r"(?!\d)(?!\s*學分)"   # 週五 2 學分 is a credit count, not period 2
_DAY_CODE = re.compile(rf"(?<![大第])([{DAYS}])\s?({_CODE}){_NOT_CREDIT}")
_WORD_CODE = re.compile(rf"(?:早上|中午|下午|晚上)\s?({_CODE}){_NOT_CREDIT}")
_LETTERS = re.compile(r"(?<![A-Za-z])([A-H]{2,})(?![A-Za-z])")
_NODE = re.compile(rf"({_CODE})\s?節")
_POINT = re.compile(r"(?<![\d.])([1-3一二三])\s*學分")
_ZH = re.compile(r"中文(班|授課|上課|的(?!通識))")
_EN = re.compile(r"英文授課|英語授課|全英|EMI")


def _day(ch: str) -> int:
    return 7 if ch == "天" else DAYS.index(ch) + 1


def _code_range(code: str) -> tuple[int, int] | None:
    idx = [PERIOD_CHARS.index(c) for c in code if c in PERIOD_CHARS]
    return (min(_start_hour(i) for i in idx), max(_end_hour(i) for i in idx)) if idx else None


def _clause_slots(text: str) -> dict:
    """Weekday, hour range and language named in one clause (polarity decided by the caller)."""
    out: dict = {}
    days: set[int] = set()
    for m in _DAY_WORD.finditer(text):
        a = _day(m.group(1))
        b = _day(m.group(2)) if m.group(2) else a
        days.update(range(min(a, b), max(a, b) + 1))
    codes = [m.group(2) for m in _DAY_CODE.finditer(text)]
    days.update(_day(m.group(1)) for m in _DAY_CODE.finditer(text))
    codes += [m.group(1) for m in _WORD_CODE.finditer(text)]
    codes += [m.group(1) for m in _LETTERS.finditer(text)] + [m.group(1) for m in _NODE.finditer(text)]
    if days:
        out["weekday"] = sorted(days)
    ranges = [r for r in map(_code_range, codes) if r]
    if not ranges:
        rest = text
        for word, rng in TIME_WORDS:   # 早八 before 早上; remove so it is not read twice
            if word in rest:
                ranges.append(rng)
                rest = rest.replace(word, " ")
    if ranges:
        out["hour_range"] = [min(r[0] for r in ranges), max(r[1] for r in ranges)]
    if _EN.search(text):
        out["course_lang"] = ["英文"]
    return out


def _union(dst: dict, src: dict) -> None:
    for dim, v in src.items():
        if dim == "weekday":
            dst[dim] = sorted(set(dst.get(dim, [])) | set(v))
        elif dim == "hour_range" and dim in dst:
            dst[dim] = [min(dst[dim][0], v[0]), max(dst[dim][1], v[1])]
        else:
            dst[dim] = v


def extract(query: str) -> ConditionResult:
    q = query or ""
    must: dict = {}
    must_not: dict = {}
    for clause in _CLAUSE.split(q):
        _union(must_not if NEGATIVE.search(clause) else must, _clause_slots(clause))
    if _ZH.search(q):   # 不想修英文授課，有中文班的… asks for Chinese, not for "no English"
        must["course_lang"] = ["中文"]
        must_not.pop("course_lang", None)
    pts = {int("一二三".index(m.group(1)) + 1) if m.group(1) in "一二三" else int(m.group(1)) for m in _POINT.finditer(q)}
    if len(pts) == 1:
        must["point"] = float(pts.pop())
    lmt = [f"{k}通識" for k in LMT if f"{k}通識" in q]
    rest = q
    for name in lmt:
        rest = rest.replace(name, " ")
    if lmt:
        must["lmt_kind"] = lmt
    kinds = [k for k in ("通識", "選修", "體育") if k in rest]
    if kinds:
        must["kind"] = kinds
    return ConditionResult(must=must, must_not=must_not)


# 外院 / 非法律系 / 數學系以外 / 本系 / 文組 describe who the student is, not which department
# should teach the course: 25 of gemma4:12b's 56 condition errors on the R-set (2026/11/02)
_SELF = re.compile(r"外|非|以外|本系|本院|本班|文組|理組|研究所|大學部|學士班|碩士班|博士班")
_AFTER_SELF = ("以外", "外", "系以外", "系外", "院外", "的人", "系的人", "生")


def clean_units(values: list[str], query: str, units: set[str]) -> list[str]:
    """Keep a planner unit only if the query names it, it is not phrased as the student's own
    standing (非法律系, 中文系以外的人), and some course's unit string contains it."""
    out = []
    for raw in values:
        v = re.sub(r"[系所院]$", "", raw.strip()) or raw.strip()
        i = query.find(v)
        if not v or i < 0 or _SELF.search(raw):
            continue
        before, after = query[max(0, i - 1):i], query[i + len(v):]
        if before in ("非", "外") or after.startswith(_AFTER_SELF):
            continue
        if any(v in u for u in units):
            out.append(v)
    return out


def merge_conditions(llm: ConditionResult, rules: ConditionResult, policy: str) -> ConditionResult:
    """rules: closed dimensions come only from rules; fill: rules win where they speak, the planner
    fills dimensions the rules found nothing for. Open dimensions and 必修 / 群修 always come from
    the planner."""
    if policy not in ("rules", "fill"):
        raise ValueError(f"unknown policy {policy!r}")

    def side(lm: dict, rl: dict) -> dict:
        if policy == "fill":
            out = dict(lm)
        else:
            out = {d: v for d, v in lm.items() if d not in CLOSED_DIMS}
            open_kind = [k for k in lm.get("kind", []) if k in OPEN_KINDS]
            if open_kind:
                out["kind"] = open_kind
        for d, v in rl.items():
            if d == "kind" and policy == "rules" and "kind" in out:
                out["kind"] = list(dict.fromkeys(out["kind"] + v))
            else:
                out[d] = v
        return out

    return ConditionResult(must=side(llm.must, rules.must), must_not=side(llm.must_not, rules.must_not),
                           should=dict(llm.should))
