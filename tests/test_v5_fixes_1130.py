"""2026/11/30 fixes: 只有 X in assessment rules, the interaction aspect, same-teacher review history."""

import sqlite3
from types import SimpleNamespace

from src.v4.aspects import syllabus_aspects
from src.v4.assessment import parse_query
from src.v4.catalog import _attach_history
from src.v4.planner import ASPECTS
from src.v5.planner_open import OPEN_PROMPT, to_plan


# ── 1. assessment rules: 只 and bare 不考 ─────────────────────────────────────

def test_only_reports_no_exams():
    must, must_not = parse_query("只交報告不考試")
    assert must == ("書面報告",)
    assert set(must_not) == {"期中考", "期末考", "小考"}


def test_bare_bu_kao():
    assert set(parse_query("想找不考試的通識")[1]) == {"期中考", "期末考", "小考"}


def test_only_final_rules_out_other_exams():
    must, must_not = parse_query("只有期末考的課")
    assert must == ("期末考",)
    assert set(must_not) == {"期中考", "小考"}


def test_only_exams_rules_out_graded_work():
    must, must_not = parse_query("只考試不用交報告的課")
    assert must == ()
    assert {"書面報告", "口頭報告"} <= set(must_not)
    assert "作業" not in must_not


def test_only_and_bu_do_not_overfire():
    assert parse_query("不考慮英文授課的課") == ((), ())
    assert parse_query("只想找週三的通識") == ((), ())
    assert parse_query("只要不點名就好") == ((), ())


def test_or_is_not_a_must():
    assert parse_query("不要純講授的，想要有討論或實作，最好英文授課") == ((), ())
    assert parse_query("要有期中或期末考") == ((), ())
    assert parse_query("不要期中或期末考") == ((), ("期中考", "期末考"))   # 不要 A 或 B excludes both


def test_existing_rules_unchanged():
    assert parse_query("不要期中考") == ((), ("期中考",))
    assert parse_query("想要有小考") == (("小考",), ())
    assert parse_query("不用上台報告") == ((), ("口頭報告",))
    assert parse_query("作業不要太多") == ((), ())


# ── 2. interaction aspect from the teaching-approach shares ───────────────────

def _course(teaching):
    return SimpleNamespace(teaching=teaching, grading={"reliable": False, "by_cat": {}}, enrollment={})


def test_interaction_buckets():
    assert syllabus_aspects(_course({"lecture": 100}))["interaction"] == 1
    assert syllabus_aspects(_course({"lecture": 50, "discussion": 30, "group": 20}))["interaction"] == 4
    assert syllabus_aspects(_course({"lecture": 20, "discussion": 50, "group": 30}))["interaction"] == 5
    assert "interaction" not in syllabus_aspects(_course({}))


def test_planner_knows_interaction():
    assert "interaction" in ASPECTS and "interaction" in OPEN_PROMPT
    d = {"need": "", "unit": [], "prefs": [{"aspect": "interaction", "want": "high"}], "intents": ["search"]}
    assert to_plan(d, "想要討論多一點的課", set(), 0.1).prefs == [{"aspect": "interaction", "want": "high"}]


# ── 3. review history: only reviews of the same teacher ───────────────────────

def _db():
    con = sqlite3.connect(":memory:")
    con.executescript("""
    CREATE TABLE COURSE (id TEXT, y TEXT, s TEXT, subNum TEXT, name TEXT, teacher TEXT);
    CREATE TABLE RATE (courseId TEXT, rowId TEXT, teacherId TEXT, content TEXT);
    CREATE TABLE TEACHER (id TEXT, name TEXT);
    INSERT INTO TEACHER VALUES ('t1', '王小明'), ('t2', '李大華'), ('t3', '陳一');
    -- 1131: same subNum, other teacher; 1132: same subNum, same teacher; 1141: same name, new subNum
    INSERT INTO COURSE VALUES ('1131000111001', '113', '1', '000111001', '統計學', '李大華');
    INSERT INTO COURSE VALUES ('1132000111001', '113', '2', '000111001', '統計學', '王小明');
    INSERT INTO COURSE VALUES ('1141000999001', '114', '1', '000999001', '統計學（一）', '王小明、陳一');
    INSERT INTO RATE VALUES ('1131000111001', '1', 't2', '李老師的作業很多');
    INSERT INTO RATE VALUES ('1132000111001', '1', 't1', '王老師講得很清楚');
    INSERT INTO RATE VALUES ('1141000999001', '1', 't1', '王老師合開時也很好');
    INSERT INTO RATE VALUES ('1141000999001', '2', 't3', '陳老師那半學期很難');
    """)
    return con


def _cur(teacher):
    return SimpleNamespace(course=SimpleNamespace(sub_num="000111001", teacher=teacher),
                           family=("統計學", teacher), past_ids=[], reviews=[])


def test_history_keeps_only_this_teachers_reviews():
    x = _cur("王小明")
    _attach_history(_db(), [x], "1142")
    assert x.reviews == ["王老師講得很清楚", "王老師合開時也很好"]
    assert x.past_ids == ["1132000111001", "1141000999001"]


def test_history_unknown_teacher_id_falls_back_to_the_offering():
    con = _db()
    con.executescript("""
    INSERT INTO COURSE VALUES ('1122000111001', '112', '2', '000111001', '統計學', '王小明');
    INSERT INTO COURSE VALUES ('1121000111001', '112', '1', '000111001', '統計學', '李大華');
    INSERT INTO RATE VALUES ('1122000111001', '1', 'gone', '舊學期王老師的評論');
    INSERT INTO RATE VALUES ('1121000111001', '1', 'gone2', '舊學期李老師的評論');
    """)
    x = _cur("王小明")
    _attach_history(con, [x], "1142")
    assert "舊學期王老師的評論" in x.reviews and "舊學期李老師的評論" not in x.reviews


def test_history_co_taught_course_gets_each_teachers_reviews():
    x = _cur("李大華、陳一")
    _attach_history(_db(), [x], "1142")
    assert set(x.reviews) == {"李老師的作業很多", "陳老師那半學期很難"}


def test_planner_interaction_needs_explicit_wording():
    """週三下午的英文授課通識 came back as interaction low, and two R-set queries with no word about
    discussion as interaction high (2026/11/30); both prompts now name the words that count."""
    from src.v4.planner import PLAN_PROMPT

    for prompt in (OPEN_PROMPT, PLAN_PROMPT):
        line = next(x for x in prompt.splitlines() if "interaction（" in x)
        assert "只在學生明說" in line and "老師一直講" in line and "授課語言" in line


def test_interaction_pref_needs_the_words():
    """The rule after the LLM: 週三下午的英文授課通識 drops interaction low, a sentence about discussion keeps it."""
    d = {"need": "", "unit": [], "prefs": [{"aspect": "interaction", "want": "low"},
                                           {"aspect": "group_work", "want": "low"}], "intents": ["search"]}
    # since 2026/12/04 every aspect needs evidence, so group_work goes too: the sentence says nothing of 分組
    assert to_plan(d, "週三下午的英文授課通識", set(), 0.1).prefs == []
    for q in ("想找上課會討論的哲學課", "不要純講授的課", "不要老師一直講的"):
        assert {"aspect": "interaction", "want": "low"} in to_plan(d, q, set(), 0.1).prefs, q
