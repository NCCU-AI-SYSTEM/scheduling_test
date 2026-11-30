"""Review metrics: loading, per-review annotation (fake model), per-family aggregation."""

import asyncio
import json
import re
import sqlite3

import pytest

pytest.importorskip("pydantic_ai")

from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from src.v4.review_metrics import annotate
from src.v4.review_metrics.aggregate import Params, aggregate, lookup
from src.v4.review_metrics.sources import (
    Review,
    build_reviews,
    family_key,
    is_trivial,
    norm_name,
    norm_teacher,
    read_legacy_sql,
    read_sqlite,
)

# --- sources ------------------------------------------------------------------


def test_family_key_normalises_teacher_order_and_width_but_keeps_parts():
    assert norm_teacher("王小明、李大華") == norm_teacher("李大華, 王小明")
    assert norm_name("微積分（一）") != norm_name("微積分（二）")
    assert family_key("統計學 （一）", "王小明") == family_key("統計學(一)", "王小明")


@pytest.mark.parametrize("t", ["無", " 無。", "謝謝老師!", "no", "N/A", "", "好"])
def test_trivial(t):
    assert is_trivial(t)


def test_not_trivial():
    assert not is_trivial("老師講解很清楚")


def test_legacy_sql_copy_blocks(tmp_path):
    p = tmp_path / "dump.sql"
    p.write_text(
        "SET x;\n"
        "COPY public.course (id, y, s, subnum, name, teacher) FROM stdin;\n"
        "1131000348011\t113\t1\t000348011\t管理學\t王小明\n"
        "\\.\n"
        "COPY public.rate (courseid, rowid, teacherid, content, contenten) FROM stdin;\n"
        "1131000348011\t0\t1\t講得很清楚\\n作業有點多\t\\N\n"
        "\\.\n", encoding="utf-8")
    courses, rates = read_legacy_sql(p)
    assert courses == {"1131000348011": ("管理學", "王小明")}
    assert rates == [("1131000348011", "0", "講得很清楚\n作業有點多")]


def test_sqlite_and_merge(tmp_path):
    db = tmp_path / "1151.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE COURSE (id TEXT, name TEXT, teacher TEXT)")
    con.execute("CREATE TABLE RATE (courseId TEXT, rowId TEXT, teacherId TEXT, content TEXT, contentEn TEXT)")
    con.execute("INSERT INTO COURSE VALUES ('1151000348011', '管理學', '王小明')")
    con.executemany("INSERT INTO RATE VALUES (?, ?, '1', ?, '')", [
        ("1142000348011", "0", "很實用"), ("1142000348011", "1", "無"), ("1142999999999", "0", "沒課名")])
    con.commit()
    con.close()
    legacy = ({"1142000348011": ("管理學", "王小明")}, [("1142000348011", "0", "重複的一則")])
    reviews, st = build_reviews([read_sqlite(db), legacy])
    assert [r.text for r in reviews] == ["很實用"]          # first source wins the duplicate
    assert (st.duplicates, st.trivial, st.no_course, st.kept) == (1, 1, 1, 1)
    assert reviews[0].family == family_key("管理學", "王小明")
    assert reviews[0].term == "1142"


# --- annotate -----------------------------------------------------------------

def _reviews(n, fam="管理學|王小明"):
    return [Review("1141000348011", str(i), fam, f"評價{i} 講得很清楚") for i in range(n)]


def _reply(n, clarity=1):
    return {"rows": [[clarity, None, None, 3, None, None] for _ in range(n)]}


def _model(replies):
    calls = []

    def fn(messages, info: AgentInfo):
        calls.append(messages)
        prompt = next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt")
        n = len(re.findall(r"^\[\d+\]", prompt, re.MULTILINE))
        body = replies.pop(0)(n) if replies else _reply(n)
        return ModelResponse(parts=[TextPart(json.dumps(body))])   # native output: a JSON reply

    return FunctionModel(fn), calls


def test_annotate_writes_one_record_per_review(tmp_path):
    model, _ = _model([])
    out = tmp_path / "ann.jsonl"
    st = asyncio.run(annotate.run(_reviews(5), model, "fake", out, batch_size=3, workers=2, stream=False))
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert st["annotated"] == 5 and st["failed_batches"] == 0 and st["batches"] == 2
    assert sorted(r["rid"] for r in rows) == sorted(r.rid for r in _reviews(5))
    r = next(x for x in rows if x["rid"] == "1141000348011:0")   # two workers: write order varies
    assert (r["clarity"], r["workload"], r["value"], r["prompt_version"]) == (1, 3, None, "v2")
    assert r["text"] == "評價0 講得很清楚"


def test_wrong_row_count_is_retried(tmp_path):
    model, calls = _model([lambda n: _reply(n - 1), lambda n: _reply(n)])
    out = tmp_path / "ann.jsonl"
    st = asyncio.run(annotate.run(_reviews(2), model, "fake", out, batch_size=2, stream=False))
    assert st["annotated"] == 2 and len(calls) == 2


def test_out_of_range_scores_fail_then_resume(tmp_path):
    model, _ = _model([lambda n: _reply(n, clarity=5)] * 5)
    out = tmp_path / "ann.jsonl"
    st = asyncio.run(annotate.run(_reviews(2), model, "fake", out, batch_size=2, stream=False))
    assert st["failed_batches"] == 1 and not out.exists()
    assert out.with_suffix(".errors.jsonl").exists()
    good, _ = _model([])
    st = asyncio.run(annotate.run(_reviews(2), good, "fake", out, batch_size=2, stream=False))
    assert st["annotated"] == 2
    st = asyncio.run(annotate.run(_reviews(2), good, "fake", out, batch_size=2, stream=False))
    assert st == {"skipped": 2, "annotated": 0, "failed_batches": 0, "batches": 0}


# --- aggregate ----------------------------------------------------------------

def _row(fam, term, **kw):
    base = {a: None for a in ("clarity", "value", "difficulty", "workload", "assessment", "engagement")}
    return {"rid": f"{term}:{len(kw)}", "family": fam, "term": term, "prompt_version": "v1",
            "text": f"評價 {kw}", **base, **kw}


def test_shrinkage_recency_and_min_mentions():
    rows = ([_row("A|t", "1141", clarity=2) for _ in range(30)]
            + [_row("B|t", "1141", clarity=2) for _ in range(3)]
            + [_row("C|t", "1141", clarity=-2) for _ in range(30)]
            + [_row("D|t", "1141", clarity=2)])
    m = aggregate(rows, Params(prior_strength=3, min_mentions=3, half_life=3))
    a, b, d = (m[k]["aspects"]["clarity"] for k in ("A|t", "B|t", "D|t"))
    assert a["score"] > b["score"] > 0           # few mentions -> pulled toward the overall mean
    assert d["score"] is None and d["mentions"] == 1
    assert m["A|t"]["aspects"]["workload"]["mentions"] == 0

    old_bad = [_row("E|t", "1041", clarity=-2) for _ in range(10)] + [_row("E|t", "1141", clarity=2) for _ in range(10)]
    e = aggregate(old_bad, Params(prior_strength=0, min_mentions=1))["E|t"]["aspects"]["clarity"]
    assert e["raw_mean"] == 0 and e["score"] > 1.5   # ten years at half-life 3 -> old reviews weigh ~0.1


def test_evidence_from_both_ends_and_lookup():
    rows = [_row("管理學|王小明", "1141", workload=3), _row("管理學|王小明", "1131", workload=1),
            _row("管理學|王小明", "1141", workload=2)]
    m = aggregate(rows, Params(min_mentions=1))
    ev = m["管理學|王小明"]["aspects"]["workload"]["evidence"]
    assert [e["value"] for e in ev] == [3, 1]
    assert ev[0]["quote"] == "評價 {'workload': 3}"
    assert lookup(m, "管理學", "王小明") is m["管理學|王小明"]
    assert lookup(m, "管理學", "別人") is None


def test_wrong_level_type_is_rejected():
    from pydantic import ValidationError

    from src.v4.review_metrics.schema import Batch
    with pytest.raises(ValidationError):
        Batch.model_validate({"rows": [[1, None, -1, None, None, None]]})   # difficulty must be 1..3
    with pytest.raises(ValidationError):
        Batch.model_validate({"rows": [[1, None, None]]})                    # 6 values per row


def test_streamed_requests(tmp_path):
    async def stream_fn(messages, info: AgentInfo):
        prompt = next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt")
        args = json.dumps(_reply(len(re.findall(r"^\[\d+\]", prompt, re.MULTILINE))))
        for i in range(0, len(args), 40):   # arrives in pieces, like a real stream
            yield args[i:i + 40]

    out = tmp_path / "ann.jsonl"
    st = asyncio.run(annotate.run(_reviews(3), FunctionModel(stream_function=stream_fn), "fake", out, batch_size=3))
    assert st["annotated"] == 3 and len(out.read_text().splitlines()) == 3
