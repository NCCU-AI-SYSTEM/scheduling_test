"""data/v4/rset/r_time.jsonl: R-set additions that ask by clock time or free time.

Kept apart from r_gold.jsonl, whose qrels were judged against that exact file. The expected
conditions follow the format of CourseLangChain's course_search/slots.py (slot with within /
overlap, kind_ge for 通識 alone), which src/v5/slots.py does not have.
"""

import json
import re
from pathlib import Path

RSET = Path(__file__).resolve().parents[1] / "data/v4/rset"
DIMS = {"weekday", "hour_range", "slot", "course_lang", "point", "kind", "kind_ge", "lmt_kind"}
TIME = re.compile(r"[點時][半到以之]?|\d[:：]\d\d|早上|上午|中午|下午|晚上|早八")


def rows(name: str) -> list[dict]:
    with (RSET / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def hours_ok(h: list) -> bool:
    return len(h) == 2 and 0 <= h[0] < h[1] <= 24


def test_size_and_unique_ids_and_queries():
    new = rows("r_time.jsonl")
    assert 10 <= len(new) <= 15
    assert len({r["qid"] for r in new}) == len(new)
    assert len({r["query"] for r in new}) == len(new)
    old = rows("r_gold.jsonl")
    assert not {r["qid"] for r in new} & {r["qid"] for r in old}
    assert not {r["query"] for r in new} & {r["query"] for r in old}


def test_every_query_names_a_time():
    assert [r["query"] for r in rows("r_time.jsonl") if not TIME.search(r["query"])] == []


def test_expected_conditions_are_well_formed():
    for row in rows("r_time.jsonl"):
        ref = row["ref"]
        assert set(ref) == {"need", "named_course", "named_teacher", "must", "must_not", "prefs", "intents"}
        for side in (ref["must"], ref["must_not"]):
            assert set(side) <= DIMS, row["qid"]
            if "hour_range" in side:
                assert hours_ok(side["hour_range"]), row["qid"]
            for slot in side.get("slot", []):
                assert set(slot) == {"weekday", "hour_range", "fit"}, row["qid"]
                assert hours_ok(slot["hour_range"]) and slot["fit"] in ("within", "overlap"), row["qid"]
        # every query here carries a time condition on one side or the other
        assert any({"hour_range", "slot"} & set(s) for s in (ref["must"], ref["must_not"])), row["qid"]
