"""Load past reviews and group them by course family (same course name + same teacher).

Two sources, both optional, merged by (course id, row id):
  legacy SQL  a pg_dump of the old academic DB with COPY blocks for public.course and
              public.rate (101-1..114-1 reviews, course names for 101-1..114-2)
  sqlite DBs  NCCUCourse scrapes (e.g. 1151.db) with RATE and COURSE tables; 1151.db
              holds the 114-2 reviews

A review is linked to a family through its course id: the course table gives the course
name and teacher string of that offering. Reviews whose offering is not in any course table
are dropped and counted.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

_TEACHER_SEP = re.compile(r"[、,，/;；\s]+")
_TRIVIAL = re.compile(
    r"^\W*(無|沒有|没有|none|nope|no|nil|n/?a|good|ok|讚|棒|很棒|很好|好|謝謝|謝謝老師|感謝老師|老師辛苦了|-|x)\W*$",
    re.IGNORECASE)


def norm_name(name: str) -> str:
    """Width/space-insensitive name; parenthesised parts are kept so 微積分（一）≠ 微積分（二）."""
    s = unicodedata.normalize("NFKC", name or "")
    return re.sub(r"\s+", "", s)


def norm_teacher(teacher: str) -> str:
    """Order-insensitive teacher list: '王小明、李大華' == '李大華,王小明'."""
    s = unicodedata.normalize("NFKC", teacher or "")
    return "、".join(sorted({t for t in _TEACHER_SEP.split(s) if t}))


def family_key(name: str, teacher: str) -> str:
    return f"{norm_name(name)}|{norm_teacher(teacher)}"


def is_trivial(text: str) -> bool:
    t = (text or "").strip()
    return len(t) < 2 or bool(_TRIVIAL.match(t))


def term_of(course_id: str) -> str:
    """'1142xxxxxxxxx' -> '1142' (ROC year + term)."""
    return course_id[:4]


def term_index(term: str) -> float:
    """Years since ROC 0, as a number: '1142' -> 114.5. Differences are in years."""
    return int(term[:3]) + (int(term[3]) - 1) / 2


@dataclass(frozen=True)
class Review:
    course_id: str   # 13-char offering id
    row_id: str
    family: str
    text: str

    @property
    def rid(self) -> str:
        return f"{self.course_id}:{self.row_id}"

    @property
    def term(self) -> str:
        return term_of(self.course_id)

    @property
    def text_hash(self) -> str:
        return hashlib.sha1(self.text.encode()).hexdigest()[:12]


# --- legacy pg_dump ---------------------------------------------------------

_COPY = re.compile(r"^COPY public\.(\w+) \((.*)\) FROM stdin;$")
_ESC = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "b": "\b", "f": "\f", "v": "\v"}


def _unescape(field: str) -> str | None:
    if field == r"\N":
        return None
    return re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(1)), field)


def _copy_blocks(path: Path, tables: set[str]) -> Iterator[tuple[str, dict]]:
    with path.open(encoding="utf-8") as f:
        table, cols = None, []
        for line in f:
            line = line.rstrip("\n")
            if table is None:
                m = _COPY.match(line)
                if m and m.group(1) in tables:
                    table, cols = m.group(1), [c.strip().strip('"') for c in m.group(2).split(",")]
                continue
            if line == r"\.":
                table = None
                continue
            yield table, dict(zip(cols, (_unescape(x) for x in line.split("\t"))))


def read_legacy_sql(path: Path) -> tuple[dict[str, tuple[str, str]], list[tuple[str, str, str]]]:
    courses: dict[str, tuple[str, str]] = {}
    rates: list[tuple[str, str, str]] = []
    for table, row in _copy_blocks(path, {"course", "rate"}):
        if table == "course":
            courses[row["id"][:13]] = (row["name"] or "", row["teacher"] or "")
        else:
            rates.append((row["courseid"][:13], row["rowid"], row["content"] or ""))
    return courses, rates


def read_sqlite(path: Path) -> tuple[dict[str, tuple[str, str]], list[tuple[str, str, str]]]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        courses = {}
        if "COURSE" in tables:
            courses = {cid[:13]: (name or "", teacher or "")
                       for cid, name, teacher in con.execute("SELECT id, name, teacher FROM COURSE")}
        rates = []
        if "RATE" in tables:
            rates = [(cid[:13], str(rid), text or "")
                     for cid, rid, text in con.execute("SELECT courseId, rowId, content FROM RATE")]
    finally:
        con.close()
    return courses, rates


@dataclass
class LoadStats:
    rows: int = 0
    duplicates: int = 0
    trivial: int = 0
    no_course: int = 0
    kept: int = 0


def build_reviews(sources: Iterable[tuple[dict[str, tuple[str, str]], list[tuple[str, str, str]]]],
                  ) -> tuple[list[Review], LoadStats]:
    """Merge sources; the first source to supply a (course id, row id) wins."""
    sources = list(sources)
    courses: dict[str, tuple[str, str]] = {}
    for c, _ in sources:
        for k, v in c.items():
            courses.setdefault(k, v)
    st, seen, out = LoadStats(), set(), []
    for _, rates in sources:
        for cid, rid, text in rates:
            st.rows += 1
            if (cid, rid) in seen:
                st.duplicates += 1
                continue
            seen.add((cid, rid))
            text = text.strip()
            if is_trivial(text):
                st.trivial += 1
                continue
            if cid not in courses:
                st.no_course += 1
                continue
            out.append(Review(cid, rid, family_key(*courses[cid]), text))
    st.kept = len(out)
    return out, st


def load_reviews(legacy_sql: Path | None = None, sqlite_dbs: Iterable[Path] = ()) -> tuple[list[Review], LoadStats]:
    srcs = [read_sqlite(p) for p in sqlite_dbs]
    if legacy_sql:
        srcs.append(read_legacy_sql(legacy_sql))
    return build_reviews(srcs)
