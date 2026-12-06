"""Candidates for the failure-type questions (rset_fail_gold.py): read-only, prints lists to pick from.

    python -m scripts.v4.rset_fail_candidates --prev <114-2 course_struct.db> --cur <115-1 course_struct.db>

premise
  not_teaching   a teacher who taught course N in 114-2, teaches something in 115-1, and N is offered in
                 115-1 by others only
  teacher_gone   a teacher with courses in 114-2 and none (not cancelled) in 115-1
  course_gone    a course name offered in 114-2 and absent from 115-1
  cancelled      a 115-1 course whose every offering is cancelled
overcon
  condition pairs and triples whose dimensions each leave at least 5 courses alone, with the number
  meeting all of them: 0 (empty), 1 to 9 (fewer than relax_min), and the same with 不要期中考 added

Names are compared as the search compares them: bracketed parts and spaces removed, teacher by
substring of teacher_raw. The databases are opened read-only.
"""

from __future__ import annotations

import argparse
import itertools
import re
import sqlite3
from collections import defaultdict
from pathlib import Path


def norm(name: str) -> str:
    return re.sub(r"[（(].*?[)）]|\s", "", name or "")


def teachers(raw: str) -> list[str]:
    return [t.strip() for t in re.split(r"[、,，/]", raw or "") if len(t.strip()) >= 2]


def rows(db: Path) -> list[sqlite3.Row]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return con.execute("SELECT course_id, name, teacher_raw, cancelled, dept_name FROM course").fetchall()
    finally:
        con.close()


def premise(prev: Path, cur: Path, limit: int) -> None:
    p, c = rows(prev), rows(cur)
    active = [r for r in c if not r["cancelled"]]
    cur_names = {norm(r["name"]) for r in active}
    cur_by_name: dict[str, set[str]] = defaultdict(set)
    for r in active:
        cur_by_name[norm(r["name"])].update(teachers(r["teacher_raw"]))
    cur_teacher_courses: dict[str, list[str]] = defaultdict(list)
    for r in active:
        for t in teachers(r["teacher_raw"]):
            cur_teacher_courses[t].append(r["name"])

    print("## not_teaching (teacher, 114-2 course, 115-1 offerings by others, teacher's 115-1 courses)")
    seen = set()
    cands = []
    for r in p:
        if r["cancelled"]:
            continue
        n = norm(r["name"])
        for t in teachers(r["teacher_raw"]):
            if (t, n) in seen or n not in cur_names or t in cur_by_name[n] or t not in cur_teacher_courses:
                continue
            seen.add((t, n))
            cands.append((len(cur_by_name[n]), t, r["name"], sorted(cur_by_name[n])[:4], cur_teacher_courses[t][:3]))
    for k, t, name, others, own in sorted(cands, reverse=True)[:limit]:
        print(f"{t}\t{name}\t{k} others: {'、'.join(others)}\town: {'、'.join(own)}")

    print("\n## teacher_gone (teacher, 114-2 courses, offered in 115-1 by others?)")
    prev_teacher: dict[str, list[str]] = defaultdict(list)
    for r in p:
        if not r["cancelled"]:
            for t in teachers(r["teacher_raw"]):
                prev_teacher[t].append(r["name"])
    gone = [t for t in prev_teacher if t not in cur_teacher_courses and not any(t in (x["teacher_raw"] or "") for x in active)]
    for t in sorted(gone, key=lambda t: -len(prev_teacher[t]))[:limit]:
        names = list(dict.fromkeys(prev_teacher[t]))[:3]
        print(f"{t}\t{'、'.join(names)}\t" + "、".join("yes" if norm(n) in cur_names else "no" for n in names))

    print("\n## course_gone (114-2 name absent from 115-1)")
    gone_names = {}
    for r in p:
        n = norm(r["name"])
        if not r["cancelled"] and n and not any(n in x for x in cur_names):
            gone_names.setdefault(n, (r["name"], r["teacher_raw"], r["dept_name"]))
    for n, (name, t, dept) in list(gone_names.items())[:limit]:
        print(f"{name}\t{t}\t{dept}")

    print("\n## cancelled in 115-1 with no active offering of the same name")
    for r in c:
        if r["cancelled"] and norm(r["name"]) not in cur_names:
            print(f"{r['name']}\t{r['teacher_raw']}\t{r['dept_name']}")


def overcon(cur: Path, limit: int) -> None:
    from src.eval.conditions import check
    from src.parsers.base import ConditionResult
    from src.v4.assessment import profile_from, verdict
    from src.v4.struct_store import load_struct

    cat = load_struct(cur).catalog
    clauses = {
        **{f"weekday={d}": ("must", "weekday", [d]) for d in range(1, 6)},
        "morning": ("must", "hour_range", [8, 12]), "afternoon": ("must", "hour_range", [13, 18]),
        "evening": ("must", "hour_range", [18, 24]),
        "english": ("must", "course_lang", ["英文"]),
        "ge": ("must", "kind", ["通識"]), "elective": ("must", "kind", ["選修"]), "pe": ("must", "kind", ["體育"]),
        **{f"point={p}": ("must", "point", float(p)) for p in (1, 2, 3)},
        **{f"lmt={g}": ("must", "lmt_kind", [g]) for g in ("人文通識", "社會通識", "自然通識", "中文通識", "外文通識")},
    }
    sets = {}
    for name, (side, dim, val) in clauses.items():
        cond = ConditionResult(must={dim: val}) if side == "must" else ConditionResult(must_not={dim: val})
        sets[name] = {c.course_id for c in cat if all(check(c.meta, cond).values())}
    no_mid = {c.course_id for c in cat
              if verdict(profile_from([l for l, _ in c.grading.get("items", [])], c.course.evaluation), (), ("期中考",))
              != "violate"}
    print(f"## overcon: {len(cat)} courses; 不要期中考 leaves {len(no_mid)}")
    for size in (2, 3):
        buckets = defaultdict(list)
        for combo in itertools.combinations(clauses, size):
            dims = [clauses[x][1] for x in combo]
            if len(set(dims)) < size or any(len(sets[x]) < 5 for x in combo):
                continue
            inter = set.intersection(*(sets[x] for x in combo))
            with_mid = inter & no_mid
            alone = "、".join(f"{x} {len(sets[x])}" for x in combo)
            if not inter:
                buckets["empty"].append(f"{' + '.join(combo)}\t{alone}")
            elif len(inter) < 10:
                buckets["few"].append(f"{' + '.join(combo)}\t{alone}\t{len(inter)}")
            if inter and not with_mid:
                buckets["assessment"].append(f"{' + '.join(combo)} + 不要期中考\t{alone}\twithout it {len(inter)}")
        for b, lines in buckets.items():
            print(f"\n### {size} conditions, {b} ({len(lines)})")
            print("\n".join(lines[:limit]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev", type=Path, required=True)
    ap.add_argument("--cur", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=40)
    a = ap.parse_args()
    premise(a.prev, a.cur, a.limit)
    overcon(a.cur, a.limit)


if __name__ == "__main__":
    main()
