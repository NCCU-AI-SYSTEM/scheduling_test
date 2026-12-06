"""Read-only check of the premise questions against a course_struct.db: for each named teacher and
course, the active and cancelled 115-1 classes, compared the way the search compares names.

    python -m scripts.v4.rset_fail_verify --cur <115-1 course_struct.db>
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

PAIRS = [("顏錫銘", "財務管理"), ("邱普照", "統計學"), ("蕭怡靖", "統計學"), ("黃嘉威", "財務管理"), ("洪芷漪", "微積分"),
         ("金帛春", "計量經濟學"), ("李文傑", "總體經濟學"), ("邱炯友", "研究方法"),
         ("傅玲靜", None), ("戴瑀如", "民法概要"), ("陳鎮洲", "個體經濟學"), ("張宜武", "微積分"), ("周一騰", None),
         ("簡士鎰", "資訊系統專案設計"), ("陳彩稚", "人壽保險"), ("杜文苓", None),
         (None, "西洋外交史"), (None, "日本文化"), (None, "古代希臘的歷史與文化"), (None, "認識故宮名畫"),
         ("曾毓英", "微積分實習"), (None, "全球化政治"), (None, "金融風險管理"), (None, "聲音人類學")]


def norm(s: str) -> str:
    return re.sub(r"[（(].*?[)）]|\s", "", s or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cur", type=Path, required=True)
    con = sqlite3.connect(f"file:{ap.parse_args().cur}?mode=ro", uri=True)
    rows = con.execute("SELECT name, teacher_raw, cancelled FROM course").fetchall()
    for teacher, course in PAIRS:
        t_active = sorted({n for n, t, c in rows if teacher and teacher in (t or "") and not c})
        c_rows = [(n, t, c) for n, t, c in rows if course and course in norm(n)]
        c_active = [r for r in c_rows if not r[2]]
        teaches = any(teacher and teacher in (t or "") for _, t, _ in c_active)
        print(f"{teacher or '-'}\t{course or '-'}\tteacher_active={len(t_active)}\tcourse_active={len(c_active)}"
              f"\tcourse_cancelled={len(c_rows) - len(c_active)}\tteaches_it={teaches}\t{'、'.join(t_active[:3])}")


if __name__ == "__main__":
    main()
