"""Second annotator for the R-set plans (ROADMAP T3).

  python -m scripts.v5.t3_annotate page    -> data/v5/t3/t3_page.html (60 queries, gold hidden)
  python -m scripts.v5.t3_annotate agree data/v5/t3/t3_labels.json
      agreement with the first annotator, scored the way score_planner scores planners:
      condition Jaccard of the courses each label selects, named course / teacher match

The 60 queries are 30 with gold conditions and 30 without, fixed seed. The second annotator
sees only the sentence, so the agreement is the realistic ceiling for any planner.
"""

from __future__ import annotations

import html
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "v5" / "t3"
SEED = 20261102


def pick() -> list[dict]:
    gold = [json.loads(x) for x in (ROOT / "data/v4/rset/r_gold.jsonl").open(encoding="utf-8")]
    scored = [g for g in gold if g.get("ref") and not {"out_of_scope", "unsupported"} & set(g["ref"]["intents"])]
    with_c = [g for g in scored if g["ref"]["must"] or g["ref"]["must_not"]]
    without = [g for g in scored if not (g["ref"]["must"] or g["ref"]["must_not"])]
    rng = random.Random(SEED)
    return sorted(rng.sample(with_c, 30) + rng.sample(without, 30), key=lambda g: g["qid"])


_FIELDS = """
<label>主題 <input name="need" size="24"></label>
<label>指名課名 <input name="named_course" size="12"></label> <label>指名老師 <input name="named_teacher" size="8"></label><br>
{sides}"""
_SIDE = """<fieldset><legend>{title}</legend>
星期 {days} ｜ 時段 <input name="{p}hour" size="6" placeholder="13-18"> ｜ 學分 <input name="{p}point" size="2">
｜ 語言 <select name="{p}lang"><option></option><option>中文</option><option>英文</option></select>
｜ 課別 <select name="{p}kind"><option></option><option>通識</option><option>選修</option><option>必修</option><option>群修</option><option>體育</option></select>
｜ 通識類別 <select name="{p}lmt"><option></option>{lmt}</select> ｜ 系所 <input name="{p}unit" size="6"></fieldset>"""
LMT = ["人文通識", "社會通識", "自然通識", "中文通識", "外文通識", "資訊通識", "書院通識"]


def page(rows: list[dict]) -> str:
    def side(p: str, title: str) -> str:
        days = "".join(f"<label><input type=checkbox name='{p}day' value='{i}'>{d}</label>"
                       for i, d in enumerate("一二三四五六日", 1))
        return _SIDE.format(title=title, p=p, days=days, lmt="".join(f"<option>{x}</option>" for x in LMT))

    form = _FIELDS.format(sides=side("m_", "要（must）") + side("n_", "不要（must_not）"))
    items = "".join(f"<form data-q='{r['qid']}'><h3>{r['qid']}　{html.escape(r['query'])}</h3>{form}</form>"
                    for r in rows)
    return f"""<!doctype html><meta charset="utf-8"><title>規劃重標</title>
<style>body{{font:14px system-ui;margin:16px;max-width:1100px}}form{{border-bottom:1px solid #ccc;padding:6px 0}}
h3{{font-size:15px;margin:6px 0}}fieldset{{margin:4px 0}}</style>
<p>只依句子本身判斷這位學生要求的硬條件：說了才填，沒說的留空。時段填起訖整點，例如早八填 8-9、下午填 13-18、D56 填 13-16。
描述自己身分（外院、非本系）不算系所條件。填完按最下面的下載。</p>{items}
<button onclick="dl()">下載標註</button>
<script>function dl(){{const o={{}};document.querySelectorAll('form').forEach(f=>{{const d=new FormData(f),r={{}};
for(const[k,v]of d.entries()){{if(!v)continue;(r[k]=r[k]||[]).push(v)}}o[f.dataset.q]=r}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)]));
a.download='t3_labels.json';a.click()}}</script>"""


def to_plan(lab: dict) -> dict:
    """Form fields -> the R-set ref shape."""
    def one(k):
        v = lab.get(k)
        return v[0].strip() if v else ""

    def side(p: str) -> dict:
        d = {}
        if lab.get(f"{p}day"):
            d["weekday"] = sorted(int(x) for x in lab[f"{p}day"])
        if (m := re.fullmatch(r"(\d+)\s*-\s*(\d+)", one(f"{p}hour"))):
            d["hour_range"] = [int(m.group(1)), int(m.group(2))]
        if one(f"{p}point"):
            d["point"] = float(one(f"{p}point"))
        for key, dim in (("lang", "course_lang"), ("kind", "kind"), ("lmt", "lmt_kind"), ("unit", "unit")):
            if one(f"{p}{key}"):
                d[dim] = [one(f"{p}{key}")]
        return d

    return {"need": one("need"), "named_course": one("named_course") or None,
            "named_teacher": one("named_teacher") or None, "must": side("m_"), "must_not": side("n_")}


def agree(path: str) -> None:
    from scripts.v4.score_planner import _name_ok
    from src.eval.conditions import satisfies
    from src.parsers.base import ConditionResult
    from src.v4.catalog import load_catalog
    from src.v5.plan_diff import canonical, diff_conditions

    labels = json.loads(Path(path).read_text(encoding="utf-8"))
    gold = {g["qid"]: g for g in pick()}
    meta = {c.course_id: c.meta for c in load_catalog(with_reviews=False)}
    condj, named, exact, disagreements = [], [], [], []
    for qid, lab in labels.items():
        g, p = gold[qid]["ref"], to_plan(lab)
        gc = canonical(ConditionResult(must=g["must"], must_not=g["must_not"]))
        pc = canonical(ConditionResult(must=p["must"], must_not=p["must_not"]))
        gs = {c for c, m in meta.items() if satisfies(m, gc)}
        ps = {c for c, m in meta.items() if satisfies(m, pc)}
        condj.append(len(gs & ps) / len(gs | ps) if gs | ps else 1.0)
        named.append(_name_ok(g["named_course"], p["named_course"]) and _name_ok(g["named_teacher"], p["named_teacher"]))
        errs = diff_conditions(gc, pc)
        exact.append(not errs)
        if errs:
            disagreements.append({"qid": qid, "query": gold[qid]["query"], "first": [gc.must, gc.must_not],
                                  "second": [pc.must, pc.must_not]})
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    res = {"n": len(labels), "cond_jaccard": round(mean(condj), 3), "named": round(mean(named), 3),
           "cond_exact": round(mean(exact), 3), "disagreements": disagreements}
    (OUT / "t3_agreement.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, ensure_ascii=False))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "page":
        (OUT / "t3_page.html").write_text(page(pick()), encoding="utf-8")
        print("wrote", OUT / "t3_page.html")
    else:
        agree(sys.argv[2])


if __name__ == "__main__":
    main()
