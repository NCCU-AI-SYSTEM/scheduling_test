"""T1 draft: stratified condition queries with execution-derived gold (ROADMAP T1).

  python -m scripts.v5.gen_t1 --writer gpt-oss:120b-cloud
  -> data/v5/tset/t1_draft.jsonl   one row per spec, same shape as data/v4/rset/r_gold.jsonl
  -> data/v5/tset/t1_review.html   page for a person to keep, fix or drop each sentence

The writer only phrases the sentence. Gold conditions come from the spec, which was sampled
from conditions the catalog actually has (src/v5/condgen.py). The writer is a third model
family (not Gemma, not Qwen) so the planners are not graded on their own phrasing.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from src.llm.ollama_http import chat
from src.v5.condgen import sample_specs

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "v5" / "tset"
DAY = "一二三四五六日"

WRITER_PROMPT = """你在模仿政大學生在 PTT、Dcard 問選課的口吻，寫一句找課的問句。
規定：
- 一句話，30 字以內，口語，可以省略主詞，可以不用標點，用繁體中文。
- 下面每一項意思都要表達到，用自己的話說，不要條列，不要寫出「主題」「條件」這類字。
- 不要加任何沒列出的要求：時間、學分、語言、系所、通識類別、給分、作業都不行。
- 只輸出那一句話。

參考口吻：
{examples}

這句話要表達：
{items}
{verbatim}"""

# a sentence must not carry instruction words, and a distractor must not carry any condition
LEAK = re.compile(r"照寫|主題：|條件|這不是|：")
CONDITION_WORDS = re.compile(r"\d|學分|週|星期|禮拜|早八|早上|下午|晚上|通識|英文授課|全英|EMI|系開")


def describe(s: dict) -> tuple[list[str], list[str]]:
    """(what the sentence must say, words that must appear as written) for a spec dict."""
    m, sf = s["must"], s["surface"]
    items, verbatim = [], []
    if s["need"]:
        items.append(f"想找跟「{s['need']}」有關的課")
    if s["stratum"] == "period_code":
        items.append("指定一個上課時段")
        verbatim.append(f"{sf['day']} {sf['code']}")
    else:
        if "weekday" in m:
            items.append("要在某一天上課")
            verbatim.append(sf.get("day") or "週" + DAY[m["weekday"][0] - 1])
        if "hour_range" in m and "time" in sf:
            verbatim.append(sf["time"])
    if "neg_time" in sf:
        items.append(f"不要{sf['neg_time']}的課")
        verbatim.append(sf["neg_time"])
    if "neg_day" in sf:
        items.append("那一天不要有課")
        verbatim.append(sf["neg_day"])
    if "point" in m:
        verbatim.append(f"{int(m['point'])} 學分")
    if "kind" in m:
        verbatim.append(m["kind"][0])
    if "lmt_kind" in m:
        verbatim.append(m["lmt_kind"][0])
    if "lang" in sf:
        items.append("指定授課語言")
        verbatim.append(sf["lang"])
    elif "course_lang" in m:
        verbatim.append("英文授課")
    if "unit" in sf:
        items.append("要這個系開的課")
        verbatim.append(sf["unit"])
    if "self" in sf:
        items.append(f"說自己是{sf['self']}的學生，問這樣修不修得到")
        verbatim.append(sf["self"])
    if "trap" in sf:
        items.append(f"一開頭說「{sf['trap']}」，接著只問有沒有推薦的課")
    return items, verbatim


def sentence_ok(s: dict, text: str, verbatim: list[str]) -> bool:
    if not text or len(text) > 35 or LEAK.search(text):
        return False
    if any(v.replace(" ", "") not in text.replace(" ", "") for v in verbatim):
        return False
    if s["stratum"] in ("self_distractor", "topic_distractor"):
        trap_free = text.replace(s["surface"].get("trap", ""), "")
        return not CONDITION_WORDS.search(trap_free)
    return True


def to_gold(s: dict, query: str) -> dict:
    return {"qid": s["sid"], "query": query, "stratum": s["stratum"], "n_match": s["n_match"],
            "ref": {"need": s["need"], "named_course": None, "named_teacher": None, "must": s["must"],
                    "must_not": s["must_not"], "prefs": [], "intents": ["search"]}}


def review_page(rows: list[dict]) -> str:
    body = "".join(
        f"<tr><td>{html.escape(r['qid'])}</td><td>{html.escape(r['query'])}</td>"
        f"<td><code>{html.escape(json.dumps(r['ref']['must'], ensure_ascii=False))}</code></td>"
        f"<td><code>{html.escape(json.dumps(r['ref']['must_not'], ensure_ascii=False))}</code></td>"
        f"<td>{html.escape(r['ref']['need'])}</td>"
        f"<td><select data-q='{r['qid']}'><option>保留</option><option>要改</option><option>刪除</option></select>"
        f"<input data-fix='{r['qid']}' placeholder='改寫或備註'></td></tr>" for r in rows)
    return f"""<!doctype html><meta charset="utf-8"><title>T1 審稿</title>
<style>body{{font:14px system-ui;margin:16px}}td{{border-bottom:1px solid #ddd;padding:4px 6px;vertical-align:top}}
code{{font-size:12px}}input{{width:14em}}</style>
<p>每句檢查：句子有沒有表達 must 與 must_not 的每一項、有沒有多出條件、像不像學生會打的字。看完按下載。</p>
<button onclick="dl()">下載審稿結果</button>
<table><tr><th>id</th><th>句子</th><th>must</th><th>must_not</th><th>主題</th><th>判定</th></tr>{body}</table>
<script>function dl(){{const o={{}};document.querySelectorAll('select').forEach(s=>{{const q=s.dataset.q;
o[q]={{verdict:s.value,fix:document.querySelector(`[data-fix="${{q}}"]`).value}}}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)]));
a.download='t1_review.json';a.click()}}</script>"""


def main() -> None:
    from src.v4.struct_store import load_struct

    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="gpt-oss:120b-cloud")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--name", default="t1", help="output stem: t1 (dev, used to fix the rules) or t1b (test)")
    a = ap.parse_args()
    gold = [json.loads(x) for x in (ROOT / "data/v4/rset/r_gold.jsonl").open(encoding="utf-8")]
    topics = sorted({g["ref"]["need"] for g in gold if g.get("ref") and g["ref"]["need"].strip()})
    style = [g["query"] for g in gold if "{" not in g.get("template", "")]
    specs = [s.to_dict() for s in sample_specs(load_struct().catalog, topics, seed=a.seed)]
    for s in specs:   # t1b ids must not collide with t1 ids in the plan caches
        s["sid"] = s["sid"].replace("t1_", f"{a.name}_", 1)
    rng = random.Random(a.seed)

    def one(s: dict) -> dict:
        items, verbatim = describe(s)
        vb = f"以下字詞要原樣出現在句子裡：{'、'.join(verbatim)}" if verbatim else ""
        text = ""
        for _ in range(3):   # rewrite when the sentence leaks instructions, misses a word or adds a condition
            ex = "\n".join(f"- {q}" for q in rng.sample(style, 6))
            prompt = WRITER_PROMPT.format(examples=ex, items="\n".join(f"- {x}" for x in items), verbatim=vb)
            r = chat(a.writer, [{"role": "user", "content": prompt}], temperature=0.8)
            text = (r.content or "").strip().splitlines()[0].strip("「」\" ") if r.content else ""
            if sentence_ok(s, text, verbatim):
                return to_gold(s, text) | {"auto_ok": True}
        return to_gold(s, text) | {"auto_ok": False}

    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(tqdm(ex.map(one, specs), total=len(specs)))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{a.name}_draft.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / f"{a.name}_review.html").write_text(review_page(rows), encoding="utf-8")
    bad = sum(not r["auto_ok"] for r in rows)
    print(f"wrote {len(rows)} rows, {bad} failed the format check after 3 tries ->", OUT)


if __name__ == "__main__":
    main()
