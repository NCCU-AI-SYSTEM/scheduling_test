"""T2 draft: hard topic queries, written by an LLM, picked by a person (ROADMAP T2).

The R-set topic queries are near the ceiling (v4 12b 0.877, hand plans 0.896), so retrieval
changes cannot show up there. These four kinds are meant to be harder for keyword and vector
matching alike:
  ability     describes what the student wants to be able to do, never a course name
  goal        a career or life goal; the topic has to be inferred
  combo       two fields at once, usually taught by different departments
  exclusion   a topic with an exclusion inside the topic (跟 AI 有關但不寫程式)

  python -m scripts.v5.gen_t2 --writer gpt-oss:120b-cloud --per-domain 4
  -> data/v5/tset/t2_draft.jsonl, data/v5/tset/t2_review.html
Relevance is judged later by pooling, the same way as the R-set (need = the sentence).
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

from src.llm.ollama_http import chat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "v5" / "tset"
KINDS = {
    "ability": "描述想學會做什麼事、具備什麼能力，完全不提課名或學科名稱。例：想學會自己做問卷然後分析結果",
    "goal": "說出畢業後想做的工作或人生目標，問該修什麼，不提學科。例：以後想進遊戲公司做企劃，現在可以修什麼",
    "combo": "同時要兩個不同領域，通常不在同一個系。例：有沒有把法律跟科技放在一起講的課",
    "exclusion": "主題本身帶一個排除，排除的是內容的一部分，不是作業、報告、考試、時間或學分。例：想了解 AI 但完全不想寫程式",
}
# one request per (kind, domain): a single request for 40 lines copied one template (文學跟 X ...)
DOMAINS = ["文學與語言", "法律", "商管與財金", "社會科學與心理", "新聞傳播與設計", "外語與區域研究",
           "數學與自然科學", "資訊與資料", "教育", "國際事務與政治"]
PROMPT = """你在模仿政大學生在 PTT、Dcard 問選課的口吻。請寫 {n} 句不同的找課問句，類型是：
{desc}
主要和這個領域有關：{domain}（combo 類的另一個領域自己挑，不要每句都一樣）。
規定：每句 30 字以內、口語、句型彼此不同，不要都用同一個句尾。
不要提時間、學分、語言、系所、通識類別、老師名字、給分甜涼。
一行一句，不要編號，不要其他文字。"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", default="gpt-oss:120b-cloud")
    ap.add_argument("--per-domain", type=int, default=4)
    a = ap.parse_args()
    rows = []
    for kind, desc in KINDS.items():
        seen: list[str] = []
        for domain in DOMAINS:
            r = chat(a.writer, [{"role": "user", "content": PROMPT.format(n=a.per_domain, desc=desc, domain=domain)}],
                     temperature=0.9)
            lines = [re.sub(r"^[\d.、\-\s]+", "", x).strip() for x in (r.content or "").splitlines()]
            seen += [x for x in lines if 4 <= len(x) <= 40 and x not in seen]
        for i, q in enumerate(seen):
            rows.append({"qid": f"t2_{kind}_{i:03d}", "query": q, "kind": kind,
                         "ref": {"need": q, "named_course": None, "named_teacher": None, "must": {},
                                 "must_not": {}, "prefs": [], "intents": ["search"]}})
        print(kind, len(seen))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "t2_draft.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    body = "".join(f"<tr><td>{r['qid']}</td><td>{html.escape(r['query'])}</td><td><select data-q='{r['qid']}'>"
                   "<option>保留</option><option>刪除</option></select></td></tr>" for r in rows)
    (OUT / "t2_review.html").write_text(
        f"""<!doctype html><meta charset="utf-8"><title>T2 挑題</title><style>body{{font:14px system-ui;margin:16px}}
td{{border-bottom:1px solid #ddd;padding:4px 6px}}</style><p>刪掉不像學生會問的、政大明顯沒有這類課的、和別句重複的。
每類留 15 句左右。</p><button onclick="dl()">下載</button><table>{body}</table>
<script>function dl(){{const o={{}};document.querySelectorAll('select').forEach(s=>o[s.dataset.q]=s.value);
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)]));
a.download='t2_review.json';a.click()}}</script>""", encoding="utf-8")
    print("wrote", len(rows), "->", OUT)


if __name__ == "__main__":
    main()
