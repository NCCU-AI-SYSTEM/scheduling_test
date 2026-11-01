"""Listwise ranking by the resident planner LLM (ROADMAP C1).

The catalog is small (2,274 classes), and after filtering a query often has tens of candidates.
Instead of scoring each (query, course) pair with a cross-encoder, the planner model reads N
compact topic cards at once and returns the best k in order: one call, and the model can compare
courses with each other. FIRST (Reddy et al., 2024) reads the ranking from the first generated
tokens; here the JSON list is short enough (k ids) to generate in full.
"""

from __future__ import annotations

from src.llm.ollama_http import chat, parse_json_object

LISTWISE_PROMPT = """你是政大選課助理。學生想找：{need}
下面是 {n} 門候選課程，每門一行，開頭是編號。依「和學生想找的內容有多相關」排序，挑出最相關的 {k} 門。
只看課程內容，不看時間、學分、老師。輸出 JSON：{{"ranking": [編號, ...]}}，最相關的在前，不要重複。

{cards}"""

SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
          "required": ["ranking"]}


def topic_card(course, topics: list[str], n_topics: int = 8, obj_chars: int = 80) -> str:
    """One line: name｜unit｜weekly topics｜objective head. course is src.v4.catalog Course."""
    parts = [course.name, course.unit or ""]
    if topics:
        parts.append("、".join(topics[:n_topics]))
    obj = (course.objective or course.syllabus or "").replace("\n", " ").strip()
    if obj:
        parts.append(obj[:obj_chars])
    return "｜".join(p for p in parts if p)


def parse_ranking(text: str, n: int, k: int) -> list[int] | None:
    """Valid 0-based positions in order, duplicates and out-of-range ids dropped; None when unusable."""
    d = parse_json_object(text)
    if not d or not isinstance(d.get("ranking"), list):
        return None
    out: list[int] = []
    for x in d["ranking"]:
        try:
            i = int(x) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < n and i not in out:
            out.append(i)
    return out[:k] or None


def listwise_rank(need: str, cards: list[str], model: str, k: int = 10) -> tuple[list[int] | None, float]:
    """(positions of the best k cards in order or None, seconds). Cards are numbered from 1."""
    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(cards))
    prompt = LISTWISE_PROMPT.format(need=need, n=len(cards), k=k, cards=numbered)
    res = chat(model, [{"role": "user", "content": prompt}], fmt=SCHEMA)
    return parse_ranking(res.content, len(cards), k), res.seconds
