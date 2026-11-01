"""A shorter planner for the open fields only; rules (src/v5/slots.py) fill the closed ones.

Phase 1 showed the planner's weekday / time / language / credit / kind output is better
replaced than merged (policy rules beat fill), so the prompt no longer has to teach those
fields and the model no longer has to write them. Both halves of planner latency shrink:
prefill (fewer prompt tokens) and decode (no must / must_not objects).
"""

from __future__ import annotations

from src.llm.ollama_http import ChatResult, chat, parse_json_object
from src.parsers.base import ConditionResult
from src.v4.planner import ASPECTS, Plan, with_assessment
from src.v5.slots import clean_units, extract

OPEN_PROMPT = """你是政大選課助理的查詢規劃器。把學生的一句話拆成 JSON：
- need：想學的主題或內容，去掉時間、語言、學分、系所、課別、評價詞、老師名、課名；沒有就空字串。
- named_course：明確提到的課名，沒有就 null。 named_teacher：明確提到的老師姓名，沒有就 null。
- unit：學生要找某個系開的課時，填系所簡稱如 ["法律"]；學生在說自己是外院、外系、非本系、某系的人時不算，填 []。
- prefs：偏好 {"aspect", "want": "low"|"high"}，aspect 限 workload（涼＝low）、grading（甜＝high）、difficulty、attendance（點名）、group_work（分組）、teaching、usefulness、popularity（熱門）。
- intents：search、lookup、review、eligibility、enroll_chance、compare、out_of_scope，可多選。

範例
查詢：週三下午有沒有不用分組的英文授課通識，不要早八
{"need": "", "named_course": null, "named_teacher": null, "unit": [], "prefs": [{"aspect": "group_work", "want": "low"}], "intents": ["search"]}
查詢：非法律系想修法律系開的民法入門
{"need": "民法入門", "named_course": null, "named_teacher": null, "unit": ["法律"], "prefs": [], "intents": ["search", "eligibility"]}
查詢：王小明的統計學甜嗎
{"need": "", "named_course": "統計學", "named_teacher": "王小明", "unit": [], "prefs": [{"aspect": "grading", "want": "high"}], "intents": ["lookup", "review"]}

查詢：{query}"""

OPEN_SCHEMA = {"type": "object", "properties": {
    "need": {"type": "string"}, "named_course": {"type": ["string", "null"]},
    "named_teacher": {"type": ["string", "null"]}, "unit": {"type": "array", "items": {"type": "string"}},
    "prefs": {"type": "array", "items": {"type": "object", "properties": {
        "aspect": {"type": "string"}, "want": {"type": "string"}}, "required": ["aspect", "want"]}},
    "intents": {"type": "array", "items": {"type": "string"}}},
    "required": ["need", "named_course", "named_teacher", "unit", "prefs", "intents"]}


def to_plan(d: dict | None, query: str, units: set[str], seconds: float) -> Plan:
    """LLM fields + rule conditions; d is None when the reply had no JSON object."""
    rules = extract(query)
    must = dict(rules.must)
    if d is None:
        return with_assessment(Plan(need=query, cond=ConditionResult(must=must, must_not=rules.must_not),
                                    seconds=seconds, ok=False), query)
    unit = clean_units([str(u) for u in d.get("unit") or [] if str(u).strip()], query, units)
    if unit:
        must["unit"] = unit
    prefs = [p for p in d.get("prefs") or [] if isinstance(p, dict) and p.get("aspect") in ASPECTS
             and p.get("want") in ("low", "high")]
    p = Plan(need=(d.get("need") or "").strip(), named_course=d.get("named_course") or None,
             named_teacher=d.get("named_teacher") or None,
             cond=ConditionResult(must=must, must_not=rules.must_not), prefs=prefs,
             intents=[i for i in d.get("intents") or [] if isinstance(i, str)], seconds=seconds)
    return with_assessment(p, query)


def plan_open(query: str, model: str, units: set[str], options: dict | None = None) -> tuple[Plan, ChatResult]:
    res = chat(model, [{"role": "user", "content": OPEN_PROMPT.replace("{query}", query)}], fmt=OPEN_SCHEMA,
               options=options)
    return to_plan(parse_json_object(res.content), query, units, res.seconds), res
