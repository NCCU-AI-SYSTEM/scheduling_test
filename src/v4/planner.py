"""Query planner: one small-LLM call that turns a student's sentence into a search plan.

Same output schema as the v4 reference labels (scripts/v4/build_eval_v4.py) so the
planner can be scored field by field against them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from src.llm.ollama_http import parse_json_object
from src.llm.router import chat
from src.v4.assessment import CONDITION_ITEMS, parse_query as parse_assessment
from src.parsers.base import ConditionResult
from src.parsers.ollama_parser import sanitize

PLAN_PROMPT = """你是政大選課助理的查詢規劃器。把學生的一句話拆成 JSON：
- need：想學的主題或內容。去掉時間、語言、學分、系所、課別、評價詞、老師名、課名後剩下的主題；沒有主題就是空字串。
- named_course：明確提到的課名，沒有就 null。
- named_teacher：明確提到的老師姓名，沒有就 null。
- must / must_not：硬條件（must_not 用於不要／避開／除了）。只能用：
  course_lang：授課語言，例如 ["英文"]。想「學」某語言（想學日文）是主題，不是授課語言。
  weekday：1=週一 … 7=週日。 hour_range：早上 [8,12]、中午 [12,13]、下午 [13,18]、晚上 [18,24]、早八 [8,9]。
  point：學分。 kind：["必修"]、["選修"]、["群修"]、["通識"]、["體育"]。 lmt_kind：通識類別如 ["社會通識"]。 unit：系所簡稱如 ["資科"]。
- prefs：軟性偏好，每項 {"aspect": ..., "want": "low" 或 "high"}。aspect 只能是 workload（作業報告考試負擔，涼＝low）、grading（給分，甜＝high）、difficulty（難度，硬＝high）、attendance（點名）、group_work（分組報告）、teaching（老師教學評價）、usefulness（實用）、popularity（熱門、好不好選）、interaction（只在學生明說討論、互動、純講授、老師一直講這類字時才填，互動多＝high，純講授＝low；授課語言等其他條件不要推成 interaction）。
- intents：可多選 search、lookup、review、eligibility、enroll_chance、compare、out_of_scope。

範例
查詢：週三下午有沒有不用分組的英文授課通識，不要早八
{"need": "", "named_course": null, "named_teacher": null, "must": {"weekday": [3], "hour_range": [13, 18], "course_lang": ["英文"], "kind": ["通識"]}, "must_not": {"hour_range": [8, 9]}, "prefs": [{"aspect": "group_work", "want": "low"}], "intents": ["search"]}
查詢：王小明的統計學甜嗎
{"need": "", "named_course": "統計學", "named_teacher": "王小明", "must": {}, "must_not": {}, "prefs": [{"aspect": "grading", "want": "high"}], "intents": ["lookup", "review"]}

查詢：{query}"""

PLAN_SCHEMA = {"type": "object", "properties": {
    "need": {"type": "string"}, "named_course": {"type": ["string", "null"]},
    "named_teacher": {"type": ["string", "null"]}, "must": {"type": "object"}, "must_not": {"type": "object"},
    "prefs": {"type": "array", "items": {"type": "object", "properties": {
        "aspect": {"type": "string"}, "want": {"type": "string"}}, "required": ["aspect", "want"]}},
    "intents": {"type": "array", "items": {"type": "string"}}},
    "required": ["need", "named_course", "named_teacher", "must", "must_not", "prefs", "intents"]}

ASPECTS = {"workload", "grading", "difficulty", "attendance", "group_work", "teaching", "usefulness", "popularity",
           "interaction"}

# A planner preference is kept only when the sentence has a word for its aspect. interaction came
# first (2026/11/30: 週三下午的英文授課通識 read as interaction low); on the R-set e4b also added
# workload to 不要早八 / 連三節, teaching to 英文授課, group_work to 上台報告 and grading to
# 期末不用考試 (2026/12/04). Only the aspect is checked; the planner still picks low or high.
PREF_EVIDENCE = {
    "workload": r"涼|輕鬆|水課|營養|loading|作業|功課|報告|心得|閱讀|文獻|負擔|累|課外時間|塞學分|聽聽就好|不用碰|寫作|佛",
    "grading": r"甜|給分|分數|拿\s*A|A\+|A-|A\s*以上|GPA|平均|好過|給過|歐趴|pass|當人|被當|當掉|大刀|"
               r"電(?![影腦子視機])|調分|佛|成績|評分|紮實|雷|B\+|嚴格",
    "difficulty": r"難|硬|簡單|入門|零基礎|沒碰過|沒學過|聽不懂|魔王|挑戰|基礎|底子|好懂|跟得上|推公式|文組|紮實",
    "attendance": r"點名|出席|遲到|缺課|翹課|線上|實體|點人",
    "group_work": r"分組|組員|小組|團體|團隊",
    "teaching": r"講課|講解|教學|教法|上課方式|板書|PPT|投影片|離題|無聊|有趣|業師|助教|代課|外籍|清楚|人好|"
                r"回答問題|office hour",
    "usefulness": r"實用|有用|用得到|學到|學得到|收穫|幫助|工作|實習|就業|職場|推甄|研究所|技能",
    "popularity": r"熱門|冷門|搶|爆滿|好選|好上|選上|難選|名額|一階|二階|排序|排第|初選|擠|志願",
    "interaction": r"討論|互動|講授|一直講|單向",
}
assert set(PREF_EVIDENCE) == ASPECTS
_PREF_RE = {k: re.compile(v, re.I) for k, v in PREF_EVIDENCE.items()}


def grounded_prefs(prefs: list[dict], query: str) -> list[dict]:
    """Drop a preference whose aspect has no evidence word in the query."""
    q = query or ""
    return [p for p in prefs if (r := _PREF_RE.get(p.get("aspect"))) is not None and r.search(q)]


def _assessment(clauses) -> tuple[str, ...]:
    """Assessment items from a must / must_not object; sanitize() drops this key, so read it first."""
    raw = clauses.get("assessment") if isinstance(clauses, dict) else None
    vals = raw if isinstance(raw, list) else [raw] if raw else []
    return tuple(dict.fromkeys(str(v).strip() for v in vals if str(v).strip() in CONDITION_ITEMS))


@dataclass
class Plan:
    need: str = ""
    named_course: str | None = None
    named_teacher: str | None = None
    cond: ConditionResult = field(default_factory=ConditionResult)
    prefs: list[dict] = field(default_factory=list)
    intents: list[str] = field(default_factory=list)
    assess_must: tuple[str, ...] = ()
    assess_not: tuple[str, ...] = ()
    seconds: float = 0.0
    ok: bool = True

    @classmethod
    def from_dict(cls, d: dict, seconds: float = 0.0, ok: bool = True) -> "Plan":
        prefs = [p for p in d.get("prefs") or [] if isinstance(p, dict) and p.get("aspect") in ASPECTS
                 and p.get("want") in ("low", "high")]
        return cls(need=(d.get("need") or "").strip(), named_course=d.get("named_course") or None,
                   named_teacher=d.get("named_teacher") or None,
                   cond=ConditionResult(must=sanitize(d.get("must")), must_not=sanitize(d.get("must_not")),
                                        should=sanitize(d.get("should"))),
                   prefs=prefs, intents=[i for i in d.get("intents") or [] if isinstance(i, str)],
                   assess_must=_assessment(d.get("must")), assess_not=_assessment(d.get("must_not")),
                   seconds=seconds, ok=ok)


def plan(query: str, model: str, options: dict | None = None, temperature: float = 0.0) -> Plan:
    """options pass through to Ollama, e.g. {"num_gpu": 0, "num_thread": 4} on a CPU-only server.
    temperature > 0 is for sampling several plans to vote on (src/v5/vote.py)."""
    res = chat(model, [{"role": "user", "content": PLAN_PROMPT.replace("{query}", query)}], fmt=PLAN_SCHEMA,
               options=options, temperature=temperature)
    d = parse_json_object(res.content)
    base = Plan(need=query, seconds=res.seconds, ok=False) if d is None else Plan.from_dict(d, res.seconds)
    return with_assessment(replace(base, prefs=grounded_prefs(base.prefs, query)), query)


def with_assessment(p: Plan, query: str) -> Plan:
    """Assessment conditions come from rules on the raw query, merged with any the LLM gave."""
    must, must_not = parse_assessment(query)
    return replace(p, assess_must=tuple(dict.fromkeys(p.assess_must + must)),
                   assess_not=tuple(dict.fromkeys(p.assess_not + must_not)))
