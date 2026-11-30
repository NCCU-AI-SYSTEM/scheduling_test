"""Stratified condition specs for a new test set (ROADMAP T1).

Each spec is a gold plan sampled from conditions that exist in the catalog; its answer is
whatever the database returns for it, so nothing is labelled by hand. Only the sentence is
written later (by an LLM in forum style, then reviewed by a person). The strata cover what
the R-set barely has: negation (12 R-set queries), department (1), period codes, several
conditions at once, and sentences that look like conditions but are not (外院, 想學日文).
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from src.eval.conditions import satisfies
from src.loader.time_parser import PERIOD_CHARS
from src.parsers.base import ConditionResult

DAY_FORMS = ["週{d}", "禮拜{d}", "星期{d}"]
DAYS = "一二三四五"
TIME_WORDS = {"早上": [8, 12], "下午": [13, 18], "晚上": [18, 24]}
NEG_TIMES = {"早八": [8, 9], "早上": [8, 12], "晚上": [18, 24]}
LMT = ["人文通識", "社會通識", "自然通識", "中文通識", "外文通識", "資訊通識"]
# unit prefix in the course unit string -> what a student calls the department
UNITS = {"法律": "法律系", "會計": "會計系", "資管": "資管系", "心理": "心理系", "經濟": "經濟系",
         "政治": "政治系", "歷史": "歷史系", "財政": "財政系", "國貿": "國貿系", "金融": "金融系",
         "公行": "公行系", "社會": "社會系", "外交": "外交系", "教育": "教育系", "應數": "應數系"}
SELF_FORMS = ["外院", "外系", "非{u}", "{u}以外的人", "文組"]
TOPIC_TRAPS = ["想學日文", "想加強英文寫作", "這學期必修很重，想找輕鬆一點的", "想練英文口說",
               "大四想補修", "想修韓文"]
STRATA = {"neg_time": 50, "period_code": 40, "multi": 40, "lmt_point": 30, "lang": 30, "unit": 40,
          "self_distractor": 40, "topic_distractor": 30}


@dataclass
class Spec:
    sid: str
    stratum: str
    need: str
    must: dict = field(default_factory=dict)
    must_not: dict = field(default_factory=dict)
    surface: dict = field(default_factory=dict)   # wording the sentence must use, e.g. {"time": "D56"}
    n_match: int = 0

    def cond(self) -> ConditionResult:
        return ConditionResult(must=self.must, must_not=self.must_not)

    def to_dict(self) -> dict:
        return asdict(self)


def period_code(start: int, end: int) -> str:
    """Hours [start, end) -> NCCU period letters, the inverse of time_parser (1 = 8 o'clock)."""
    return "".join(PERIOD_CHARS[h - 6] for h in range(start, end))


def _day(rng: random.Random) -> tuple[int, str]:
    i = rng.randrange(len(DAYS))
    return i + 1, rng.choice(DAY_FORMS).format(d=DAYS[i])


def _sample(stratum: str, rng: random.Random, topics: list[str], sessions: list[dict]) -> Spec:
    need = rng.choice(topics)
    s = Spec("", stratum, need)
    if stratum == "neg_time":
        if rng.random() < 0.5:
            word, rng_h = rng.choice(list(NEG_TIMES.items()))
            s.must_not["hour_range"], s.surface["neg_time"] = rng_h, word
        else:
            d, form = _day(rng)
            s.must_not["weekday"], s.surface["neg_day"] = [d], form
        if rng.random() < 0.4:
            s.must["kind"], s.need = ["通識"], ("" if rng.random() < 0.5 else need)
    elif stratum == "period_code":
        x = rng.choice(sessions)
        s.must = {"weekday": [x["weekday"]], "hour_range": [x["start"], x["end"]]}
        s.surface = {"day": DAYS[x["weekday"] - 1], "code": period_code(x["start"], x["end"])}
    elif stratum == "multi":
        d, form = _day(rng)
        word, rng_h = rng.choice(list(TIME_WORDS.items()))
        s.must = {"weekday": [d], "hour_range": rng_h, "point": float(rng.choice([2, 3]))}
        s.surface = {"day": form, "time": word}
        extra = rng.choice(["kind", "course_lang", "neg"])
        if extra == "kind":
            s.must["kind"] = [rng.choice(["通識", "選修"])]
        elif extra == "course_lang":
            s.must["course_lang"] = ["英文"]
        else:
            s.must_not["hour_range"], s.surface["neg_time"] = [8, 9], "早八"
    elif stratum == "lmt_point":
        s.must = {"lmt_kind": [rng.choice(LMT)], "point": float(rng.choice([2, 3]))}
        s.need = "" if rng.random() < 0.6 else need
    elif stratum == "lang":
        if rng.random() < 0.6:
            s.must["course_lang"], s.surface["lang"] = ["英文"], rng.choice(["英文授課", "全英", "EMI"])
        else:
            s.must["course_lang"], s.surface["lang"] = ["中文"], "不要英文授課，要中文的"
    elif stratum == "unit":
        u = rng.choice(list(UNITS))
        s.must["unit"], s.surface["unit"] = [u], UNITS[u]
    elif stratum == "self_distractor":
        u = rng.choice(list(UNITS))
        s.surface["self"] = rng.choice(SELF_FORMS).format(u=UNITS[u])
    elif stratum == "topic_distractor":
        s.need, s.surface["trap"] = "", rng.choice(TOPIC_TRAPS)
    return s


def sample_specs(catalog: list, topics: list[str], seed: int = 20261102, min_match: int = 5,
                 strata: dict[str, int] | None = None) -> list[Spec]:
    """catalog items need .meta (src.eval.conditions format). Specs matching fewer than min_match
    courses are redrawn; distractors match the whole catalog by construction."""
    rng = random.Random(seed)
    # weekday sessions only: DAYS has no 六 / 日, and weekend classes are a few special programmes
    sessions = [x for c in catalog for x in c.meta.get("sessions", [])
                if x["end"] - x["start"] >= 2 and 1 <= x["weekday"] <= len(DAYS)]
    out: list[Spec] = []
    for stratum, n in (strata or STRATA).items():
        made = tries = 0
        while made < n and tries < n * 50:
            tries += 1
            s = _sample(stratum, rng, topics, sessions)
            s.n_match = sum(satisfies(c.meta, s.cond()) for c in catalog)
            if s.n_match >= min_match:
                s.sid = f"t1_{stratum}_{made:03d}"
                out.append(s)
                made += 1
    return out
