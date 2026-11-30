"""Planner variants for the R-set, written next to the cached plans so run_e2e can read them.

  rules   closed-vocabulary conditions from rules (src/v5/slots.py) merged into a cached plan file
          python -m scripts.v5.make_plans rules --base gemma4:12b --policy fill
          -> data/v4/plans/gemma4_12b.rules_fill.jsonl
  sample  n plans per query at temperature > 0
          python -m scripts.v5.make_plans sample --base gemma4:12b --n 3 --temperature 0.7
          -> data/v4/plans/gemma4_12b.samples3.jsonl
  vote    majority vote over the samples (src/v5/vote.py), optionally after the rules merge
          python -m scripts.v5.make_plans vote --base gemma4:12b --n 3 --min-agree 2 [--policy fill]
          -> data/v4/plans/gemma4_12b.vote3.jsonl or gemma4_12b.rules_fill_vote3.jsonl

  open    shorter planner for the open fields, rules for the rest (src/v5/planner_open.py)
          python -m scripts.v5.make_plans open --base gemma4:e4b -> data/v4/plans/gemma4_e4b.open.jsonl

Run with --planner gemma4_12b.rules_fill (the file stem) in scripts.v4.run_e2e.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from scripts.v4.run_e2e import PLANS, _slug, load_r
from src.parsers.base import ConditionResult
from src.parsers.ollama_parser import sanitize
from src.v4.planner import Plan, plan
from src.v5.slots import clean_units, extract, merge_conditions
from src.v5.vote import vote_conditions


def plan_row(qid: str, p: Plan) -> dict:
    return {"qid": qid, "ok": p.ok, "seconds": round(p.seconds, 3), "need": p.need,
            "named_course": p.named_course, "named_teacher": p.named_teacher, "must": p.cond.must,
            "must_not": p.cond.must_not, "should": p.cond.should, "prefs": p.prefs, "intents": p.intents}


def _cond(row: dict) -> ConditionResult:
    return ConditionResult(must=sanitize(row.get("must")), must_not=sanitize(row.get("must_not")))


def _with_rules(row: dict, query: str, policy: str, units: set[str] | None = None) -> dict:
    """units: course unit strings; when given, planner units are cleaned (src.v5.slots.clean_units)."""
    c = merge_conditions(_cond(row), extract(query), policy)
    must, must_not = dict(c.must), dict(c.must_not)
    if units is not None:
        for side in (must, must_not):
            if "unit" in side:
                kept = clean_units(side["unit"], query, units)
                side.pop("unit") if not kept else side.update(unit=kept)
    return row | {"must": must, "must_not": must_not}


def _units(a) -> set[str] | None:
    if not a.units:
        return None
    from src.v4.struct_store import load_struct

    return {c.course.unit for c in load_struct().catalog if c.course.unit}


def _tag(a) -> str:
    return f"rules_{a.policy}" + ("_u" if a.units else "")


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open(encoding="utf-8")]


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", path, len(rows))


def cmd_rules(a, queries: dict[str, str]) -> None:
    rows = _read(PLANS / f"{_slug(a.base)}.jsonl")
    units = _units(a)
    _write(PLANS / f"{_slug(a.base)}.{_tag(a)}.jsonl",
           [_with_rules(r, queries[r["qid"]], a.policy, units) for r in rows if r["qid"] in queries])


def cmd_sample(a, queries: dict[str, str]) -> None:
    def one(qid: str) -> dict:
        return {"qid": qid, "samples": [plan_row(qid, plan(queries[qid], a.base, temperature=a.temperature))
                                        for _ in range(a.n)]}

    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(tqdm(ex.map(one, sorted(queries)), total=len(queries)))
    _write(PLANS / f"{_slug(a.base)}.samples{a.n}.jsonl", rows)


def cmd_vote(a, queries: dict[str, str]) -> None:
    units = _units(a)
    out = []
    for r in _read(PLANS / f"{_slug(a.base)}.samples{a.n}.jsonl"):
        samples = r["samples"]
        if a.policy:
            samples = [_with_rules(s, queries[r["qid"]], a.policy, units) for s in samples]
        conds = [_cond(s) if s["ok"] else ConditionResult() for s in samples]
        v = vote_conditions(conds, a.min_agree)
        first = next((s for s in samples if s["ok"]), samples[0])
        out.append(first | {"must": v.must, "must_not": v.must_not, "should": v.should,
                            "ok": any(s["ok"] for s in samples),
                            "seconds": max(s["seconds"] for s in samples)})  # samples run in parallel
    tag = f"{_tag(a)}_vote{a.n}" if a.policy else f"vote{a.n}"
    _write(PLANS / f"{_slug(a.base)}.{tag}.jsonl", out)


def cmd_open(a, queries: dict[str, str]) -> None:
    """Open-field planner (src/v5/planner_open.py): the LLM writes need, names, unit, prefs and
    intents; rules write every closed condition. Token counts are kept for the latency notes."""
    from src.v5.planner_open import plan_open

    units = _units(a) or set()

    def one(qid: str) -> dict:
        p, res = plan_open(queries[qid], a.base, units)
        return plan_row(qid, p) | {"prompt_tokens": res.prompt_tokens, "output_tokens": res.output_tokens,
                                   "prefill_s": round(res.prompt_seconds, 4), "decode_s": round(res.eval_seconds, 4)}

    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(tqdm(ex.map(one, sorted(queries)), total=len(queries)))
    _write(PLANS / f"{_slug(a.base)}.open.jsonl", rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rules", "sample", "vote", "open"])
    ap.add_argument("--base", required=True, help="planner model, e.g. gemma4:12b")
    ap.add_argument("--policy", default="", choices=["", "rules", "fill"])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--min-agree", type=int, default=2)
    ap.add_argument("--units", action="store_true", help="clean planner units (adds _u to the tag)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    queries = {r["qid"]: r["query"] for r in load_r()}
    try:
        _dispatch(a, ap, queries)
    finally:
        if a.cmd in ("sample", "open"):
            from src.llm.ollama_http import unload

            unload(a.base)   # the next model waits out keep_alive otherwise


def _dispatch(a, ap, queries: dict[str, str]) -> None:
    if a.cmd == "rules":
        if not a.policy:
            ap.error("rules needs --policy rules|fill")
        cmd_rules(a, queries)
    elif a.cmd == "sample":
        cmd_sample(a, queries)
    elif a.cmd == "open":
        a.units = True
        cmd_open(a, queries)
    else:
        cmd_vote(a, queries)


if __name__ == "__main__":
    main()
