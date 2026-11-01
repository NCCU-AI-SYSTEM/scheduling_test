"""Planner conditions on T1, sentences the rules were not written from (ROADMAP T1).

  python -m scripts.v5.eval_t1 gemma4:e4b gemma4:12b [--gold data/v5/tset/t1_draft.jsonl]

Plans are cached in data/v5/plans/t1_<model>.jsonl. Each model is scored as it is and after the
rules + unit cleaning merge (policy rules, the phase 1 winner). Per stratum:
  condJ   Jaccard of the courses the plan's conditions select vs the gold spec's (specs with conditions)
  exact   no per-dimension difference left after canonical() (src/v5/plan_diff.py)
  fp      distractor strata only: share of sentences that got any condition (gold has none)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from scripts.v4.run_e2e import _slug
from scripts.v5.make_plans import _with_rules, plan_row
from src.eval.conditions import satisfies
from src.parsers.base import ConditionResult
from src.parsers.ollama_parser import sanitize
from src.llm.ollama_http import unload
from src.v4.planner import plan
from src.v5.plan_diff import canonical, diff_conditions

ROOT = Path(__file__).resolve().parents[2]
PLANS = ROOT / "data" / "v5" / "plans"


def cached_plans(model: str, rows: list[dict], workers: int, units: set[str] | None = None) -> dict[str, dict]:
    """units given: the open-field planner (src/v5/planner_open.py) instead of the v4 one."""
    PLANS.mkdir(parents=True, exist_ok=True)
    tag = ""
    if units is not None:   # the open prompt changes between runs; a stale cache would score the old one
        import hashlib

        from src.v5.planner_open import OPEN_PROMPT

        tag = ".open_" + hashlib.sha1(OPEN_PROMPT.encode()).hexdigest()[:8]
    path = PLANS / f"t1_{_slug(model)}{tag}.jsonl"
    # keyed by (qid, sentence): a regenerated draft keeps its qids but changes the sentences
    have = {}
    if path.exists():
        for x in path.open(encoding="utf-8"):
            d = json.loads(x)
            have[(d["qid"], d.get("query"))] = d
    todo = [r for r in rows if (r["qid"], r["query"]) not in have]

    def one(r: dict) -> dict:
        if units is not None:
            from src.v5.planner_open import plan_open

            return plan_row(r["qid"], plan_open(r["query"], model, units)[0]) | {"query": r["query"]}
        return plan_row(r["qid"], plan(r["query"], model)) | {"query": r["query"]}

    with ThreadPoolExecutor(workers) as ex, path.open("a", encoding="utf-8") as f:
        for row in tqdm(ex.map(one, todo), total=len(todo)):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            have[(row["qid"], row["query"])] = row
    return {r["qid"]: have[(r["qid"], r["query"])] for r in rows}


def score(rows: list[dict], plans: dict[str, dict], metas: list[dict]) -> dict:
    acc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        p = plans.get(r["qid"])
        if p is None:
            continue
        g = canonical(ConditionResult(must=r["ref"]["must"], must_not=r["ref"]["must_not"]))
        pc = canonical(ConditionResult(must=sanitize(p.get("must")), must_not=sanitize(p.get("must_not"))))
        a = acc[r["stratum"]]
        a["exact"].append(not diff_conditions(g, pc))
        if g.must or g.must_not:
            gs = {i for i, m in enumerate(metas) if satisfies(m, g)}
            ps = {i for i, m in enumerate(metas) if satisfies(m, pc)}
            a["condJ"].append(len(gs & ps) / len(gs | ps) if gs | ps else 1.0)
        else:
            a["fp"].append(bool(pc.must or pc.must_not))
    out = {k: {m: round(sum(v) / len(v), 3) for m, v in d.items()} | {"n": len(d["exact"])} for k, d in acc.items()}
    flat = [x for d in acc.values() for x in d["exact"]]
    out["ALL"] = {"exact": round(sum(flat) / len(flat), 3), "n": len(flat)}
    return out


def main() -> None:
    from src.v4.struct_store import load_struct

    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--gold", default=str(ROOT / "data/v5/tset/t1_draft.jsonl"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    # sentences that failed the writer's format check are left out until a person reviews them
    rows = [r for r in (json.loads(x) for x in Path(a.gold).open(encoding="utf-8"))
            if r["query"] and r.get("auto_ok", True)]
    print(f"{len(rows)} sentences")
    cat = load_struct().catalog
    metas = [c.meta for c in cat]
    units = {c.course.unit for c in cat if c.course.unit}
    results = {}
    for m in a.models:
        plans = cached_plans(m, rows, a.workers)
        q = {r["qid"]: r["query"] for r in rows}
        ruled = {qid: _with_rules(p, q[qid], "rules", units) for qid, p in plans.items() if qid in q}
        results[m] = score(rows, plans, metas)
        results[m + "+rules_u"] = score(rows, ruled, metas)
        # re-merge so a stricter clean_units applies to cached open plans too (closed dims are rules anyway)
        opened = {qid: _with_rules(p, q[qid], "rules", units)
                  for qid, p in cached_plans(m, rows, a.workers, units).items() if qid in q}
        results[m + "+open"] = score(rows, opened, metas)
        unload(m)   # the next model waits out keep_alive otherwise
    strata = sorted({s for v in results.values() for s in v})
    print(f"{'stratum':18s} " + " ".join(f"{k[:22]:>22s}" for k in results))
    for s in strata:
        cells = []
        for v in results.values():
            d = v.get(s, {})
            cells.append(f"J{d.get('condJ', float('nan')):.2f} E{d.get('exact', float('nan')):.2f} "
                         f"F{d.get('fp', float('nan')):.2f}")
        print(f"{s:18s} " + " ".join(f"{c:>22s}" for c in cells))
    dest = ROOT / f"results/v5/{Path(a.gold).stem.replace('_draft', '')}_planner.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(dest.read_text()) if dest.exists() else {}   # models can be scored in separate runs
    dest.write_text(json.dumps(old | results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
