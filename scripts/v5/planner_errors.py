"""Planner condition errors per dimension against the R-set gold plans.

  python -m scripts.v5.planner_errors gemma4:e4b gemma4:12b gemma4:31b-cloud

Scored queries only (out_of_scope / unsupported excluded). Writes results/v5/planner_errors.json
and prints, per model: error counts by dimension and kind, and the share of errors on
dimensions a rule extractor could own (src.v5.plan_diff.CLOSED_DIMS).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from src.parsers.base import ConditionResult
from src.parsers.ollama_parser import sanitize
from src.v5.plan_diff import canonical, diff_conditions, is_closed

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    gold = [json.loads(x) for x in (ROOT / "data/v4/rset/r_gold.jsonl").open(encoding="utf-8")]
    gold = [g for g in gold if g.get("ref") and not {"out_of_scope", "unsupported"} & set(g["ref"]["intents"])]
    out = {}
    for model in sys.argv[1:]:
        path = ROOT / "data/v4/plans" / f"{re.sub(r'[^A-Za-z0-9.]+', '_', model)}.jsonl"
        plans = {json.loads(x)["qid"]: json.loads(x) for x in path.open(encoding="utf-8")}
        counts: Counter = Counter()
        closed = total = queries_with_error = 0
        examples = []
        for g in gold:
            p = plans.get(g["qid"])
            if p is None:
                continue
            gc = ConditionResult(must=g["ref"]["must"], must_not=g["ref"]["must_not"])
            pc = ConditionResult(must=sanitize(p.get("must")), must_not=sanitize(p.get("must_not")))
            gc, pc = canonical(gc), canonical(pc)
            errs = diff_conditions(gc, pc)
            queries_with_error += bool(errs)
            for e in errs:
                counts[(e.dim, e.kind)] += 1
                total += 1
                closed += is_closed(e.dim, gc, pc)
            if errs and len(examples) < 40:
                examples.append({"qid": g["qid"], "query": g["query"], "gold": [gc.must, gc.must_not],
                                 "pred": [pc.must, pc.must_not], "errors": [e.__dict__ for e in errs]})
        out[model] = {"n": len(gold), "queries_with_error": queries_with_error, "errors": total,
                      "closed_share": round(closed / total, 3) if total else 0.0,
                      "by_dim": {f"{d}:{k}": n for (d, k), n in counts.most_common()}, "examples": examples}
        print(f"\n{model}: {queries_with_error}/{len(gold)} 題有條件錯誤，共 {total} 個，"
              f"封閉維度佔 {out[model]['closed_share']:.1%}")
        for (d, k), n in counts.most_common():
            print(f"  {d:12s} {k:8s} {n}")
    dest = ROOT / "results/v5/planner_errors.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
