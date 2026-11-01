"""Paired bootstrap CI and randomization p for R-set system comparisons.

  python -m scripts.v5.significance --per-query results/v4/e2e/per_query.jsonl --out results/v5/significance_v4.md
  python -m scripts.v5.significance --per-query ... --pairs pairs.json --show 10

--pairs is a JSON list of {"base", "cand", "metric", "group"}, inline or a file path; without it
the comparisons behind the v4 report's conclusions are rechecked. --show N lists, per
comparison, the N queries where cand loses most to base.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.v5.stats import paired_bootstrap, pair_rows, randomization_test

ROOT = Path(__file__).resolve().parents[2]
V4_CLAIMS = [
    ("prod", "v4s_g12b_merge_namedfix", "ndcg_class", "ALL"),
    ("v4_e4b", "v4_e4b_norerank", "ndcg", "ALL"),
    ("v4_e4b", "v4_e4b_bgem3", "ndcg", "ALL"),
    ("v4_e4b", "v4_e4b_hype", "ndcg", "ALL"),
    ("v4_e4b", "v4_e4b_nocond", "mrr", "lookup"),
    ("v4_e4b", "v4_g12b", "ndcg", "has_cond"),
    ("v4_g12b", "v4_goldplan", "ndcg", "has_cond"),
    ("v4s_g12b_merge_namedfix", "v4s_g12b_merge_namedfix_norerank", "ndcg_class", "ALL"),
    ("v4_g12b_merge_namedfix", "v4s_g12b_merge_namedfix", "pref_align", "has_pref"),
]


def _pairs(arg: str) -> list[tuple[str, str, str, str]]:
    if not arg:
        return V4_CLAIMS
    text = arg if arg.lstrip().startswith("[") else Path(arg).read_text()  # inline JSON is too long for a path
    data = json.loads(text)
    return [(d["base"], d["cand"], d["metric"], d["group"]) for d in data]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", required=True)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.per_query).open(encoding="utf-8")]
    queries = {json.loads(x)["qid"]: json.loads(x)["query"]
               for x in (ROOT / "data/v4/rset/r_gold.jsonl").open(encoding="utf-8")}
    lines = ["| base | cand | group | metric | n | base | cand | 差 | 95% CI | p |", "|" + "---|" * 10]
    details, results = [], []
    for base, cand, metric, group in _pairs(a.pairs):
        qids, x, y = pair_rows(rows, base, cand, metric, group)
        if not qids:
            lines.append(f"| {base} | {cand} | {group} | {metric} | 0 | — | — | — | — | — |")
            continue
        b = paired_bootstrap(x, y)
        p = randomization_test(x, y)
        results.append({"base": base, "cand": cand, "metric": metric, "group": group, "n": b.n,
                        "base_mean": sum(x) / len(x), "cand_mean": sum(y) / len(y),
                        "diff": b.diff, "lo": b.lo, "hi": b.hi, "p": p})
        lines.append(f"| {base} | {cand} | {group} | {metric} | {b.n} | {sum(x) / len(x):.3f} | "
                     f"{sum(y) / len(y):.3f} | {b.diff:+.3f} | [{b.lo:+.3f}, {b.hi:+.3f}] | {p:.4f} |")
        if a.show:
            worst = sorted(zip(qids, x, y), key=lambda t: t[2] - t[1])[: a.show]
            details.append(f"\n**{cand} 比 {base} 差最多的題目（{metric}，{group}）**\n")
            details += [f"- {q} {queries.get(q, '')}：{bx:.3f} → {cy:.3f}" for q, bx, cy in worst if cy < bx]
    text = "\n".join(lines + details) + "\n"
    print(text)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
