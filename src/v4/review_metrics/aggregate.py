"""Per-family aspect scores from per-review annotations.

Every offering of the same course name with the same teacher, in any past term, shares one
score per aspect. For aspect a of family f, over the reviews that mention a:

    score = (Σ wᵢ·sᵢ + k·μ_a) / (Σ wᵢ + k)        wᵢ = 0.5 ** (ageᵢ / half_life)

  sᵢ    the review's value (-2..2, or 1..3 for difficulty and workload)
  ageᵢ  years between the review's term and the reference term (default: newest term seen)
  μ_a   mean of a over all mentions in the data (the prior)
  k     prior strength: a family with few mentions is pulled toward μ_a

Aspects are kept separate: there is no combined score. Each aspect also carries how many
reviews mention it, so a caller can tell 1.4 from 3 mentions apart from 1.4 from 300, and a
few example reviews from each end of the scale, quoted verbatim from the stored text.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from src.v4.review_metrics.schema import ASPECTS, LEVEL_ASPECTS
from src.v4.review_metrics.sources import family_key, term_index


@dataclass(frozen=True)
class Params:
    half_life: float = 3.0      # years
    prior_strength: float = 3.0
    min_mentions: int = 3       # below this the score is None (counts are still reported)
    evidence_per_side: int = 2
    evidence_chars: int = 120   # longer reviews are cut, marked with …
    as_of: str | None = None    # reference term, e.g. '1151'; default newest term in the data


def read_annotations(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def priors(rows: Iterable[dict]) -> dict[str, float]:
    tot, n = defaultdict(float), Counter()
    for r in rows:
        for a in ASPECTS:
            if r.get(a) is not None:
                tot[a] += r[a]
                n[a] += 1
    # an aspect nobody mentioned falls back to the scale's midpoint
    return {a: (tot[a] / n[a] if n[a] else (2.0 if a in LEVEL_ASPECTS else 0.0)) for a in ASPECTS}


def _evidence(items: list[tuple[int, float, str, str]], aspect: str, k: int, chars: int) -> list[dict]:
    """Up to k reviews from each end of the scale: strongest first, then newest, then shortest
    (a short review is more likely to be about this aspect alone)."""
    mid = 2 if aspect in LEVEL_ASPECTS else 0
    quoted = [x for x in items if x[3]]
    hi = sorted((x for x in quoted if x[0] > mid), key=lambda x: (-x[0], -x[1], len(x[3])))[:k]
    lo = sorted((x for x in quoted if x[0] < mid), key=lambda x: (x[0], -x[1], len(x[3])))[:k]
    return [{"value": s, "term": t, "quote": q if len(q) <= chars else q[:chars] + "…"} for s, _, t, q in hi + lo]


def aggregate(rows: list[dict], p: Params = Params()) -> dict[str, dict]:
    if not rows:
        return {}
    ref = term_index(p.as_of) if p.as_of else max(term_index(r["term"]) for r in rows)
    mu = priors(rows)
    fams: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        fams[r["family"]].append(r)
    out = {}
    for fam, rs in fams.items():
        terms = sorted({r["term"] for r in rs})
        aspects = {}
        for a in ASPECTS:
            items = []  # (value, weight, term, quote)
            for r in rs:
                if r.get(a) is None:
                    continue
                age = max(0.0, ref - term_index(r["term"]))
                items.append((r[a], 0.5 ** (age / p.half_life), r["term"], r.get("text", "")))
            n = len(items)
            ws = sum(w for _, w, _, _ in items)
            score = None
            if n and n >= p.min_mentions:
                score = round((sum(s * w for s, w, _, _ in items) + p.prior_strength * mu[a])
                              / (ws + p.prior_strength), 3)
            aspects[a] = {
                "score": score,
                "raw_mean": round(sum(s for s, *_ in items) / n, 3) if n else None,
                "mentions": n,
                "mention_rate": round(n / len(rs), 3),
                "weight": round(ws, 2),
                "dist": dict(sorted(Counter(s for s, *_ in items).items())),
                "evidence": _evidence(items, a, p.evidence_per_side, p.evidence_chars),
            }
        out[fam] = {"family": fam, "n_reviews": len(rs), "first_term": terms[0], "last_term": terms[-1],
                    "n_terms": len(terms), "prompt_version": rs[0].get("prompt_version"), "aspects": aspects}
    return out


def write_metrics(metrics: dict[str, dict], path: Path, params: Params, prior: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": {"params": params.__dict__, "priors": prior}}, ensure_ascii=False) + "\n")
        for m in sorted(metrics.values(), key=lambda m: m["family"]):
            f.write(json.dumps(m, ensure_ascii=False) + "\n")


def load_metrics(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "_meta" not in d:
                out[d["family"]] = d
    return out


def lookup(metrics: dict[str, dict], name: str, teacher: str) -> dict | None:
    """The query side: a new term's course (name, teacher) -> its family's precomputed metrics."""
    return metrics.get(family_key(name, teacher))
