"""Course review metrics: annotate each review, aggregate per family, look a course up.

Preprocessing (run once per prompt version, again when new reviews arrive):

  python -m scripts.v4.review_metrics stats    --legacy-sql academic.sql --db 1151.db
  python -m scripts.v4.review_metrics annotate --legacy-sql academic.sql --db 1151.db \\
      --model qwen3.8:27b --offered-in 1151.db [--sample-families 30]
  python -m scripts.v4.review_metrics aggregate --annotations data/v4/review_metrics/annotations_v2_qwen3.8_27b.jsonl

Query (reads the metrics file only):

  python -m scripts.v4.review_metrics show --metrics data/v4/review_metrics/metrics_v2_qwen3.8_27b.jsonl \\
      --db 1151.db --course-id 1151000348011

--legacy-sql is a pg_dump of the old academic DB (public.course + public.rate);
--db is an NCCUCourse sqlite scrape (RATE and/or COURSE) and may be repeated.
Endpoint: V4_OPENAI_BASE_URL and V4_OPENAI_API_KEY (environment or .env).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sqlite3
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "v4" / "review_metrics"


def _load(a):
    from src.v4.review_metrics.sources import load_reviews
    if not a.legacy_sql and not a.db:
        sys.exit("give --legacy-sql and/or --db")
    reviews, st = load_reviews(a.legacy_sql, a.db)
    print(f"rows {st.rows}  duplicates {st.duplicates}  trivial {st.trivial}  "
          f"no course row {st.no_course}  kept {st.kept}", file=sys.stderr)
    return reviews


def _offered_families(db: Path) -> set[str]:
    from src.v4.review_metrics.sources import family_key
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return {family_key(n or "", t or "") for n, t in con.execute("SELECT name, teacher FROM COURSE")}
    finally:
        con.close()


def _select(reviews, a):
    if a.offered_in:
        fams = _offered_families(a.offered_in)
        reviews = [r for r in reviews if r.family in fams]
    if a.family:
        reviews = [r for r in reviews if r.family in set(a.family)]
    if a.sample_families:
        fams = sorted({r.family for r in reviews})
        keep = set(random.Random(a.seed).sample(fams, min(a.sample_families, len(fams))))
        reviews = [r for r in reviews if r.family in keep]
    reviews.sort(key=lambda r: (r.family, r.course_id, r.row_id))
    if a.limit:
        reviews = reviews[:a.limit]
    return reviews


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", s).strip("_")


def cmd_stats(a) -> None:
    reviews = _select(_load(a), a)
    by_fam = Counter(r.family for r in reviews)
    sizes = sorted(by_fam.values())
    terms = Counter(r.term for r in reviews)
    print(f"reviews {len(reviews)}  families {len(by_fam)}  terms {min(terms)}..{max(terms)}")
    if sizes:
        print(f"reviews per family: median {statistics.median(sizes)}  max {sizes[-1]}  "
              f">=3 {sum(s >= 3 for s in sizes)}  >=20 {sum(s >= 20 for s in sizes)}")
        chars = sum(len(r.text) for r in reviews)
        print(f"characters {chars}  batches of 20: {-(-len(reviews) // 20)}")


def cmd_annotate(a) -> None:
    from tqdm import tqdm

    from src.v4.review_metrics import annotate
    from src.v4.review_metrics.prompt import PROMPT_VERSION

    reviews = _select(_load(a), a)
    out = a.out or OUT / f"annotations_{PROMPT_VERSION}_{_slug(a.model)}.jsonl"
    model = annotate.make_model(a.model)
    extra = json.loads(a.extra_body) if a.extra_body else None
    bar = tqdm(total=len(reviews), unit="review")

    def progress(done: int, total: int) -> None:
        bar.total = total
        bar.n = done
        bar.refresh()

    stats = asyncio.run(annotate.run(
        reviews, model, a.model, out, batch_size=a.batch_size, workers=a.workers,
        output_mode=a.output_mode, temperature=a.temperature, extra_body=extra, stream=not a.no_stream,
        progress=progress))
    bar.close()
    print(json.dumps(stats), "->", out)


def cmd_aggregate(a) -> None:
    from src.v4.review_metrics.aggregate import (
        Params,
        aggregate,
        priors,
        read_annotations,
        write_metrics,
    )
    rows = read_annotations(a.annotations)
    versions = Counter(r["prompt_version"] for r in rows)
    if len(versions) > 1:
        sys.exit(f"annotations mix prompt versions {dict(versions)}; aggregate one version at a time")
    p = Params(half_life=a.half_life, prior_strength=a.prior_strength, min_mentions=a.min_mentions, as_of=a.as_of)
    metrics = aggregate(rows, p)
    out = a.out or a.annotations.with_name(a.annotations.name.replace("annotations_", "metrics_"))
    write_metrics(metrics, out, p, priors(rows))
    print(f"families {len(metrics)} from {len(rows)} annotated reviews -> {out}")


def cmd_show(a) -> None:
    from src.v4.review_metrics.aggregate import load_metrics, lookup
    from src.v4.review_metrics.schema import ASPECTS, LABELS
    metrics = load_metrics(a.metrics)
    if a.course_id:
        con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
        row = con.execute("SELECT name, teacher FROM COURSE WHERE id = ?", (a.course_id,)).fetchone()
        con.close()
        if not row:
            sys.exit(f"{a.course_id} not in {a.db}")
        name, teacher = row
    else:
        name, teacher = a.name, a.teacher
    m = lookup(metrics, name, teacher)
    print(f"{name} / {teacher}")
    if not m:
        print("  no past reviews for this course name + teacher")
        return
    if a.json:
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return
    if not a.detail:   # the query result: one weighted score per aspect ("-" when too few reviews mention it)
        for k in ASPECTS:
            sc = m["aspects"][k]["score"]
            print(f"  {LABELS[k]:6s} " + ("  -" if sc is None else f"{sc:+.2f}" if k not in ("difficulty", "workload")
                                          else f" {sc:.2f}"))
        return
    print(f"  {m['n_reviews']} reviews, {m['n_terms']} terms ({m['first_term']}..{m['last_term']})")
    for k in ASPECTS:
        x = m["aspects"][k]
        s = "  -  " if x["score"] is None else f"{x['score']:+.2f}" if k not in ("difficulty", "workload") \
            else f"{x['score']:.2f}"
        print(f"  {LABELS[k]:6s} {s}   mentions {x['mentions']:4d}  dist {x['dist']}")
        mid = 2 if k in ("difficulty", "workload") else 0
        ev = x["evidence"]
        if a.quotes is not None:   # per end of the scale
            ev = [e for e in ev if e["value"] > mid][:a.quotes] + [e for e in ev if e["value"] < mid][:a.quotes]
        for e in ev:
            q = " ".join(e["quote"].split())
            if a.width and len(q) > a.width:
                q = q[:a.width].rstrip("…") + "…"
            v = f"{e['value']:+d}" if k not in ("difficulty", "workload") else f" {e['value']}"
            print(f"      {v} {e['term']} 「{q}」")


def cmd_label(a) -> None:
    """Annotate reviews given on the command line and print what the model returned."""
    from src.v4.review_metrics import annotate
    from src.v4.review_metrics.prompt import user_prompt
    from src.v4.review_metrics.schema import ASPECTS, LABELS, LEVEL_ASPECTS

    texts = a.text
    extra = json.loads(a.extra_body) if a.extra_body else None
    agent = annotate.make_agent(annotate.make_model(a.model), len(texts), extra_body=extra)
    result = asyncio.run(agent.run(user_prompt(texts), event_stream_handler=annotate._drain))
    print("model output:", result.output.model_dump_json())
    for t, row in zip(texts, result.output.rows, strict=True):
        print(f"\n「{t}」")
        for k, v in zip(ASPECTS, row, strict=True):
            shown = "null" if v is None else (f"{v}" if k in LEVEL_ASPECTS else f"{v:+d}")
            print(f"  {LABELS[k]:6s} {k:11s} {shown}")


def _course(a) -> tuple[str, str]:
    if a.course_id:
        con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
        row = con.execute("SELECT name, teacher FROM COURSE WHERE id = ?", (a.course_id,)).fetchone()
        con.close()
        if not row:
            sys.exit(f"{a.course_id} not in {a.db}")
        return row
    return a.name, a.teacher


def cmd_explain(a) -> None:
    """Show how one aspect's score for one course is computed from its reviews."""
    from src.v4.review_metrics.aggregate import Params, read_annotations
    from src.v4.review_metrics.schema import LABELS
    from src.v4.review_metrics.sources import family_key, term_index

    with a.metrics.open(encoding="utf-8") as f:
        meta = json.loads(f.readline())["_meta"]
    p, mu = Params(**meta["params"]), meta["priors"][a.aspect]
    name, teacher = _course(a)
    fam = family_key(name, teacher)
    rows = [r for r in read_annotations(a.annotations) if r["family"] == fam and r.get(a.aspect) is not None]
    if not rows:
        sys.exit(f"{name} / {teacher}: no review mentions {a.aspect}")
    ref = term_index(p.as_of) if p.as_of else max(term_index(r["term"]) for r in rows)
    by_term: dict[str, list[int]] = {}
    for r in rows:
        by_term.setdefault(r["term"], []).append(r[a.aspect])
    print(f"{name} / {teacher}  {LABELS[a.aspect]} ({a.aspect})")
    print(f"  reference term {p.as_of or ref}, half-life {p.half_life:g} years, prior k={p.prior_strength:g}, "
          f"mu={mu:+.3f} (mean over all courses)")
    print(f"  {'term':>5} {'age':>4} {'weight':>6}  {'n':>3}  values{'':14} {'Σw·s':>7}")
    sw = sws = 0.0
    for t in sorted(by_term, reverse=True):
        age = max(0.0, ref - term_index(t))
        w = 0.5 ** (age / p.half_life)
        vs = by_term[t]
        sw += w * len(vs)
        sws += w * sum(vs)
        vals = " ".join(f"{v:+d}" for v in sorted(vs, reverse=True))
        if len(vals) > 20:
            vals = vals[:19] + "…"
        print(f"  {t:>5} {age:4.1f} {w:6.3f}  {len(vs):3d}  {vals:20s} {w * sum(vs):+7.2f}")
    raw = sum(r[a.aspect] for r in rows) / len(rows)
    score = (sws + p.prior_strength * mu) / (sw + p.prior_strength)
    print(f"  plain mean          = {raw:+.3f}  ({len(rows)} mentions)")
    print(f"  recency-weighted    = Σw·s / Σw = {sws:+.2f} / {sw:.2f} = {sws / sw:+.3f}")
    print("  score (with prior)  = (Σw·s + k·mu) / (Σw + k)")
    print(f"                      = ({sws:+.2f} + {p.prior_strength:g}×{mu:+.3f}) / ({sw:.2f} + {p.prior_strength:g})"
          f" = {score:+.3f}")


def main() -> None:
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def sources(sp):
        sp.add_argument("--legacy-sql", type=Path)
        sp.add_argument("--db", type=Path, action="append", default=[])
        sp.add_argument("--offered-in", type=Path, help="keep families offered in this term's sqlite DB")
        sp.add_argument("--family", action="append", default=[], help="name|teacher (repeatable)")
        sp.add_argument("--sample-families", type=int, default=0)
        sp.add_argument("--limit", type=int, default=0, help="at most N reviews (after the filters)")
        sp.add_argument("--seed", type=int, default=7)

    s = sub.add_parser("stats")
    sources(s)
    s.set_defaults(fn=cmd_stats)

    s = sub.add_parser("annotate")
    sources(s)
    s.add_argument("--model", required=True)
    s.add_argument("--out", type=Path)
    s.add_argument("--batch-size", type=int, default=20)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--output-mode", choices=["tool", "native", "prompted"], default="native",
                   help="native: JSON schema in response_format, decoding constrained by the server")
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--no-stream", action="store_true", help="plain requests (proxies may time them out)")
    s.add_argument("--extra-body", default='{"reasoning_effort": "none"}',
                   help="JSON merged into each request body; '' to send nothing extra")
    s.set_defaults(fn=cmd_annotate)

    s = sub.add_parser("aggregate")
    s.add_argument("--annotations", type=Path, required=True)
    s.add_argument("--out", type=Path)
    s.add_argument("--half-life", type=float, default=3.0)
    s.add_argument("--prior-strength", type=float, default=3.0)
    s.add_argument("--min-mentions", type=int, default=3)
    s.add_argument("--as-of", help="reference term for recency, e.g. 1151")
    s.set_defaults(fn=cmd_aggregate)

    s = sub.add_parser("show")
    s.add_argument("--metrics", type=Path, required=True)
    s.add_argument("--db", type=Path, help="sqlite DB with this term's COURSE table")
    s.add_argument("--course-id")
    s.add_argument("--name")
    s.add_argument("--teacher")
    s.add_argument("--json", action="store_true")
    s.add_argument("--detail", action="store_true", help="also print mentions, distribution and quotes")
    s.add_argument("--quotes", type=int, default=None, help="with --detail: quotes per end of the scale (default: all stored)")
    s.add_argument("--width", type=int, default=None, help="with --detail: cut each quote to this many characters")
    s.set_defaults(fn=cmd_show)

    from src.v4.review_metrics.schema import ASPECTS

    s = sub.add_parser("label", help="annotate reviews given on the command line")
    s.add_argument("--model", required=True)
    s.add_argument("--text", action="append", required=True)
    s.add_argument("--extra-body", default='{"reasoning_effort": "none"}')
    s.set_defaults(fn=cmd_label)

    s = sub.add_parser("explain", help="how one aspect's score for one course is computed")
    s.add_argument("--metrics", type=Path, required=True)
    s.add_argument("--annotations", type=Path, required=True)
    s.add_argument("--db", type=Path)
    s.add_argument("--course-id")
    s.add_argument("--name")
    s.add_argument("--teacher")
    s.add_argument("--aspect", required=True, choices=ASPECTS)
    s.set_defaults(fn=cmd_explain)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
