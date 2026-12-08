"""End-to-end evaluation of the v4 pipeline on realistic (R) and synthetic (v3) queries.

Stages:
  plan    cache planner output per model                    data/v4/plans/<model>.jsonl
  run     run one system config, save top-10 per query       results/v4/e2e/<name>.runs.jsonl
  judge   grade every unjudged (need, course) in any run     data/v4/eval/r_qrels.jsonl
  score   metrics per system and per query group             results/v4/e2e/scores.json

Gain of course c for R query q (reference labels from gpt-oss:120b):
  0  if c violates q's hard conditions (DB check)
  lookup queries (named course / teacher): 3 if c is the named course family, else 0
  topical queries: LLM judge grade 0-3 for the need
  condition-only queries: 3
Metrics: nDCG@10, Success@10 (some gain >= 2), Precision@10 (hit = satisfies hard
conditions), MRR@10 on named targets, PrefAlign@5 (mean preference alignment of the
top 5 from aspect evidence, preference queries only), latency.

  python -m scripts.v4.run_e2e plan --planner gemma4:e4b
  python -m scripts.v4.run_e2e run --name v4_full --planner gemma4:e4b --encoder bge-m3 --reranker bge-reranker-v2-m3
  python -m scripts.v4.run_e2e judge && python -m scripts.v4.run_e2e score
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.eval.conditions import satisfies
from src.parsers.base import ConditionResult
from src.v4.catalog import load_catalog, offering_teachers, teacher_match
from src.v4.planner import Plan, grounded_prefs, plan, with_assessment

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / "v4" / "rset"
GOLD = EVAL / "r_gold.jsonl"   # --gold switches the query set (e.g. T2); its qrels live next to it
PLANS = ROOT / "data" / "v4" / "plans"
OUT = ROOT / "results" / "v4" / "e2e"


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", s)


def _norm(s: str) -> str:
    return re.sub(r"[（(].*?[)）]|\s", "", s or "")


def load_r() -> list[dict]:
    return [r for r in (json.loads(x) for x in GOLD.open(encoding="utf-8")) if r.get("ref")]


def qrels_path() -> Path:
    return EVAL / "r_qrels.jsonl" if GOLD == EVAL / "r_gold.jsonl" else GOLD.with_name(GOLD.stem + "_qrels.jsonl")


def ref_plan(r: dict) -> Plan:
    return Plan.from_dict(r["ref"])


# ── plan ─────────────────────────────────────────────────────────────────────

def stage_plan(model: str, workers: int) -> None:
    PLANS.mkdir(parents=True, exist_ok=True)
    path = PLANS / f"{_slug(model)}.jsonl"
    done = {json.loads(x)["qid"] for x in path.open(encoding="utf-8")} if path.exists() else set()
    todo = [r for r in load_r() if r["qid"] not in done]

    def one(r):
        p = plan(r["query"], model)
        return {"qid": r["qid"], "ok": p.ok, "seconds": round(p.seconds, 3), "need": p.need,
                "named_course": p.named_course, "named_teacher": p.named_teacher,
                "must": p.cond.must, "must_not": p.cond.must_not, "prefs": p.prefs, "intents": p.intents}

    with ThreadPoolExecutor(workers) as ex, path.open("a", encoding="utf-8") as f:
        for row in tqdm(ex.map(one, todo), total=len(todo)):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("plans", path)


def load_plans(model: str) -> dict[str, Plan]:
    out = {}
    for x in (PLANS / f"{_slug(model)}.jsonl").open(encoding="utf-8"):
        d = json.loads(x)
        out[d["qid"]] = Plan.from_dict(d, d["seconds"], d["ok"])
    return out


def with_query_assessment(plans: dict[str, Plan], rows: list[dict]) -> dict[str, Plan]:
    """Cached plan rows lose assessment conditions (sanitize() drops the key), so re-derive them
    from each query with the same rules plan() applies; otherwise the R-set never runs the
    assessment filter (found 2026/11/30)."""
    query = {r["qid"]: r["query"] for r in rows}
    return {qid: with_assessment(p, query[qid]) if qid in query else p for qid, p in plans.items()}


def with_query_prefs(plans: dict[str, Plan], rows: list[dict]) -> dict[str, Plan]:
    """Cached plans keep whatever preferences the planner gave when the cache was made; apply the
    evidence check plan() and to_plan() apply now (2026/12/04)."""
    query = {r["qid"]: r["query"] for r in rows}
    return {qid: replace(p, prefs=grounded_prefs(p.prefs, query[qid])) if qid in query else p
            for qid, p in plans.items()}


# ── run ──────────────────────────────────────────────────────────────────────

def stage_run(a) -> None:
    from src.v4.aspects import build_aspects
    from src.v4.pipeline import Config, V4Search

    rows = load_r()
    cat = None if a.struct else load_catalog()
    if a.system == "prod":
        from src.prod_replica import ProdReplica

        s = ProdReplica.build()
        t0 = time.time()
        cands = s.candidates([r["query"] for r in rows], "rrf", 50)
        runs = {r["qid"]: [cid for cid, _ in c[:10]] for r, c in zip(rows, cands)}
        _save(a.name, runs, {"system": "prod", "ms_per_q": round((time.time() - t0) / len(rows) * 1000, 1)})
        return
    enc = rr = None
    if a.encoder:
        from src.retrievers.encoders import SPECS, Encoder

        enc = Encoder(SPECS[a.encoder], device=a.device)
    if a.device == "cpu" and a.threads:
        import torch

        torch.set_num_threads(a.threads)
    if a.reranker:
        from src.rerankers.models import load

        rr = load(a.reranker, device=a.device, max_len=a.rerank_maxlen or None, int8=a.rerank_int8)
    bundle = None
    if a.struct_pg:  # what the backend will do: everything from a release's PostgreSQL schema
        from src.v4.pg_backend import DSN
        from src.v4.struct_store import load_struct_pg

        bundle = load_struct_pg(DSN)
        cat = bundle.catalog
    elif a.struct:  # runtime path: everything from course_struct.db, nothing from 1142.db
        from src.v4.struct_store import load_struct

        bundle = load_struct(embedding_models=(a.encoder,) if a.encoder else ())
        cat = bundle.catalog
    hype = None
    if a.hype:
        hype = {d["course_id"]: d["questions"] for d in (json.loads(x) for x in Path(a.hype).open(encoding="utf-8"))}
    aspects = bundle.aspects if bundle else build_aspects(cat, Path(a.aspects) if a.aspects else None)
    offerings = None
    if a.merge:
        from src.v4.offering import group_offerings

        offerings = bundle.offerings if bundle else group_offerings(cat)
    pg = pg_cond = None
    if a.pg:  # BM25, dense and (with --pg-conditions) the condition mask run in PostgreSQL
        from src.v4.pg_backend import PgRanker, cond_ids, connect

        conn = connect()
        pg = PgRanker(conn, [c.course_id for c in cat], sparse=a.pg)
        if a.pg_conditions:
            pg_cond = lambda cond: cond_ids(conn, cond)  # noqa: E731
    search = V4Search(cat, enc, rr, aspects, hype=hype, offerings=offerings,
                      doc_emb=bundle.embeddings.get(a.encoder) if bundle else None,
                      aliases=bundle.aliases if bundle else None, assess=bundle.assess if bundle else None,
                      pg=pg, pg_conditions=pg_cond)
    cfg = Config(use_conditions=not a.no_cond, use_named=not a.no_named, use_dense=enc is not None,
                 rerank=rr is not None, use_prefs=not a.no_prefs, use_hype=hype is not None,
                 use_bm25=not a.no_bm25, merge_offerings=a.merge, named_skips_conditions=a.named_fix,
                 soft_weight=a.soft_weight, named_dual=a.named_dual, rerank_k=a.rerank_k,
                 listwise_model=a.listwise, listwise_n=a.listwise_n, listwise_gate=a.listwise_gate)
    plans = ({r["qid"]: ref_plan(r) for r in rows} if a.planner == "reference"
             else with_query_prefs(with_query_assessment(load_plans(a.planner), rows), rows))
    if a.raw_query:  # baseline: no planning at all, the sentence goes straight to retrieval
        plans = {r["qid"]: Plan(need=r["query"]) for r in rows}
    if a.text_raw:  # ablation: keep the plan's conditions, but retrieve with the full sentence
        for r in rows:
            plans[r["qid"]].need = r["query"]
    runs, times, plan_s, rr_times, f_times, r_times = {}, [], [], [], [], []
    for r in tqdm(rows):
        p = plans.get(r["qid"]) or Plan(need=r["query"])  # a failed or interrupted planning run
        hits = search.search(p, r["query"], 10, cfg)
        runs[r["qid"]] = [h.course_id for h in hits]
        times.append(search.timing["total"])
        rr_times.append(search.timing.get("rerank", 0.0))
        f_times.append(search.timing.get("filter", 0.0))
        r_times.append(search.timing.get("retrieve", 0.0))
        plan_s.append(p.seconds)
    _save(a.name, runs, {"system": "v4", "struct": a.struct, "planner": a.planner, "encoder": a.encoder, "reranker": a.reranker,
                         "hype": bool(hype), "cfg": cfg.__dict__, "raw_query": a.raw_query,
                         "search_ms_p50": round(float(np.median(times)) * 1000, 1),
                         "search_ms_p95": round(float(np.percentile(times, 95)) * 1000, 1),
                         "rerank_ms_p50": round(float(np.median(rr_times)) * 1000, 1),
                         "device": a.device, "threads": a.threads, "rerank_k": a.rerank_k,
                         "rerank_maxlen": a.rerank_maxlen, "rerank_int8": a.rerank_int8,
                         "pg": a.pg, "pg_conditions": a.pg_conditions,
                         "filter_ms_p50": round(float(np.median(f_times)) * 1000, 1),
                         "retrieve_ms_p50": round(float(np.median(r_times)) * 1000, 1),
                         "plan_s_p50": round(float(np.median(plan_s)), 3) if plan_s else 0})


def _save(name: str, runs: dict, meta: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.runs.jsonl").open("w", encoding="utf-8") as f:
        for qid, ranked in runs.items():
            f.write(json.dumps({"qid": qid, "ranked": ranked}, ensure_ascii=False) + "\n")
    (OUT / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(name, json.dumps(meta, ensure_ascii=False)[:300])


def load_runs() -> dict[str, dict[str, list[str]]]:
    return {f.name.removesuffix(".runs.jsonl"): {json.loads(x)["qid"]: json.loads(x)["ranked"]
                                                 for x in f.open(encoding="utf-8")}
            for f in sorted(OUT.glob("*.runs.jsonl"))}


# ── judge ────────────────────────────────────────────────────────────────────

def _is_lookup(r: dict) -> bool:
    return bool(r["ref"].get("named_course") or r["ref"].get("named_teacher"))


def stage_judge(workers: int) -> None:
    from scripts.build_eval_v3 import judge_doc
    from src.eval.judge import judge

    rows = {r["qid"]: r for r in load_r()}
    by_id = {c.course_id: c.course for c in load_catalog(with_reviews=False)}
    qpath = qrels_path()
    have = set()
    if qpath.exists():
        have = {(d["qid"], d["course_id"]) for d in (json.loads(x) for x in qpath.open(encoding="utf-8"))}
    todo = sorted({(qid, cid) for run in load_runs().values() for qid, ranked in run.items()
                   for cid in ranked[:10] if qid in rows and rows[qid]["ref"]["need"].strip()
                   and (qid, cid) not in have and cid in by_id})
    print("judging", len(todo))

    def one(pair):
        qid, cid = pair
        return judge(rows[qid]["ref"]["need"], cid, judge_doc(by_id[cid]))

    with ThreadPoolExecutor(workers) as ex:
        grades = list(tqdm(ex.map(one, todo), total=len(todo)))
    with qpath.open("a", encoding="utf-8") as f:
        for (qid, cid), g in zip(todo, grades):
            f.write(json.dumps({"qid": qid, "course_id": cid, "grade": max(g, 0)}, ensure_ascii=False) + "\n")


# ── score ────────────────────────────────────────────────────────────────────

@dataclass
class ScoreContext:
    """Everything per-query scoring reads; built once per score stage."""
    meta: dict[str, dict]                     # course_id -> condition meta
    cmap: dict[str, object]                   # course_id -> catalog course (.course.name / .teacher)
    aspects: dict[str, dict]                  # course_id -> aspect scores
    qrels: dict[str, dict[str, int]]          # qid -> course_id -> judge grade
    key_of: dict[str, tuple] = field(default_factory=dict)         # course_id -> class key
    members: dict[tuple, list[str]] = field(default_factory=dict)  # class key -> course_ids
    ideal: dict[str, float] = field(default_factory=dict)          # qid -> ideal DCG by course code
    ideal_class: dict[str, float] = field(default_factory=dict)    # qid -> ideal DCG by class


def _dcg(gains: list[int]) -> float:
    return sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(gains))


def _offering(ref: dict, ctx: ScoreContext) -> str:
    """The named teachers that count as a hit. A named teacher who does not teach the named
    course this term drops out, the same rule as V4Search._named_teachers: for 統計學黃琴唐跟徐漢陽
    any 統計學 is the right answer, shown with a notice (r193, 2026/11/30)."""
    named_t = ref.get("named_teacher") or ""
    if not (named_t and ref.get("named_course")):
        return named_t
    want = _norm(ref["named_course"])
    offered = [c.course.teacher for c in ctx.cmap.values() if want in _norm(c.course.name)]
    return "、".join(offering_teachers(named_t, offered)[0]) if offered else named_t


def gain(r: dict, cid: str, ctx: ScoreContext) -> int | None:
    ref = r["ref"]
    if cid not in ctx.meta:
        return 0
    cond = ConditionResult(must=ref["must"], must_not=ref["must_not"])
    if (cond.must or cond.must_not) and not satisfies(ctx.meta[cid], cond):
        return 0
    if _is_lookup(r) and not ref["need"].strip():
        c = ctx.cmap[cid].course
        ok_c = not ref.get("named_course") or _norm(ref["named_course"]) in _norm(c.name)
        teachers = _offering(ref, ctx)
        ok_t = not teachers or teacher_match(teachers, c.teacher)
        return 3 if ok_c and ok_t else 0
    if ref["need"].strip():
        return ctx.qrels.get(r["qid"], {}).get(cid)
    return 3


def _cgain(r: dict, key, ctx: ScoreContext) -> int | None:
    known = [g for g in (gain(r, c, ctx) for c in ctx.members[key]) if g is not None]
    return max(known) if known else None


def ideal_dcg(r: dict, ctx: ScoreContext) -> float:
    pool = ctx.qrels.get(r["qid"], {}) if r["ref"]["need"].strip() else ctx.meta
    return _dcg(sorted((gain(r, c, ctx) or 0 for c in pool), reverse=True)[:10])


def ideal_class_dcg(r: dict, ctx: ScoreContext) -> float:
    keys = ({ctx.key_of[c] for c in ctx.qrels.get(r["qid"], {}) if c in ctx.key_of} if r["ref"]["need"].strip()
            else set(ctx.members))
    return _dcg(sorted((_cgain(r, k, ctx) or 0 for k in keys), reverse=True)[:10])


def _pref_align(r: dict, top: list[str], ctx: ScoreContext) -> float | None:
    prefs = [p for p in r["ref"].get("prefs", []) if p.get("want") in ("low", "high")]
    vals = []
    for cid in top[:5]:
        for p in prefs:
            v = ctx.aspects.get(cid, {}).get(p["aspect"])
            if v is not None:
                vals.append((3 - v) / 2 if p["want"] == "low" else (v - 3) / 2)
    return float(np.mean(vals)) if vals else None


def query_metrics(r: dict, ranked: list[str], ctx: ScoreContext) -> tuple[list[str], dict] | None:
    """(groups, metrics) for one query's top 10. None: the R-set does not score this query.
    Empty groups: a preference-only query whose top 5 has no aspect evidence."""
    if {"out_of_scope", "unsupported"} & set(r["ref"].get("intents", [])):
        return None
    qid, ref = r["qid"], r["ref"]
    if qid not in ctx.ideal:
        ctx.ideal[qid] = ideal_dcg(r, ctx)
        ctx.ideal_class[qid] = ideal_class_dcg(r, ctx)
    raw = [gain(r, c, ctx) for c in ranked[:10]]
    g = [x or 0 for x in raw]
    m = {"ndcg": _dcg(g) / ctx.ideal[qid] if ctx.ideal[qid] else 0.0,
         "success": float(any(x >= 2 for x in g)),
         "judged": sum(x is not None for x in raw) / max(1, len(raw))}
    seen, cg = set(), []
    for c in ranked[:10]:
        key = ctx.key_of.get(c, c)
        cg.append(0 if key in seen or key not in ctx.members else (_cgain(r, key, ctx) or 0))
        seen.add(key)
    m["ndcg_class"] = _dcg(cg) / ctx.ideal_class[qid] if ctx.ideal_class[qid] else 0.0
    m["distinct"] = len(seen)
    cond = ConditionResult(must=ref["must"], must_not=ref["must_not"])
    if cond.must or cond.must_not:
        m["p_cond"] = (sum(satisfies(ctx.meta[c], cond) for c in ranked[:10] if c in ctx.meta)
                       / max(1, len(ranked[:10])))
    if _is_lookup(r) and not ref["need"].strip():
        rank = next((i for i, x in enumerate(g) if x == 3), None)
        m["mrr"] = 1 / (rank + 1) if rank is not None else 0.0
        m["hit1"] = float(rank == 0)
    pa = _pref_align(r, ranked, ctx)
    if pa is not None and ref.get("prefs"):
        m["pref_align"] = pa
    pref_only = not ref["need"].strip() and not _is_lookup(r) and not (cond.must or cond.must_not)
    if pref_only:  # every course "matches"; only the preference ordering is measurable
        if "pref_align" not in m:
            return [], {}
        return ["pref_only", "has_pref"], {"pref_align": m["pref_align"]}
    groups = ["ALL", "lookup" if _is_lookup(r) else ("topic" if ref["need"].strip() else "cond_only")]
    if cond.must or cond.must_not:
        groups.append("has_cond")
    if ref.get("prefs"):
        groups.append("has_pref")
    return groups, m


def stage_score(aspect_file: str) -> None:
    from src.v4.aspects import build_aspects
    from src.v4.offering import group_offerings

    rows = {r["qid"]: r for r in load_r()}
    cat = load_catalog()
    qrels: dict[str, dict[str, int]] = {}
    qpath = qrels_path()
    if qpath.exists():
        for x in qpath.open(encoding="utf-8"):
            d = json.loads(x)
            qrels.setdefault(d["qid"], {})[d["course_id"]] = d["grade"]
    # class level: cross-listed codes of one class count once, gain = best member gain
    offs = group_offerings(cat)
    ctx = ScoreContext(meta={c.course_id: c.meta for c in cat}, cmap={c.course_id: c for c in cat},
                       aspects=build_aspects(cat, Path(aspect_file) if aspect_file else None), qrels=qrels,
                       key_of={cid: o.key for o in offs for cid in o.course_ids},
                       members={o.key: o.course_ids for o in offs})
    out, per_query = {}, []
    for name, run in load_runs().items():
        groups: dict[str, list[dict]] = {}
        for qid, ranked in run.items():
            r = rows.get(qid)
            res = query_metrics(r, ranked, ctx) if r is not None else None
            if res is None or not res[0]:
                continue
            kinds, m = res
            per_query.append({"system": name, "qid": qid, "groups": kinds, **m})
            for k in kinds:
                groups.setdefault(k, []).append(m)
        out[name] = {k: {"n": len(v)} | {key: round(float(np.mean([x[key] for x in v if key in x])), 4)
                                          for key in sorted({kk for x in v for kk in x})}
                     for k, v in groups.items()}
        meta_path = OUT / f"{name}.meta.json"
        if meta_path.exists():
            out[name]["_meta"] = json.loads(meta_path.read_text())
    (OUT / "scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    with (OUT / "per_query.jsonl").open("w", encoding="utf-8") as f:
        for row in per_query:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    hdr = (f"{'system':30s} {'nDCG':>6s} {'Succ':>6s} {'Pcond':>6s} {'MRR':>6s} {'Pref@5':>6s} {'topic':>6s} "
           f"{'judged':>6s} {'nDCGcls':>7s} {'distinct':>8s}")
    print(hdr)
    for name, g in out.items():
        a = g.get("ALL", {})
        print(f"{name:30s} {a.get('ndcg', 0):6.3f} {a.get('success', 0):6.3f} "
              f"{g.get('has_cond', {}).get('p_cond', float('nan')):6.3f} {g.get('lookup', {}).get('mrr', float('nan')):6.3f} "
              f"{g.get('has_pref', {}).get('pref_align', float('nan')):6.3f} {g.get('topic', {}).get('ndcg', float('nan')):6.3f} "
              f"{a.get('judged', 0):6.2f} {a.get('ndcg_class', 0):7.3f} {a.get('distinct', 0):8.2f}")


def main() -> None:
    global OUT, GOLD
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["plan", "run", "judge", "score"])
    p.add_argument("--planner", default="gemma4:e4b")
    p.add_argument("--name", default="")
    p.add_argument("--system", default="v4", choices=["v4", "prod"])
    p.add_argument("--encoder", default="")
    p.add_argument("--reranker", default="")
    p.add_argument("--device", default="cuda", help="encoder and reranker device")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads when --device cpu")
    p.add_argument("--rerank-k", type=int, default=20)
    p.add_argument("--rerank-maxlen", "--rerank-max-len", dest="rerank_maxlen", type=int, default=0,
                   help="truncate each (query, course) pair; 0 keeps the reranker default (Qwen3 1536)")
    p.add_argument("--rerank-int8", action="store_true", help="dynamic int8 quantisation (CPU)")
    p.add_argument("--pg", choices=["", "whitespace", "ngram", "jieba"], default="",
                   help="rank in PostgreSQL (V4_PG_DSN) with this pg_search tokenizer")
    p.add_argument("--pg-conditions", action="store_true", help="hard conditions as SQL WHERE")
    p.add_argument("--struct-pg", action="store_true",
                   help="load courses from V4_PG_DSN's V4_PG_SCHEMA schema (use with --pg); no SQLite at all")
    p.add_argument("--hype", default="")
    p.add_argument("--aspects", default="")
    p.add_argument("--no-cond", action="store_true")
    p.add_argument("--no-named", action="store_true")
    p.add_argument("--no-prefs", action="store_true")
    p.add_argument("--no-bm25", action="store_true")
    p.add_argument("--raw-query", action="store_true")
    p.add_argument("--text-raw", action="store_true")
    p.add_argument("--merge", action="store_true", help="one hit per class (cross-listed codes merged)")
    p.add_argument("--named-fix", action="store_true", help="named-course queries skip condition filtering")
    p.add_argument("--struct", action="store_true", help="read courses, aspects, vectors, aliases from course_struct.db")
    p.add_argument("--listwise", default="", help="Ollama model for listwise reordering of the head (C1)")
    p.add_argument("--listwise-n", type=int, default=30)
    p.add_argument("--listwise-gate", action="store_true", help="no listwise for plans with preferences or names")
    p.add_argument("--soft-weight", type=float, default=0.0, help="bonus for plan.cond.should (vote plans)")
    p.add_argument("--named-dual", action="store_true", help="named lookup unfiltered beside the filtered search")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gold", default="", help="query set other than the R-set, e.g. data/v5/tset/t2_draft.jsonl")
    p.add_argument("--out-dir", default=str(OUT), help="where runs, scores.json and per_query.jsonl live")
    a = p.parse_args()
    OUT = Path(a.out_dir)
    if a.gold:
        GOLD = Path(a.gold)
    if a.stage == "plan":
        stage_plan(a.planner, a.workers)
    elif a.stage == "run":
        stage_run(a)
    elif a.stage == "judge":
        stage_judge(a.workers)
    else:
        stage_score(a.aspects)


if __name__ == "__main__":
    main()
