"""Online latency per component: what one student query costs, stage by stage.

Measures, with every model resident on the GPU as in deployment:
  load      one-off start-up: course_struct.db, encoder, reranker, index build
  planner   one Ollama call per query; total, prompt tokens, output tokens, decode time
  search    per stage of V4Search.search with the reference plans (planner errors excluded),
            for several reranker settings, with and without a student identity

  python -m scripts.v5.latency --planners gemma4:12b gemma4:e4b --n 248
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.v4.run_e2e import load_r, ref_plan
from src.llm.ollama_http import chat, unload
from src.v4.planner import PLAN_PROMPT, PLAN_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "v5" / "latency.json"
WARMUP = 5
# synthetic number in the 資科 (703) range, 3rd year in 114; not a real student
DEMO_SID = "112703000"


def _pct(xs: list[float]) -> dict:
    a = np.asarray(xs, dtype=float)
    return {"p50": round(float(np.median(a)) * 1000, 1), "p95": round(float(np.percentile(a, 95)) * 1000, 1),
            "mean": round(float(a.mean()) * 1000, 1)}


def bench_planner(model: str, queries: list[str], options: dict | None = None, prompt: str = PLAN_PROMPT,
                  schema: dict = PLAN_SCHEMA) -> dict:
    """Ollama splits each call into load, prompt prefill and decode; the rest is HTTP and JSON."""
    msg = lambda q: [{"role": "user", "content": prompt.replace("{query}", q)}]  # noqa: E731
    for q in queries[:WARMUP]:
        chat(model, msg(q), fmt=schema, options=options)
    tot, pre, dec, load, pt, ot, errs = [], [], [], [], [], [], 0
    for q in queries:
        r = chat(model, msg(q), fmt=schema, options=options)
        if r.error:
            errs += 1
            continue
        tot.append(r.seconds)
        pre.append(r.prompt_seconds)
        dec.append(r.eval_seconds)
        load.append(r.load_seconds)
        pt.append(r.prompt_tokens)
        ot.append(r.output_tokens)
    other = [t - a - b - c for t, a, b, c in zip(tot, pre, dec, load)]
    return {"total_ms": _pct(tot), "prefill_ms": _pct(pre), "decode_ms": _pct(dec), "load_ms": _pct(load),
            "other_ms": _pct(other), "prompt_tokens_p50": int(np.median(pt)),
            "output_tokens_p50": int(np.median(ot)), "output_tokens_p95": int(np.percentile(ot, 95)),
            "decode_tok_per_s": round(float(np.sum(ot) / max(1e-9, np.sum(dec))), 1),
            "prefill_tok_per_s": round(float(np.sum(pt) / max(1e-9, np.sum(pre))), 1),
            "errors": errs, "n": len(tot), "options": options or {}}


def bench_search(search, plans, rows, cfg, identity) -> dict:
    stages: dict[str, list[float]] = {}
    for r in rows[:WARMUP]:
        search.search(plans[r["qid"]], r["query"], 10, cfg, identity=identity)
    for r in rows:
        search.search(plans[r["qid"]], r["query"], 10, cfg, identity=identity)
        for k, v in search.timing.items():
            stages.setdefault(k, []).append(v)
    return {k: _pct(v) for k, v in stages.items()}


def planner_only(a) -> None:
    from src.v5.planner_open import OPEN_PROMPT, OPEN_SCHEMA

    prompt, schema = (OPEN_PROMPT, OPEN_SCHEMA) if a.planner_only == "open" else (PLAN_PROMPT, PLAN_SCHEMA)
    queries = [r["query"] for r in load_r()][: a.n]
    out = {"prompt": a.planner_only, "gpu": {}, "cpu": {}}
    for m in a.planners:
        out["gpu"][m] = bench_planner(m, queries, None, prompt, schema)
        print("gpu", m, json.dumps(out["gpu"][m]["total_ms"]), out["gpu"][m]["output_tokens_p50"])
        unload(m)
    for t in a.cpu_threads:
        for m in a.cpu_planners:
            r = bench_planner(m, queries[: a.cpu_n], {"num_gpu": 0, "num_thread": t}, prompt, schema)
            out["cpu"][f"threads_{t}/{m}"] = r
            print("cpu", t, m, json.dumps(r["total_ms"]))
            unload(m)
    dest = OUT.with_name(f"latency_planner_{a.planner_only}.json")
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2))


def main() -> None:
    from src.rerankers.models import QwenReranker
    from src.retrievers.encoders import SPECS, Encoder
    from src.v4.access import from_student_id
    from src.v4.pipeline import Config, V4Search
    from src.v4.struct_store import load_struct

    ap = argparse.ArgumentParser()
    ap.add_argument("--planners", nargs="*", default=["gemma4:12b", "gemma4:e4b"])
    ap.add_argument("--encoder", default="e5-large-instruct")
    ap.add_argument("--n", type=int, default=248)
    ap.add_argument("--cpu-threads", type=int, nargs="*", default=[12, 4])
    ap.add_argument("--cpu-planners", nargs="*", default=["gemma4:e4b"])
    ap.add_argument("--cpu-n", type=int, default=30, help="CPU planner runs are slow; fewer queries")
    ap.add_argument("--planner-only", default="", choices=["", "v4", "open"],
                    help="only time the planner with this prompt (GPU and CPU), skip the search stages")
    a = ap.parse_args()
    if a.planner_only:
        planner_only(a)
        return

    rows = load_r()[: a.n]
    out: dict = {"n_queries": len(rows), "load_s": {}}
    t = time.time()
    bundle = load_struct(embedding_models=(a.encoder,))
    out["load_s"]["course_struct.db"] = round(time.time() - t, 2)
    t = time.time()
    enc = Encoder(SPECS[a.encoder])
    out["load_s"]["encoder"] = round(time.time() - t, 2)
    rerankers = {}
    for name, kw in {"rr_k20_len1536": {}, "rr_k20_len512": {"max_len": 512}}.items():
        t = time.time()
        rerankers[name] = QwenReranker("0.6B", **kw)
        out["load_s"][name] = round(time.time() - t, 2)
    t = time.time()
    search = V4Search(bundle.catalog, enc, rerankers["rr_k20_len1536"], bundle.aspects, offerings=bundle.offerings,
                      doc_emb=bundle.embeddings.get(a.encoder), aliases=bundle.aliases, assess=bundle.assess)
    out["load_s"]["index_build"] = round(time.time() - t, 2)

    # reranker input size: tokens per (query, doc) pair for the documents it actually reads
    lens = [len(search.reranker._encode("想修資料分析", d)) for d in search.texts]
    out["rerank_pair_tokens"] = {"p50": int(np.median(lens)), "p95": int(np.percentile(lens, 95)),
                                 "share_over_512": round(float(np.mean(np.asarray(lens) > 512)), 3)}

    plans = {r["qid"]: ref_plan(r) for r in rows}
    ident = from_student_id(DEMO_SID, bundle.depts)
    base = dict(merge_offerings=True, named_skips_conditions=True)
    settings = {
        "rerank_k20_len1536": (rerankers["rr_k20_len1536"], Config(**base)),
        "rerank_k10_len1536": (rerankers["rr_k20_len1536"], Config(rerank_k=10, **base)),
        "rerank_k20_len512": (rerankers["rr_k20_len512"], Config(**base)),
        "no_rerank": (None, Config(rerank=False, **base)),
    }
    out["search"] = {}
    for name, (rr, cfg) in settings.items():
        search.reranker = rr
        out["search"][name] = bench_search(search, plans, rows, cfg, None)
        print(name, json.dumps(out["search"][name]["total"]))
    search.reranker = rerankers["rr_k20_len1536"]
    out["search"]["rerank_k20_len1536_with_identity"] = bench_search(search, plans, rows, Config(**base), ident)

    out["planner"] = {}
    queries = [r["query"] for r in rows]
    for m in a.planners:
        out["planner"][m] = bench_planner(m, queries)
        print(m, json.dumps(out["planner"][m]["total_ms"]))

    # CPU-only deployment (src/v4/deploy.py cpu preset): search stages and planner breakdown
    import torch

    out["cpu"] = {}
    del search, rerankers
    torch.cuda.empty_cache()
    for t in a.cpu_threads:
        torch.set_num_threads(t)
        cpu = V4Search(bundle.catalog, Encoder(SPECS[a.encoder], device="cpu"), None, bundle.aspects,
                       offerings=bundle.offerings, doc_emb=bundle.embeddings.get(a.encoder),
                       aliases=bundle.aliases, assess=bundle.assess)
        res = {"search_no_rerank": bench_search(cpu, plans, rows, Config(rerank=False, **base), None)}
        for m in a.cpu_planners:
            res[m] = bench_planner(m, queries[: a.cpu_n], {"num_gpu": 0, "num_thread": t})
            print("cpu", t, m, json.dumps(res[m]["total_ms"]))
        out["cpu"][f"threads_{t}"] = res

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
