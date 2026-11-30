"""One student query end to end, live: open-field planner (prompt v3) + rules + search.

Everything that runs per query is timed together, the planner call included, so the number is
what a student waits for (minus the chat answer). Configurations:
  gpu  e4b planner on the GPU, e5 on the GPU, dense only, Qwen3-Reranker-0.6B top 20 at 512 tokens
  cpu  e4b (or --cpu-planner) on CPU threads, e5 on CPU, dense only, no reranker

  python -m scripts.v5.latency_e2e --mode gpu --n 248
  python -m scripts.v5.latency_e2e --mode cpu --threads 12 --n 40 [--cpu-planner gemma4:12b]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.v4.run_e2e import load_r
from src.llm.ollama_http import unload

ROOT = Path(__file__).resolve().parents[2]
WARMUP = 5


def main() -> None:
    import torch

    from src.retrievers.encoders import SPECS, Encoder
    from src.rerankers.models import QwenReranker
    from src.v4.pipeline import Config, V4Search
    from src.v4.struct_store import load_struct
    from src.v5.planner_open import plan_open

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--cpu-planner", default="gemma4:e4b")
    ap.add_argument("--n", type=int, default=248)
    a = ap.parse_args()

    gpu = a.mode == "gpu"
    model = "gemma4:e4b" if gpu else a.cpu_planner
    options = None if gpu else {"num_gpu": 0, "num_thread": a.threads}
    if not gpu:
        torch.set_num_threads(a.threads)
    device = "cuda" if gpu else "cpu"
    b = load_struct(embedding_models=("e5-large-instruct",))
    rr = QwenReranker("0.6B", max_len=512) if gpu else None
    search = V4Search(b.catalog, Encoder(SPECS["e5-large-instruct"], device=device), rr, b.aspects,
                      offerings=b.offerings, doc_emb=b.embeddings["e5-large-instruct"], aliases=b.aliases,
                      assess=b.assess)
    cfg = Config(use_bm25=False, rerank=gpu, merge_offerings=True, named_skips_conditions=True)
    units = {c.course.unit for c in b.catalog if c.course.unit}
    rows = load_r()[: a.n]

    def one(q: str) -> dict:
        t0 = time.time()
        p, res = plan_open(q, model, units, options)
        t1 = time.time()
        search.search(p, q, 10, cfg)
        return {"total": time.time() - t0, "plan": t1 - t0, "search": time.time() - t1,
                "prefill": res.prompt_seconds, "decode": res.eval_seconds}

    for r in rows[:WARMUP]:
        one(r["query"])
    runs = [one(r["query"]) for r in rows]
    pct = lambda k: {"p50": round(float(np.median([x[k] for x in runs])) * 1000),  # noqa: E731
                     "p95": round(float(np.percentile([x[k] for x in runs], 95)) * 1000)}
    out = {"mode": a.mode, "planner": model, "threads": None if gpu else a.threads, "n": len(runs),
           **{k: pct(k) for k in ("total", "plan", "search", "prefill", "decode")}}
    print(json.dumps(out, ensure_ascii=False))
    dest = ROOT / "results/v5/latency_e2e.jsonl"
    with dest.open("a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    unload(model)


if __name__ == "__main__":
    main()
