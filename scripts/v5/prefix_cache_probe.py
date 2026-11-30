"""Does Ollama reuse the KV cache of the planner prompt's fixed prefix between queries?

The prompt is ~615 tokens of instructions with the query at the very end, so every call after
the first could skip prefilling the shared prefix. Sends the same query twice, then a different
one, and prints the prompt tokens Ollama says it evaluated each time.

  python -m scripts.v5.prefix_cache_probe gemma4:12b gemma4:e4b [--cpu 12]
"""

from __future__ import annotations

import argparse

from src.llm.ollama_http import chat
from src.v4.planner import PLAN_PROMPT, PLAN_SCHEMA
from src.v5.planner_open import OPEN_PROMPT, OPEN_SCHEMA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--cpu", type=int, default=0, help="num_thread for a CPU-only run (num_gpu 0)")
    ap.add_argument("--open", action="store_true", help="probe the open-field prompt (src/v5/planner_open.py)")
    ap.add_argument("--pad", type=int, default=0, help="extra filler lines before the query line")
    a = ap.parse_args()
    opts = {"num_gpu": 0, "num_thread": a.cpu} if a.cpu else None
    prompt, schema = (OPEN_PROMPT, OPEN_SCHEMA) if a.open else (PLAN_PROMPT, PLAN_SCHEMA)
    if a.pad:   # lengthen the fixed prefix only; tests whether reuse needs the prefix past a checkpoint
        head, tail = prompt.rsplit("查詢：{query}", 1)
        prompt = head + "（說明結束）\n" * a.pad + "查詢：{query}" + tail
    for m in a.models:
        for q in ["週三下午的英文授課通識", "週三下午的英文授課通識", "想修資料分析，不要早八", "王小明的統計學甜嗎"]:
            r = chat(m, [{"role": "user", "content": prompt.replace("{query}", q)}], fmt=schema, options=opts)
            print(f"{m:12s} {q:16s} prompt_eval={r.prompt_tokens:4d} prefill={r.prompt_seconds * 1000:7.1f} ms "
                  f"load={r.load_seconds * 1000:7.1f} ms total={r.seconds * 1000:7.1f} ms")


if __name__ == "__main__":
    main()
