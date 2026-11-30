"""Annotate every review on six aspects with an LLM behind an OpenAI-compatible endpoint.

One call labels a batch of reviews (default 20). Requests are streamed by default: a proxy
in front of the endpoint (Cloudflare: 120 s) drops non-streamed replies that take longer. The reply is validated against
schema.Batch by pydantic-ai; a reply with missing or extra ids is sent back for a retry.
Results are appended to a JSONL file, one line per review, so an interrupted run resumes
where it stopped and a review is never paid for twice under the same prompt version.

Endpoint settings describe the machine, not the data, so they come from the environment,
the same variables the planner uses (src/llm/openai_http.py):

  V4_OPENAI_BASE_URL  e.g. https://api.openai.com/v1 or http://localhost:11434/v1
  V4_OPENAI_API_KEY   bearer token (any string for endpoints without auth)
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal

from openai import AsyncOpenAI
from pydantic_ai import Agent, ModelRetry, NativeOutput, PromptedOutput, ToolOutput
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from src.v4.review_metrics.prompt import PROMPT_VERSION, SYSTEM_PROMPT, user_prompt
from src.v4.review_metrics.schema import Batch, row_scores
from src.v4.review_metrics.sources import Review

OutputMode = Literal["tool", "native", "prompted"]


def make_model(model_name: str, base_url: str | None = None, api_key: str | None = None,
               timeout: float = 600) -> OpenAIChatModel:
    base_url = base_url or os.environ.get("V4_OPENAI_BASE_URL")
    if not base_url:
        raise ValueError("V4_OPENAI_BASE_URL is not set")
    api_key = api_key or os.environ.get("V4_OPENAI_API_KEY") or "unused"
    # no SDK retries: a timed-out request keeps generating on the server, so retrying it
    # only queues more work; failed batches are logged and retried on the next run instead
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=timeout)
    return OpenAIChatModel(model_name, provider=OpenAIProvider(openai_client=client))


def make_agent(model: Model | str, n: int, output_mode: OutputMode = "native",
               temperature: float | None = 0.0, extra_body: dict | None = None,
               retries: int = 2) -> Agent[None, Batch]:
    """An agent for one batch of n reviews; a reply without exactly n rows is sent back for a
    retry. output_mode: 'tool' (function calling), 'native' (json_schema
    response_format) or 'prompted' (schema in the prompt): pick what the endpoint supports."""
    wrap = {"tool": ToolOutput, "native": NativeOutput, "prompted": PromptedOutput}[output_mode]
    settings = ModelSettings()
    if temperature is not None:
        settings["temperature"] = temperature
    if extra_body:
        settings["extra_body"] = extra_body   # e.g. {"reasoning_effort": "none"} on Ollama/LiteLLM
    agent = Agent(model, output_type=wrap(Batch), instructions=SYSTEM_PROMPT,
                  model_settings=settings, retries=retries)

    @agent.output_validator
    def _rows(out: Batch) -> Batch:
        if len(out.rows) != n:
            raise ModelRetry(f"有 {n} 則評價，rows 要剛好 {n} 列(依編號順序),收到 {len(out.rows)} 列")
        return out

    return agent


def to_records(batch: Batch, reviews: list[Review], model_name: str) -> list[dict]:
    # the text is stored so aggregate can quote reviews without re-reading the sources
    return [{"rid": r.rid, "family": r.family, "term": r.term, "text_hash": r.text_hash,
             "prompt_version": PROMPT_VERSION, "model": model_name, **row_scores(row), "text": r.text}
            for r, row in zip(reviews, batch.rows, strict=True)]


async def _drain(_ctx, events) -> None:
    async for _ in events:
        pass


async def annotate_batch(agent: Agent[None, Batch], reviews: list[Review], model_name: str,
                         stream: bool = True) -> list[dict]:
    # an event_stream_handler makes pydantic-ai send streamed requests
    result = await agent.run(user_prompt([r.text for r in reviews]), event_stream_handler=_drain if stream else None)
    return to_records(result.output, reviews, model_name)


def done_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    keys = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                keys.add((d["rid"], d["text_hash"]))
    return keys


def batched(xs: list, n: int) -> Iterable[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


async def run(reviews: list[Review], model: Model, model_name: str, out_path: Path, *,
              batch_size: int = 20, workers: int = 4, output_mode: OutputMode = "native",
              temperature: float | None = 0.0, extra_body: dict | None = None, stream: bool = True,
              progress: Callable[[int, int], None] | None = None) -> dict:
    """Annotate reviews not yet in out_path. Failed batches go to <out>.errors.jsonl and are
    retried on the next run (they are not in out_path)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    err_path = out_path.with_suffix(".errors.jsonl")
    done = done_keys(out_path)
    todo = [r for r in reviews if (r.rid, r.text_hash) not in done]
    batches = list(batched(todo, batch_size))
    sem = asyncio.Semaphore(workers)
    stats = {"skipped": len(reviews) - len(todo), "annotated": 0, "failed_batches": 0, "batches": len(batches)}
    lock = asyncio.Lock()

    async def one(b: list[Review]) -> None:
        agent = make_agent(model, len(b), output_mode, temperature, extra_body)
        async with sem:
            t0 = time.time()
            try:
                recs = await annotate_batch(agent, b, model_name, stream)
                err = None
            except Exception as e:  # noqa: BLE001 - one bad batch must not stop the run
                recs, err = [], f"{type(e).__name__}: {e}"[:500]
        async with lock:
            if err:
                stats["failed_batches"] += 1
                with err_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"rids": [r.rid for r in b], "error": err,
                                        "seconds": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
            else:
                stats["annotated"] += len(recs)
                with out_path.open("a", encoding="utf-8") as f:
                    for rec in recs:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if progress:
                progress(stats["annotated"], len(todo))

    await asyncio.gather(*(one(b) for b in batches))
    return stats
