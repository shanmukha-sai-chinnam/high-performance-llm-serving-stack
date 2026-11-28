#!/usr/bin/env python3
"""Realistic OpenAI-Compatible Mock LLM Engine for Local Serving & KEDA Validation.

Separates request admission/KV-pool accounting (`SchedulerPool`) and timing physics
(`LatencyModel`) from FastAPI route handlers.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

MAX_BATCH_SLOTS = int(os.getenv("MOCK_MAX_BATCH_SLOTS", "8"))
BASE_TTFT_MS = float(os.getenv("MOCK_BASE_TTFT_MS", "25.0"))
BASE_TPOT_MS = float(os.getenv("MOCK_BASE_TPOT_MS", "12.0"))

NUM_RUNNING = Gauge("vllm:num_requests_running", "Number of running requests")
NUM_WAITING = Gauge("vllm:num_requests_waiting", "Number of waiting requests in scheduler queue")
KV_CACHE_USAGE = Gauge("vllm:kv_cache_usage_perc", "GPU KV-cache usage ratio (0.0 - 1.0)")
TTFT_HIST = Histogram(
    "vllm:time_to_first_token_seconds",
    "Histogram of Time-To-First-Token in seconds",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
TPOT_HIST = Histogram(
    "vllm:time_per_output_token_seconds",
    "Histogram of Time-Per-Output-Token in seconds",
    buckets=(0.005, 0.01, 0.02, 0.04, 0.08, 0.16),
)
REQUEST_SUCCESS = Counter("vllm:request_success_total", "Total completed requests")
TOKENS_GENERATED = Counter("vllm:generation_tokens_total", "Total output tokens generated")
PREFIX_CACHE_QUERIES = Counter("vllm:prefix_cache_queries_total", "Total prefix cache lookup tokens")
PREFIX_CACHE_HITS = Counter("vllm:prefix_cache_hits_total", "Total prefix cache hit tokens")

SAMPLE_TOKENS = (
    "PagedAttention ",
    "partitions ",
    "KV-cache ",
    "memory ",
    "into ",
    "non-contiguous ",
    "blocks ",
    "eliminating ",
    "fragmentation ",
    "under ",
    "high ",
    "concurrency.",
)


@dataclass(frozen=True)
class SlotLease:
    running: int
    waiting: int
    kv_usage: float


class LatencyModel(Protocol):
    def estimate(self, prompt_tokens: int, waiting: int) -> tuple[float, float]: ...


@dataclass(frozen=True)
class LinearQueueLatencyModel:
    base_ttft_ms: float = BASE_TTFT_MS
    base_tpot_ms: float = BASE_TPOT_MS

    def estimate(self, prompt_tokens: int, waiting: int) -> tuple[float, float]:
        ttft_sec = (self.base_ttft_ms + (prompt_tokens * 0.08) + (waiting * 18.0)) / 1000.0
        tpot_sec = (self.base_tpot_ms + (waiting * 2.5)) / 1000.0
        return ttft_sec, tpot_sec


class SchedulerPool:
    """Thread/task-safe continuous-batching slot tracker with Prometheus gauge sync."""

    def __init__(self, max_batch_slots: int) -> None:
        self.max_batch_slots = max_batch_slots
        self._active_requests = 0
        self._lock = asyncio.Lock()

    def _sync_gauges(self) -> SlotLease:
        running = min(self._active_requests, self.max_batch_slots)
        waiting = max(0, self._active_requests - self.max_batch_slots)
        kv_usage = round(min(0.98, 0.10 + (self._active_requests * 0.07)), 3)
        NUM_RUNNING.set(running)
        NUM_WAITING.set(waiting)
        KV_CACHE_USAGE.set(kv_usage)
        return SlotLease(running=running, waiting=waiting, kv_usage=kv_usage)

    async def acquire(self) -> SlotLease:
        async with self._lock:
            self._active_requests += 1
            return self._sync_gauges()

    async def release(self) -> SlotLease:
        async with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            return self._sync_gauges()

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[SlotLease]:
        lease = await self.acquire()
        try:
            yield lease
        finally:
            await self.release()

    def snapshot(self) -> dict[str, int]:
        return {
            "active_requests": self._active_requests,
            "running": min(self._active_requests, self.max_batch_slots),
            "waiting": max(0, self._active_requests - self.max_batch_slots),
            "max_batch_slots": self.max_batch_slots,
        }


scheduler = SchedulerPool(MAX_BATCH_SLOTS)
latency_model: LatencyModel = LinearQueueLatencyModel()
_SEEN_PREFIXES: set[str] = set()
app = FastAPI(title="Mock vLLM V1 OpenAI Engine", version="0.4.0")


def _estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    return max(8, total_chars // 4)


def _track_prefix_cache(messages: list[dict[str, Any]], prompt_tokens: int) -> int:
    prefix_text = str(messages[0].get("content", ""))[:256]
    prefix_hash = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()
    PREFIX_CACHE_QUERIES.inc(prompt_tokens)
    if prefix_hash in _SEEN_PREFIXES:
        cached = max(4, prompt_tokens // 2)
        PREFIX_CACHE_HITS.inc(cached)
        return cached
    _SEEN_PREFIXES.add(prefix_hash)
    if len(_SEEN_PREFIXES) > 512:
        _SEEN_PREFIXES.clear()
    return 0


def _synthesize_structured_json(schema: dict[str, Any], model: str) -> str:
    props = schema.get("properties", {})
    sample: dict[str, Any] = {}
    for key, spec in props.items():
        typ = spec.get("type", "string")
        if typ == "integer":
            sample[key] = 2
        elif typ == "number":
            sample[key] = 38.4
        elif typ == "boolean":
            sample[key] = True
        elif key == "service":
            sample[key] = model
        elif key == "status":
            sample[key] = "ok"
        else:
            sample[key] = "healthy"
    return json.dumps(sample)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict[str, int]:
    return scheduler.snapshot()


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    body = await request.json()
    stream = bool(body.get("stream", False))
    model = str(body.get("model", "meta-llama/Llama-3.1-8B-Instruct"))
    messages = body.get("messages", [])
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=400, detail="messages must be a non-empty list")

    raw_max_tokens = int(body.get("max_tokens", 24))
    if raw_max_tokens < 1:
        raise HTTPException(status_code=400, detail="max_tokens must be >= 1")
    max_tokens = min(raw_max_tokens, 64)

    prompt_tokens = _estimate_prompt_tokens(messages)
    cached_tokens = _track_prefix_cache(messages, prompt_tokens)
    out_tokens = [SAMPLE_TOKENS[i % len(SAMPLE_TOKENS)] for i in range(max_tokens)]

    response_format = body.get("response_format") or {}
    structured_outputs = body.get("structured_outputs") or {}
    schema = (
        response_format.get("json_schema", {}).get("schema")
        if isinstance(response_format, dict) and response_format.get("type") == "json_schema"
        else structured_outputs.get("json")
        if isinstance(structured_outputs, dict)
        else None
    )

    if not stream:
        async with scheduler.slot() as lease:
            ttft_sec, tpot_sec = latency_model.estimate(prompt_tokens, lease.waiting)
            if cached_tokens > 0:
                ttft_sec *= 0.4
            await asyncio.sleep(ttft_sec)
            TTFT_HIST.observe(ttft_sec)
            await asyncio.sleep(tpot_sec * max(1, len(out_tokens) - 1))
            for _ in out_tokens:
                TPOT_HIST.observe(tpot_sec)
            TOKENS_GENERATED.inc(len(out_tokens))
            REQUEST_SUCCESS.inc()
            content = (
                _synthesize_structured_json(schema, model)
                if isinstance(schema, dict)
                else "".join(out_tokens)
            )
            return JSONResponse(
                {
                    "id": f"chatcmpl-mock-{time.time_ns()}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(out_tokens),
                        "total_tokens": prompt_tokens + len(out_tokens),
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    },
                }
            )

    async def event_stream():
        async with scheduler.slot() as lease:
            ttft_sec, tpot_sec = latency_model.estimate(prompt_tokens, lease.waiting)
            await asyncio.sleep(ttft_sec)
            TTFT_HIST.observe(ttft_sec)
            for idx, tok in enumerate(out_tokens):
                if idx > 0:
                    await asyncio.sleep(tpot_sec)
                    TPOT_HIST.observe(tpot_sec)
                payload = {
                    "id": f"chatcmpl-mock-{time.time_ns()}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(payload)}\n\n"
            yield "data: [DONE]\n\n"
            TOKENS_GENERATED.inc(len(out_tokens))
            REQUEST_SUCCESS.inc()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
