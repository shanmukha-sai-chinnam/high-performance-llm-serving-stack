#!/usr/bin/env python3
"""Lightweight Semantic + Exact Caching Reverse Proxy for LLM Gateways.

Defines pluggable `EmbeddingProvider` and `CacheBackend` protocols with a default
in-memory LRU + TTL per-model semantic cache implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

UPSTREAM_URL = os.getenv("UPSTREAM_URL", "http://vllm-engine.serving.svc.cluster.local:8000")
SIMILARITY_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.90"))
CACHE_TTL_SEC = float(os.getenv("SEMANTIC_CACHE_TTL", "3600"))
MAX_CACHE_ENTRIES = int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "1024"))
EMBED_DIM = 128

CACHE_HITS = Counter("llm_cache_hits_total", "Total semantic/exact cache hits", ["match_type"])
CACHE_MISSES = Counter("llm_cache_misses_total", "Total cache misses forwarded to GPU engine")
CACHE_LATENCY = Histogram("llm_cache_lookup_seconds", "Cache lookup latency in seconds")


@dataclass
class CacheEntry:
    exact_key: str
    model: str
    embedding: list[float]
    response_body: dict[str, Any]
    created_at: float
    schema_tag: str = ""


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> list[float]: ...


class CacheBackend(Protocol):
    def lookup(self, model: str, prompt_text: str) -> tuple[dict[str, Any] | None, str, float]: ...
    def insert(self, model: str, prompt_text: str, response_body: dict[str, Any]) -> None: ...
    def stats(self) -> dict[str, int | float]: ...


class HashingNgramEmbedder:
    """Deterministic feature-hashing unigram + bigram L2-normalized embedder."""

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
            bucket = h % self.dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[bucket] += sign
        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]}_{tokens[i + 1]}"
            h = int(hashlib.blake2b(bigram.encode("utf-8"), digest_size=8).hexdigest(), 16)
            vec[h % self.dim] += 0.5
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec


_DEFAULT_EMBEDDER = HashingNgramEmbedder(dim=EMBED_DIM)


def compute_text_embedding(text: str, dim: int = EMBED_DIM) -> list[float]:
    embedder = _DEFAULT_EMBEDDER if dim == EMBED_DIM else HashingNgramEmbedder(dim=dim)
    return embedder.embed(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class SemanticCacheStore:
    def __init__(
        self,
        threshold: float = 0.90,
        ttl_sec: float = 3600.0,
        max_entries: int = 1024,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.threshold = threshold
        self.ttl_sec = ttl_sec
        self.max_entries = max_entries
        self.embedder = embedder or _DEFAULT_EMBEDDER
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if (now - v.created_at) > self.ttl_sec]
        for k in expired:
            del self._entries[k]

    @staticmethod
    def _exact_key(model: str, prompt_text: str) -> str:
        return hashlib.sha256(f"{model}::{prompt_text}".encode()).hexdigest()

    @staticmethod
    def _split_schema_tag(prompt_text: str) -> tuple[str, str]:
        marker = "\n__schema__:"
        if marker in prompt_text:
            base, tag = prompt_text.rsplit(marker, 1)
            return base, tag
        return prompt_text, ""

    def lookup(self, model: str, prompt_text: str) -> tuple[dict[str, Any] | None, str, float]:
        now = time.time()
        self._evict_expired(now)
        exact_key = self._exact_key(model, prompt_text)

        if exact_key in self._entries:
            self._entries.move_to_end(exact_key)
            self.hits += 1
            return self._entries[exact_key].response_body, "exact", 1.0

        base_prompt, schema_tag = self._split_schema_tag(prompt_text)
        query_emb = self.embedder.embed(base_prompt)
        best_score = -1.0
        best_entry: CacheEntry | None = None

        for entry in self._entries.values():
            if entry.model != model or entry.schema_tag != schema_tag:
                continue
            score = cosine_similarity(query_emb, entry.embedding)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= self.threshold:
            self._entries.move_to_end(best_entry.exact_key)
            self.hits += 1
            return best_entry.response_body, "semantic", round(best_score, 4)

        self.misses += 1
        return None, "miss", round(max(0.0, best_score), 4)

    def insert(self, model: str, prompt_text: str, response_body: dict[str, Any]) -> None:
        now = time.time()
        self._evict_expired(now)
        exact_key = self._exact_key(model, prompt_text)
        base_prompt, schema_tag = self._split_schema_tag(prompt_text)
        emb = self.embedder.embed(base_prompt)
        self._entries[exact_key] = CacheEntry(
            exact_key=exact_key,
            model=model,
            embedding=emb,
            response_body=response_body,
            created_at=now,
            schema_tag=schema_tag,
        )
        self._entries.move_to_end(exact_key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def stats(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "threshold": self.threshold,
        }


store: CacheBackend = SemanticCacheStore(
    threshold=SIMILARITY_THRESHOLD,
    ttl_sec=CACHE_TTL_SEC,
    max_entries=MAX_CACHE_ENTRIES,
)


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.http_client = httpx.AsyncClient(timeout=60.0)
    try:
        yield
    finally:
        await application.state.http_client.aclose()


app = FastAPI(title="LLM Semantic Cache Proxy", version="0.3.0", lifespan=lifespan)


def _extract_prompt_text(body: dict[str, Any]) -> str:
    messages = body.get("messages", [])
    return "\n".join(f"{m.get('role', 'user')}:{m.get('content', '')}" for m in messages)


def _extract_cache_key_text(body: dict[str, Any]) -> str:
    prompt_text = _extract_prompt_text(body)
    constraint = body.get("response_format") or body.get("structured_outputs")
    if constraint:
        schema_digest = hashlib.sha256(
            json.dumps(constraint, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        return f"{prompt_text}\n__schema__:{schema_digest}"
    return prompt_text


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict[str, int | float]:
    return store.stats()


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def cached_chat_completions(request: Request) -> Response:
    body = await request.json()
    bypass_cache = request.headers.get("x-cache-bypass", "false").lower() == "true"
    is_stream = bool(body.get("stream", False))
    model = str(body.get("model", "default"))
    cache_text = _extract_cache_key_text(body)

    if not bypass_cache and not is_stream:
        t0 = time.perf_counter()
        hit, match_type, score = store.lookup(model, cache_text)
        CACHE_LATENCY.observe(time.perf_counter() - t0)
        if hit is not None:
            CACHE_HITS.labels(match_type=match_type).inc()
            return JSONResponse(
                content=hit,
                headers={"X-Cache-Status": f"HIT-{match_type.upper()}", "X-Cache-Score": str(score)},
            )

    CACHE_MISSES.inc()
    shared_client: httpx.AsyncClient | None = getattr(app.state, "http_client", None)

    if is_stream:
        async def stream_passthrough() -> AsyncIterator[bytes]:
            if shared_client is not None:
                async with shared_client.stream(
                    "POST", f"{UPSTREAM_URL}/v1/chat/completions", json=body
                ) as resp:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
            else:
                async with (
                    httpx.AsyncClient(timeout=60.0) as client,
                    client.stream(
                        "POST", f"{UPSTREAM_URL}/v1/chat/completions", json=body
                    ) as resp,
                ):
                    async for chunk in resp.aiter_bytes():
                        yield chunk

        return StreamingResponse(
            stream_passthrough(),
            media_type="text/event-stream",
            headers={"X-Cache-Status": "MISS-STREAM"},
        )

    if shared_client is not None:
        resp = await shared_client.post(f"{UPSTREAM_URL}/v1/chat/completions", json=body)
    else:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{UPSTREAM_URL}/v1/chat/completions", json=body)

    data = resp.json() if resp.status_code == 200 else None
    if data is not None and not bypass_cache:
        store.insert(model, cache_text, data)

    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
        headers={"X-Cache-Status": "MISS"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "4001")))
