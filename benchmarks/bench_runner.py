#!/usr/bin/env python3
"""Async Streaming LLM Serving Benchmark Runner.

Measures TTFT (Time-To-First-Token), TPOT (Time-Per-Output-Token),
ITL (Inter-Token Latency), E2E Latency, Token Throughput (tok/s), and SLO Goodput.
Exports structured JSON and Markdown reports.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass
class RequestSample:
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    itl_list_ms: list[float] = field(default_factory=list)
    output_tokens: int = 0
    error: str | None = None


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def summarize_samples(
    samples: list[RequestSample],
    wall_time_sec: float,
    ttft_slo_ms: float = 250.0,
    tpot_slo_ms: float = 50.0,
) -> dict[str, Any]:
    ok = [s for s in samples if s.error is None and s.output_tokens > 0]
    failed = len(samples) - len(ok)
    if not ok:
        return {"total_requests": len(samples), "successful": 0, "failed": failed}

    ttfts = [s.ttft_ms for s in ok]
    tpots = [s.tpot_ms for s in ok]
    e2es = [s.e2e_ms for s in ok]
    itls = [itl for s in ok for itl in s.itl_list_ms]
    total_tokens = sum(s.output_tokens for s in ok)
    slo_compliant = sum(
        1 for s in ok if s.ttft_ms <= ttft_slo_ms and s.tpot_ms <= tpot_slo_ms
    )

    return {
        "total_requests": len(samples),
        "successful": len(ok),
        "failed": failed,
        "wall_time_sec": round(wall_time_sec, 3),
        "requests_per_sec": round(len(ok) / max(1e-6, wall_time_sec), 2),
        "output_tokens_per_sec": round(total_tokens / max(1e-6, wall_time_sec), 2),
        "goodput_slo_pct": round((slo_compliant / len(ok)) * 100.0, 2),
        "ttft_ms": {
            "p50": round(percentile(ttfts, 50), 2),
            "p90": round(percentile(ttfts, 90), 2),
            "p95": round(percentile(ttfts, 95), 2),
            "p99": round(percentile(ttfts, 99), 2),
        },
        "tpot_ms": {
            "p50": round(percentile(tpots, 50), 2),
            "p90": round(percentile(tpots, 90), 2),
            "p95": round(percentile(tpots, 95), 2),
            "p99": round(percentile(tpots, 99), 2),
        },
        "itl_ms": {
            "p50": round(percentile(itls, 50), 2),
            "p95": round(percentile(itls, 95), 2),
            "p99": round(percentile(itls, 99), 2),
        },
        "e2e_ms": {
            "p50": round(percentile(e2es, 50), 2),
            "p95": round(percentile(e2es, 95), 2),
            "p99": round(percentile(e2es, 99), 2),
        },
    }


async def run_single_request(
    client: httpx.AsyncClient,
    endpoint: str,
    model: str,
    prompt: str,
    max_tokens: int,
    semaphore: asyncio.Semaphore,
) -> RequestSample:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
    }
    async with semaphore:
        t_start = time.perf_counter()
        t_first: float | None = None
        t_prev: float | None = None
        itls: list[float] = []
        tok_count = 0

        try:
            async with client.stream("POST", endpoint, json=payload, timeout=60.0) as resp:
                if resp.status_code != 200:
                    return RequestSample(0.0, 0.0, 0.0, error=f"HTTP {resp.status_code}")

                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        itls.append((now - t_prev) * 1000.0)
                    t_prev = now
                    tok_count += 1
        except Exception as exc:  # noqa: BLE001
            return RequestSample(0.0, 0.0, 0.0, error=str(exc))

        t_end = time.perf_counter()
        e2e_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else e2e_ms
        tpot_ms = ((e2e_ms - ttft_ms) / max(1, tok_count - 1)) if tok_count > 1 else 0.0

        return RequestSample(
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            e2e_ms=e2e_ms,
            itl_list_ms=itls,
            output_tokens=tok_count,
        )


async def execute_benchmark(
    url: str,
    model: str,
    concurrency: int,
    total_requests: int,
    max_tokens: int,
) -> dict[str, Any]:
    endpoint = f"{url.rstrip('/')}/v1/chat/completions"
    semaphore = asyncio.Semaphore(concurrency)
    prompt = "Explain PagedAttention KV-cache block allocation and continuous batching."

    t_wall_start = time.perf_counter()
    async with httpx.AsyncClient() as client:
        tasks = [
            run_single_request(client, endpoint, model, prompt, max_tokens, semaphore)
            for _ in range(total_requests)
        ]
        samples = await asyncio.gather(*tasks)
    wall_time = time.perf_counter() - t_wall_start

    summary = summarize_samples(samples, wall_time)
    summary["config"] = {
        "url": url,
        "model": model,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "max_tokens": max_tokens,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Serving Latency & Goodput Benchmark")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = asyncio.run(
        execute_benchmark(args.url, args.model, args.concurrency, args.requests, args.max_tokens)
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
