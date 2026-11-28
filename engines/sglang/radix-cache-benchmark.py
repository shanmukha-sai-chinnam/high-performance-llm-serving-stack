#!/usr/bin/env python3
"""Prefix-Sharing & RadixAttention TTFT Speedup Benchmark.

Measures TTFT difference between cold prompts (unique system prompt) and warm
shared-prefix prompts (2000-token common system instruction + short user suffix).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import httpx

SHARED_SYSTEM_PROMPT = (
    "You are an enterprise systems reliability engineer. Follow strict JSON output schemas, "
    "preserve all invariants, verify memory bounds, and cite concrete telemetry metrics. "
) * 60


async def measure_ttft(client: httpx.AsyncClient, url: str, model: str, system: str, user: str) -> float:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": True,
        "max_tokens": 32,
    }
    t0 = time.perf_counter()
    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload, timeout=30.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if line.startswith("data: ") and line[6:].strip() != "[DONE]":
                return (time.perf_counter() - t0) * 1000.0
    return (time.perf_counter() - t0) * 1000.0


async def run_suite(url: str, model: str, rounds: int) -> dict[str, float]:
    async with httpx.AsyncClient() as client:
        cold_ttfts = []
        warm_ttfts = []

        for idx in range(rounds):
            cold_sys = f"[unique-salt-{idx}-{time.time_ns()}] " + SHARED_SYSTEM_PROMPT
            cold_ttfts.append(await measure_ttft(client, url, model, cold_sys, f"Summarize step {idx}."))

        # Prime prefix cache once, then measure warm reuse
        await measure_ttft(client, url, model, SHARED_SYSTEM_PROMPT, "Warmup request.")
        for idx in range(rounds):
            warm_ttfts.append(
                await measure_ttft(client, url, model, SHARED_SYSTEM_PROMPT, f"Explain metric {idx}.")
            )

    cold_med = statistics.median(cold_ttfts)
    warm_med = statistics.median(warm_ttfts)
    return {
        "rounds": rounds,
        "cold_median_ttft_ms": round(cold_med, 2),
        "warm_median_ttft_ms": round(warm_med, 2),
        "speedup_factor": round(cold_med / max(0.01, warm_med), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RadixAttention / Prefix Cache Benchmark")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()

    result = asyncio.run(run_suite(args.url, args.model, args.rounds))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
