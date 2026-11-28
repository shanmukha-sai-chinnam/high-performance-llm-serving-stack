import asyncio
import json
import re
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gateways" / "semantic-cache"))
sys.path.insert(0, str(ROOT / "engines" / "mock_engine"))

import proxy
from server import app as engine_app


def _parse_metric(metrics_text: str, metric_name: str, labels: str | None = None) -> float:
    label_pattern = rf"\{{{re.escape(labels)}\}}" if labels else r"(?:\{[^}]*\})?"
    pattern = re.compile(rf"^{re.escape(metric_name)}{label_pattern}\s+([0-9.eE+-]+)$", re.MULTILINE)
    matches = pattern.findall(metrics_text)
    assert matches, f"Metric {metric_name!r} (labels={labels!r}) not found in metrics output"
    return sum(float(v) for v in matches)


@asynccontextmanager
async def _inprocess_gateway_and_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[httpx.AsyncClient, httpx.AsyncClient]]:
    fresh_store = proxy.SemanticCacheStore(threshold=0.90, ttl_sec=60.0, max_entries=64)
    monkeypatch.setattr(proxy, "store", fresh_store)
    monkeypatch.setattr(proxy, "UPSTREAM_URL", "http://mock-engine")

    upstream_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=engine_app),
        base_url="http://mock-engine",
    )
    gateway_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy.app),
        base_url="http://gateway",
    )
    monkeypatch.setattr(proxy.app.state, "http_client", upstream_client, raising=False)
    try:
        yield gateway_client, upstream_client
    finally:
        await gateway_client.aclose()
        await upstream_client.aclose()


def test_gateway_e2e_cache_lifecycle_and_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        async with _inprocess_gateway_and_engine(monkeypatch) as (gw, engine):
            base_engine_metrics = (await engine.get("/metrics")).text
            base_gw_metrics = (await gw.get("/metrics")).text
            base_success = _parse_metric(base_engine_metrics, "vllm:request_success_total")
            base_misses = _parse_metric(base_gw_metrics, "llm_cache_misses_total")

            model_a = "meta-llama/Llama-3.1-8B-Instruct"
            model_b = "meta-llama/Llama-3.1-70B-Instruct"
            prompt_1 = "Explain how PagedAttention manages GPU KV cache blocks in vLLM V1"
            paraphrase = "Explain how PagedAttention manages GPU KV cache blocks in vLLM"

            # (a) Cold cache MISS -> forwarded to mock engine, updates vllm:request_success_total
            r1 = await gw.post(
                "/v1/chat/completions",
                json={
                    "model": model_a,
                    "messages": [{"role": "user", "content": prompt_1}],
                    "max_tokens": 8,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-cache-status"] == "MISS"
            body1 = r1.json()
            assert body1["model"] == model_a
            assert body1["usage"]["completion_tokens"] == 8

            success_after_miss = _parse_metric(
                (await engine.get("/metrics")).text, "vllm:request_success_total"
            )
            assert success_after_miss - base_success == 1.0

            # (b) Exact repeat -> HIT-EXACT without hitting upstream
            r2 = await gw.post(
                "/v1/chat/completions",
                json={
                    "model": model_a,
                    "messages": [{"role": "user", "content": prompt_1}],
                    "max_tokens": 8,
                },
            )
            assert r2.status_code == 200
            assert r2.headers["x-cache-status"] == "HIT-EXACT"
            assert r2.json() == body1
            assert (
                _parse_metric((await engine.get("/metrics")).text, "vllm:request_success_total")
                == success_after_miss
            )

            # (c) Paraphrase -> HIT-SEMANTIC without hitting upstream
            r3 = await gw.post(
                "/v1/chat/completions",
                json={
                    "model": model_a,
                    "messages": [{"role": "user", "content": paraphrase}],
                    "max_tokens": 8,
                },
            )
            assert r3.status_code == 200
            assert r3.headers["x-cache-status"] == "HIT-SEMANTIC"
            assert float(r3.headers["x-cache-score"]) >= 0.90
            assert r3.json() == body1
            assert (
                _parse_metric((await engine.get("/metrics")).text, "vllm:request_success_total")
                == success_after_miss
            )

            # (d1) Different model -> MISS and hits upstream
            r4 = await gw.post(
                "/v1/chat/completions",
                json={
                    "model": model_b,
                    "messages": [{"role": "user", "content": prompt_1}],
                    "max_tokens": 8,
                },
            )
            assert r4.status_code == 200
            assert r4.headers["x-cache-status"] == "MISS"
            assert r4.json()["model"] == model_b
            assert (
                _parse_metric((await engine.get("/metrics")).text, "vllm:request_success_total")
                - base_success
                == 2.0
            )

            # (d2) Different response_format schemas -> MISS and hit upstream
            schema = {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "status": {"type": "string"},
                },
            }
            r5 = await gw.post(
                "/v1/chat/completions",
                json={
                    "model": model_a,
                    "messages": [{"role": "user", "content": prompt_1}],
                    "max_tokens": 8,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "HealthReport", "schema": schema},
                    },
                },
            )
            assert r5.status_code == 200
            assert r5.headers["x-cache-status"] == "MISS"
            parsed = json.loads(r5.json()["choices"][0]["message"]["content"])
            assert parsed == {"service": model_a, "status": "ok"}

            schema_v2 = {
                "type": "object",
                "properties": {
                    "replicas": {"type": "integer"},
                    "p95_latency_ms": {"type": "number"},
                },
            }
            r5b = await gw.post(
                "/v1/chat/completions",
                json={
                    "model": model_a,
                    "messages": [{"role": "user", "content": prompt_1}],
                    "max_tokens": 8,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "CapacityReport", "schema": schema_v2},
                    },
                },
            )
            assert r5b.status_code == 200
            assert r5b.headers["x-cache-status"] == "MISS"
            parsed_v2 = json.loads(r5b.json()["choices"][0]["message"]["content"])
            assert parsed_v2 == {"replicas": 2, "p95_latency_ms": 38.4}
            assert (
                _parse_metric((await engine.get("/metrics")).text, "vllm:request_success_total")
                - base_success
                == 4.0
            )

            # (e) X-Cache-Bypass: true -> bypasses cache cleanly and hits upstream
            r6 = await gw.post(
                "/v1/chat/completions",
                headers={"X-Cache-Bypass": "true"},
                json={
                    "model": model_a,
                    "messages": [{"role": "user", "content": prompt_1}],
                    "max_tokens": 8,
                },
            )
            assert r6.status_code == 200
            assert r6.headers["x-cache-status"] == "MISS"
            assert (
                _parse_metric((await engine.get("/metrics")).text, "vllm:request_success_total")
                - base_success
                == 5.0
            )

            # (g) Verify /stats and /metrics on both gateway and engine
            gw_stats = (await gw.get("/stats")).json()
            assert gw_stats["hits"] == 2
            assert gw_stats["misses"] == 4  # bypass skips store.lookup()
            assert gw_stats["entries"] == 4

            gw_metrics = (await gw.get("/metrics")).text
            assert _parse_metric(gw_metrics, "llm_cache_misses_total") - base_misses == 5.0
            assert _parse_metric(gw_metrics, "llm_cache_hits_total", 'match_type="exact"') >= 1.0
            assert _parse_metric(gw_metrics, "llm_cache_hits_total", 'match_type="semantic"') >= 1.0

            engine_stats = (await engine.get("/stats")).json()
            assert engine_stats["active_requests"] == 0

            engine_metrics = (await engine.get("/metrics")).text
            assert "vllm:time_to_first_token_seconds_count" in engine_metrics

    asyncio.run(_run())


def test_gateway_e2e_streaming_sse_and_slot_release(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        async with _inprocess_gateway_and_engine(monkeypatch) as (gw, engine):
            base_success = _parse_metric(
                (await engine.get("/metrics")).text, "vllm:request_success_total"
            )

            # (f) stream: true -> passes SSE token stream end-to-end up to [DONE]
            data_lines: list[str] = []
            async with gw.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "meta-llama/Llama-3.1-8B-Instruct",
                    "messages": [{"role": "user", "content": "Stream KV cache tokens."}],
                    "stream": True,
                    "max_tokens": 5,
                },
            ) as resp:
                assert resp.status_code == 200
                assert resp.headers["x-cache-status"] == "MISS-STREAM"
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        data_lines.append(line)

            assert len(data_lines) == 6  # 5 token chunks + [DONE]
            assert data_lines[-1] == "data: [DONE]"
            chunks = [json.loads(line.removeprefix("data: ")) for line in data_lines[:-1]]
            assert all(c["object"] == "chat.completion.chunk" for c in chunks)

            # (g) Verify upstream completion count and zero leaked slots
            engine_stats = (await engine.get("/stats")).json()
            assert engine_stats["active_requests"] == 0
            after_success = _parse_metric(
                (await engine.get("/metrics")).text, "vllm:request_success_total"
            )
            assert after_success - base_success == 1.0

    asyncio.run(_run())
