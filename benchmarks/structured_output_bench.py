#!/usr/bin/env python3
"""Structured Output & Constrained Decoding Compliance Benchmark."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError


class InfraAuditRecord(BaseModel):
    service: str
    status: str
    p95_latency_ms: float
    replicas: int


def validate_json_output(raw_text: str) -> tuple[bool, str | None]:
    try:
        parsed = json.loads(raw_text)
        InfraAuditRecord.model_validate(parsed)
        return True, None
    except (json.JSONDecodeError, ValidationError) as exc:
        return False, str(exc)


def run_probe(
    url: str,
    model: str,
    count: int,
    mode: str = "response_format",
) -> dict[str, Any]:
    schema = InfraAuditRecord.model_json_schema()
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Return JSON with service, status, p95_latency_ms, and replicas.",
            }
        ],
        "max_tokens": 64,
        "stream": False,
    }
    if mode == "structured_outputs":
        # vLLM V1 XGrammar / Guidance unified parameter
        payload["structured_outputs"] = {"json": schema}
    else:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "InfraAuditRecord", "schema": schema, "strict": True},
        }
    valid_count = 0
    latencies_ms: list[float] = []
    with httpx.Client(timeout=30.0) as client:
        for _ in range(count):
            t0 = time.perf_counter()
            resp = client.post(f"{url.rstrip('/')}/v1/chat/completions", json=payload)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                ok, _ = validate_json_output(content)
                if ok:
                    valid_count += 1
    return {
        "requests": count,
        "mode": mode,
        "schema_compliant": valid_count,
        "compliance_pct": round((valid_count / max(1, count)) * 100.0, 2),
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Constrained JSON Schema Compliance Benchmark")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=["response_format", "structured_outputs"],
        default="response_format",
        help="Request constraint format (OpenAI response_format or vLLM V1 structured_outputs)",
    )
    args = parser.parse_args()
    print(json.dumps(run_probe(args.url, args.model, args.requests, mode=args.mode), indent=2))


if __name__ == "__main__":
    main()
