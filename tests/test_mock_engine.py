import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines" / "mock_engine"))
from server import app


def test_health_endpoint():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_non_streaming_completion_and_metrics():
    client = TestClient(app)
    payload = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "messages": [{"role": "user", "content": "Explain PagedAttention."}],
        "stream": False,
        "max_tokens": 12,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["usage"]["completion_tokens"] == 12
    assert len(data["choices"][0]["message"]["content"]) > 0

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "vllm:request_success_total" in metrics.text
    assert "vllm:time_to_first_token_seconds" in metrics.text
    assert "vllm:kv_cache_usage_perc" in metrics.text
    assert "vllm:prefix_cache_queries_total" in metrics.text


def test_streaming_completion_sse():
    client = TestClient(app)
    payload = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "messages": [{"role": "user", "content": "Stream tokens."}],
        "stream": True,
        "max_tokens": 6,
    }
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    assert len(lines) == 7  # 6 token chunks + [DONE]
    assert client.get("/stats").json()["active_requests"] == 0


def test_input_validation_rejects_empty_messages_and_zero_tokens():
    client = TestClient(app)
    bad_msgs = client.post("/v1/chat/completions", json={"model": "m", "messages": []})
    assert bad_msgs.status_code == 400

    bad_tok = client.post(
        "/v1/chat/completions",
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
    )
    assert bad_tok.status_code == 400
    assert client.get("/stats").json()["active_requests"] == 0


def test_structured_outputs_and_response_format():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from structured_output_bench import validate_json_output

    client = TestClient(app)
    schema = {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "status": {"type": "string"},
            "p95_latency_ms": {"type": "number"},
            "replicas": {"type": "integer"},
        },
    }
    for extra in (
        {"response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}},
        {"structured_outputs": {"json": schema}},
    ):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "meta-llama/Llama-3.1-8B-Instruct",
                "messages": [{"role": "user", "content": "Emit JSON"}],
                "max_tokens": 16,
                **extra,
            },
        )
        assert resp.status_code == 200
        ok, err = validate_json_output(resp.json()["choices"][0]["message"]["content"])
        assert ok is True, err
