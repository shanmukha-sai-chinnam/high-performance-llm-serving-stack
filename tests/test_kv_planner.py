import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from kv_cache_planner import compare_tp_configs, plan_capacity
from prefix_aware_router import simulate_cache_locality
from structured_output_bench import validate_json_output


def test_llama3_8b_kv_bytes_per_token():
    fp16 = plan_capacity("llama-3.1-8b", "a100-80gb", weight_quant="bf16", kv_dtype="fp16")
    fp8 = plan_capacity("llama-3.1-8b", "h100-80gb", weight_quant="fp8", kv_dtype="fp8")

    # 2 * 32 layers * 8 kv_heads * 128 head_dim * 2 bytes = 128 KiB/token
    assert fp16.kv_kib_per_token == 128.0
    assert fp8.kv_kib_per_token == 64.0
    assert fp8.max_concurrent_seqs > fp16.max_concurrent_seqs * 2
    assert fp8.fits is True


def test_70b_bf16_single_gpu_oom_vs_tp4_fits():
    oom = plan_capacity("llama-3.1-70b", "a100-80gb", tp_size=1, weight_quant="bf16")
    assert oom.fits is False
    assert oom.max_concurrent_seqs == 0

    tp4 = plan_capacity("llama-3.1-70b", "h100-80gb", tp_size=4, weight_quant="fp8", kv_dtype="fp8")
    assert tp4.fits is True
    assert tp4.max_concurrent_seqs >= 32


def test_structured_output_validator():
    ok, err = validate_json_output('{"service":"vllm","status":"ok","p95_latency_ms":41.2,"replicas":2}')
    assert ok is True
    assert err is None

    bad, err2 = validate_json_output('{"service":"vllm"}')
    assert bad is False
    assert err2 is not None


def test_prefix_aware_router_beats_round_robin():
    prefixes = [f"SYS-{i}:" + ("x" * 160) for i in range(9)]
    # 9 distinct templates interleaved across 4 workers cause round-robin thrashing across all GPUs
    prompts = [f"{prefixes[(i * 5) % 9]} user question {i}" for i in range(90)]
    rep = simulate_cache_locality(prompts, num_workers=4, prefix_chars=128)
    assert rep.prefix_aware_hit_rate > rep.round_robin_hit_rate
    assert rep.prefix_aware_hit_rate >= 0.80
    assert rep.max_worker_load_ratio <= 1.6


def test_kv_planner_validation_and_compare_tp():
    with pytest.raises(ValueError):
        plan_capacity("unknown-model", "h100-80gb")
    with pytest.raises(ValueError):
        plan_capacity("llama-3.1-8b", "h100-80gb", tp_size=0)

    matrix = compare_tp_configs("llama-3.1-70b", "h100-80gb", weight_quant="bf16")
    assert [row["tp_size"] for row in matrix] == [1, 2, 4, 8]
    assert matrix[0]["fits"] is False
    assert matrix[-1]["fits"] is True

    # Single Blackwell B200-192GB fits 70B NVFP4 with huge KV pool
    b200 = plan_capacity("llama-3.1-70b", "b200-192gb", tp_size=1, weight_quant="nvfp4", kv_dtype="fp8")
    assert b200.fits is True
    assert b200.max_concurrent_seqs >= 100
