import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from bench_runner import RequestSample, percentile, summarize_samples


def test_percentile_interpolation():
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(vals, 50) == 30.0
    assert percentile(vals, 0) == 10.0
    assert percentile(vals, 100) == 50.0


def test_summarize_samples_slo_goodput():
    samples = [
        RequestSample(ttft_ms=100.0, tpot_ms=20.0, e2e_ms=500.0, itl_list_ms=[20.0, 20.0], output_tokens=20),
        RequestSample(ttft_ms=300.0, tpot_ms=25.0, e2e_ms=800.0, itl_list_ms=[25.0, 25.0], output_tokens=20),
        RequestSample(ttft_ms=120.0, tpot_ms=15.0, e2e_ms=420.0, itl_list_ms=[15.0, 15.0], output_tokens=20),
        RequestSample(ttft_ms=0.0, tpot_ms=0.0, e2e_ms=0.0, output_tokens=0, error="timeout"),
    ]
    summary = summarize_samples(samples, wall_time_sec=2.0, ttft_slo_ms=250.0, tpot_slo_ms=50.0)
    assert summary["successful"] == 3
    assert summary["failed"] == 1
    assert summary["output_tokens_per_sec"] == 30.0
    assert summary["goodput_slo_pct"] == 66.67
