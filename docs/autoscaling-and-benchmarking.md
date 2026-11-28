# Autoscaling & Latency Benchmarking

## Why Standard Kubernetes HPA Fails for LLMs

1. **VRAM is Pre-Allocated**: vLLM reserves `--gpu-memory-utilization 0.90` at startup; Kubernetes `memory` utilization remains flat at ~90% regardless of traffic.
2. **CPU is Not the Bottleneck**: GPU Tensor Cores and HBM bandwidth saturate while pod CPU usage stays under 20%.

## KEDA Prometheus Triggers (`scaling/`)

- **vLLM V1 (`scaling/keda-vllm-scaledobject.yaml`)**: Polls Prometheus every `10s` on:
  - **Queue Depth (`vllm:num_requests_waiting > 5`)**: Indicates continuous batching slots are saturated and incoming requests are stalled waiting for prefill.
  - **KV-Cache Pressure (`vllm:kv_cache_usage_perc > 0.85`)**: vLLM V1 KV saturation gauge (replaces legacy `vllm:gpu_cache_usage_perc`), scaling out before physical KV blocks exhaust and force preemption/recomputation.
- **SGLang (`scaling/keda-sglang-scaledobject.yaml`)**: Scales on `sglang:num_queue_reqs > 6` and `sglang:token_usage > 0.85`.
- **Asymmetric Stabilization**: `scaleUp.stabilizationWindowSeconds: 0` reacts immediately to bursts; `scaleDown.stabilizationWindowSeconds: 300` prevents thrashing and cold model reload penalties.
- **ServiceMonitor (`scaling/servicemonitor.yaml`)**: Scrapes vLLM/SGLang/trtllm-serve on `port: http` (`8000`/`30000`), Triton TRT-LLM on `port: metrics` (`8002`), and `llm-d-epp` on `port: metrics` (`9090`).

## Benchmarking Methodology (`benchmarks/bench_runner.py`)

Measured metrics across streaming SSE responses:
- **TTFT**: `t_first_non_empty_chunk - t_request_sent`
- **ITL**: `t_chunk[i] - t_chunk[i-1]` for each streamed token
- **TPOT**: `(t_done - t_first_chunk) / max(1, output_tokens - 1)`
- **SLO Goodput (%)**: Fraction of requests meeting both `TTFT <= 250ms` and `TPOT <= 50ms`
