# High-Performance LLM Serving Stack

Multi-engine LLM inference infrastructure covering vLLM V1 (Model Runner V2, EAGLE-3, XGrammar, NIXL), SGLang (RadixAttention + HiCache), Triton + TensorRT-LLM (`trtllm-serve` NVFP4 & ModelOpt), Gateway API Inference Extension (`GAIE v1`) + `llm-d` EPP, NVIDIA Dynamo, Envoy AI Gateway, LiteLLM, semantic caching, KEDA queue/KV-cache autoscaling, and async TTFT/TPOT/Goodput benchmarking.

---

## Architecture

```mermaid
flowchart TB
    CLIENT["Clients (REST / SSE)"] --> GW["API Gateway / GAIE v1\nEnvoy + llm-d EPP (:9002) / LiteLLM (:4000)"]
    BENCH["Locust / k6 / bench_runner.py\nTTFT, TPOT, ITL, Goodput"] --> GW
    GW --> CACHE["Semantic + Exact Cache\nCosine Similarity (:4001)"]
    CACHE -->|"Cache Miss"| ROUTER["KV-Prefix & Queue-Aware Router\n(EPP / Dynamo)"]

    subgraph Engines["Inference Engines"]
        VLLM["vLLM V1 + MRV2 (:8000)\nFP8 / EAGLE-3 / XGrammar / NIXL"]
        SGLANG["SGLang (:30000)\nRadixAttention + HiCache"]
        TRITON["Triton + TRT-LLM / trtllm-serve\nNVFP4 / Inflight Batching"]
    end

    ROUTER -->|"Prefix + KV Affinity"| VLLM
    ROUTER -->|"Radix / HiCache"| SGLANG
    ROUTER -.->|"NVFP4 / Optional"| TRITON

    VLLM -->|"vllm:num_requests_waiting & kv_cache_usage_perc"| KEDA["KEDA ScaledObject\n(1..8 Replicas)"]
    KEDA -->|"Horizontal Scale"| VLLM
```

---

## Repository Structure

```
high-performance-llm-serving-stack/
├── docs/
│   ├── architecture.md                     # GAIE v1 + llm-d EPP, Envoy AI Gateway, LiteLLM, semantic cache
│   ├── prefill-decode-and-kv-cache.md      # Prefill vs decode bounds, KV-cache math, MRV2 & HiCache
│   ├── quantization-and-speculative.md     # Blackwell NVFP4, FP8 E4M3, AWQ/GPTQ, EAGLE-3 speculative math
│   ├── autoscaling-and-benchmarking.md     # KEDA V1 triggers, TTFT/TPOT/ITL/SLO goodput methodology
│   └── disaggregated-prefill-decode.md     # NIXL RDMA, NVIDIA Dynamo, GAIE EPP, XGrammar FSM decoding
├── engines/
│   ├── vllm/
│   │   ├── deployment.yaml                 # vLLM V1 + Model Runner V2 (FP8, XGrammar, prefix caching)
│   │   ├── disaggregated-pd-deployment.yaml # Disaggregated prefill/decode workers via NIXL RDMA
│   │   ├── dynamo-disaggregated.yaml       # NVIDIA Dynamo DynamoGraphDeployment (vLLM + NIXL)
│   │   ├── multi-lora-deployment.yaml      # Dynamic multi-LoRA multiplexed vLLM V1 Deployment
│   │   ├── speculative-deployment.yaml     # vLLM V1 EAGLE-3 speculative decoding (--speculative-config)
│   │   ├── multi-node-tp-pp.yaml           # LeaderWorkerSet 70B multi-node (TP=8, PP=2)
│   │   └── mock-deployment.yaml            # Local Kubernetes mock vLLM V1 server for Kind
│   ├── sglang/
│   │   ├── deployment.yaml                 # SGLang RadixAttention + HiCache + XGrammar + FP8 KV cache
│   │   └── radix-cache-benchmark.py        # Cold vs warm shared-prefix TTFT speedup benchmark
│   ├── triton-trtllm/
│   │   ├── deployment.yaml                 # Triton 25.12 server with TensorRT-LLM backend
│   │   ├── trtllm-serve-nvfp4.yaml         # PyTorch-native trtllm-serve with Blackwell NVFP4
│   │   ├── build-trtllm-engine.sh          # ModelOpt FP8/NVFP4 quantization + trtllm-build compiler
│   │   └── model_repository/tensorrt_llm/config.pbtxt
│   └── mock_engine/
│       ├── server.py                       # FastAPI SSE server with V1 metrics & structured JSON support
│       └── Dockerfile
├── gateways/
│   ├── gaie-llm-d/
│   │   ├── inference-pool.yaml             # GAIE v1 InferencePool + HTTPRoute
│   │   └── epp-deployment.yaml             # llm-d Endpoint Picker (EPP) + EndpointPickerConfig
│   ├── litellm/                            # Latency-based router + caching + Prometheus metrics
│   ├── envoy-ai-gateway/                   # K8s Gateway API, AIGatewayRoute canary split, token rate limits
│   └── semantic-cache/proxy.py             # Cosine-similarity + SHA-256 exact match cache reverse proxy
├── configs/
│   ├── quantization-matrix.yaml            # BF16, FP8 E4M3, NVFP4, AWQ INT4, GPTQ INT4 matrix
│   ├── quantization-fp8.yaml               # Quantization strategy reference (incl. Blackwell NVFP4)
│   ├── multi-lora-serving.yaml             # Multi-tenant LoRA adapter LRU & rank budget specification
│   └── kv-cache-tuning.yaml                # vLLM V1/MRV2, SGLang HiCache, EAGLE-3, XGrammar config
├── scaling/
│   ├── keda-vllm-scaledobject.yaml         # Scales on vllm:num_requests_waiting & vllm:kv_cache_usage_perc
│   ├── keda-sglang-scaledobject.yaml       # Scales on sglang:num_queue_reqs & sglang:token_usage
│   └── servicemonitor.yaml                 # Prometheus ServiceMonitor across vLLM, SGLang, Triton, EPP
├── benchmarks/
│   ├── bench_runner.py                     # Async SSE benchmark (p50/p90/p95/p99 TTFT, TPOT, ITL, Goodput)
│   ├── kv_cache_planner.py                 # GQA KV-cache & max-concurrency VRAM planner (H100/H200/B200/GB200)
│   ├── prefix_aware_router.py              # Prefix-hash vs round-robin KV locality router simulator
│   ├── structured_output_bench.py          # JSON schema compliance probe (response_format & structured_outputs)
│   ├── compare_reports.py                  # Side-by-side Markdown table generator across runs
│   ├── locustfile.py                       # Locust streaming TTFT/TPOT load test
│   └── k6-load-test.js                     # k6 staged ramp/burst load test with p95 SLO thresholds
├── tests/
│   ├── test_mock_engine.py                 # FastAPI SSE, V1 metrics & structured output verification
│   ├── test_semantic_cache.py              # Exact, semantic hit/miss, LRU eviction, schema isolation tests
│   ├── test_kv_planner.py                  # KV capacity sizing, router & JSON schema compliance unit tests
│   ├── test_bench_runner.py                # Percentile interpolation & SLO goodput tests
│   └── test_manifests.py                   # GAIE v1, KEDA V1 metrics, and label alignment tests
├── justfile
├── pyproject.toml
└── .github/workflows/ci.yml
```

---

## Key Engineering Highlights

1. **Multi-Engine Parity (vLLM V1, SGLang HiCache, TRT-LLM NVFP4)**:
   - **vLLM V1 (`engines/vllm/deployment.yaml`)**: Runs `VLLM_USE_V1=1` and `VLLM_USE_V2_MODEL_RUNNER=1` with FP8 weights/KV, `--structured-outputs-config '{"backend":"xgrammar"}'`, and **EAGLE-3** speculative decoding (`--speculative-config`) in `speculative-deployment.yaml`.
   - **Disaggregated P/D (`engines/vllm/disaggregated-pd-deployment.yaml`, `dynamo-disaggregated.yaml`)**: Separates compute-bound prefill (`NixlConnector` `kv_producer`) from HBM-bound decode (`kv_consumer`) over RDMA/UCX and NVIDIA Dynamo `DynamoGraphDeployment`.
   - **SGLang (`engines/sglang/deployment.yaml`)**: Combines `--schedule-policy lpm` RadixAttention with `--enable-hierarchical-cache` (HiCache) and `--grammar-backend xgrammar`.
   - **Triton + TensorRT-LLM (`engines/triton-trtllm/`)**: Supports both `trtllm-build` ModelOpt FP8/NVFP4 engines and PyTorch-native `trtllm-serve` for Blackwell NVFP4.

2. **GAIE v1 + llm-d EPP & Semantic Caching**:
   - **GAIE + `llm-d` (`gateways/gaie-llm-d/`)**: Routes via `inference.networking.k8s.io/v1` `InferencePool` and `llm-d-epp` (`prefix-cache-scorer`, `kv-cache-utilization-scorer`, `queue-scorer`).
   - **Semantic Cache Proxy (`gateways/semantic-cache/proxy.py`)**: Short-circuits exact SHA-256 hits and high-similarity (`>= 0.90` cosine) paraphrases while passing SSE streams cleanly.

3. **Queue & KV-Driven Autoscaling**:
   - KEDA (`scaling/keda-vllm-scaledobject.yaml`) scales replicas `1 -> 8` with `0s` scale-up stabilization when `vllm:num_requests_waiting > 5` or `vllm:kv_cache_usage_perc > 0.85`.

---

## Local-First Validation & Benchmarking

Run the mock inference engine, semantic cache proxy, and async benchmark suite locally on CPU:

```bash
# 1. Run unit tests (mock engine, semantic cache, KV planner, manifest checks)
uv run --no-project --with fastapi --with uvicorn --with httpx --with pydantic --with prometheus-client --with pytest pytest -v tests/

# 2. Start local mock vLLM V1 engine on :8000 (Terminal 1)
uv run --with fastapi --with uvicorn --with prometheus-client python3 engines/mock_engine/server.py

# 3. Start semantic cache proxy on :4001 (Terminal 2)
UPSTREAM_URL=http://localhost:8000 uv run --with fastapi --with uvicorn --with httpx --with prometheus-client python3 gateways/semantic-cache/proxy.py

# 4. Run streaming TTFT/TPOT/ITL benchmark (Terminal 3)
uv run --with httpx python3 benchmarks/bench_runner.py --url http://localhost:8000 --concurrency 12 --requests 40 --out /tmp/bench-vllm.json
```

---

## Documentation Index

- [Serving Architecture & Gateways](docs/architecture.md)
- [Prefill vs Decode & KV-Cache Math](docs/prefill-decode-and-kv-cache.md)
- [Quantization & Speculative Decoding](docs/quantization-and-speculative.md)
- [KEDA Autoscaling & Benchmarking](docs/autoscaling-and-benchmarking.md)
- [Disaggregated Prefill/Decode & Constrained Decoding](docs/disaggregated-prefill-decode.md)
