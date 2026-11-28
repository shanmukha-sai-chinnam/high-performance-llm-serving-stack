# LLM Serving Architecture

`high-performance-llm-serving-stack` separates gateway routing, KV/prefix-aware endpoint selection, semantic caching, inference execution, and queue/KV-driven autoscaling into independent Kubernetes layers.

## Request Lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant GW as Gateway & EPP
    participant CACHE as Semantic Cache
    participant E as LLM Engine
    participant P as KEDA

    C->>GW: POST /v1/chat/completions
    GW->>CACHE: Exact SHA-256 / Cosine Lookup
    alt Cache Hit (score >= 0.90)
        CACHE-->>C: Return cached JSON (under 3ms)
    else Cache Miss
        GW->>GW: Query llm-d EPP (ext-proc)
        GW->>E: Route to prefix-warm, lowest-queue replica
        E-->>C: Stream TTFT + TPOT SSE tokens
    end
    E->>P: Export queue & KV cache %
    P->>E: Scale 1 to 8 replicas
```

## Gateway & Intelligent Routing Options

1. **Gateway API Inference Extension (`GAIE v1`) + `llm-d` EPP (`gateways/gaie-llm-d/`)**:
   - Uses GA `inference.networking.k8s.io/v1` `InferencePool` + `HTTPRoute` with `endpointPickerRef` (`failClose`).
   - The `llm-d-epp` scheduler (`EndpointPickerConfig`) scores backends over Envoy `ext-proc` (`:9002`) using `prefix-cache-scorer`, `kv-cache-utilization-scorer`, and `queue-scorer`.
2. **Envoy AI Gateway (`gateways/envoy-ai-gateway/`)**:
   - Kubernetes Gateway API native (`GatewayClass`, `Gateway`, `AIGatewayRoute`, `AIServiceBackend`).
   - Weighted canary splitting (80% vLLM / 20% SGLang) and `BackendTrafficPolicy` token rate limiting by `x-tenant-id`.
3. **LiteLLM Proxy (`gateways/litellm/`)**:
   - Unified OpenAI schema across vLLM, SGLang, and Triton endpoints with `latency-based-routing` and Prometheus callbacks.
4. **Semantic Cache Proxy (`gateways/semantic-cache/proxy.py`)**:
   - Two-stage lookup: SHA-256 exact match (isolated by model and `response_format` / `structured_outputs` schema digest) followed by 128-dimensional L2-normalized bigram cosine similarity (`threshold >= 0.90`).
   - Supports SSE streaming passthrough, `X-Cache-Bypass: true`, and exports `llm_cache_hits_total{match_type="exact|semantic"}`.
