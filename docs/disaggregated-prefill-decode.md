# Disaggregated Prefill/Decode & Constrained Decoding

## 1. Why Co-Located Prefill + Decode Breaks Tail SLOs

Co-locating prefill (compute-bound) and decode (memory-bandwidth bound) on the same GPU pool creates two structural conflicts:

1. **Prefill Interference**: A single 16k-token prompt entering prefill stalls co-scheduled decode batches for 150-400ms, causing TTFT/TPOT jitter.
2. **Hardware Mismatch**: Prefill saturates FP8/BF16 Tensor Cores (`Compute`), whereas decode saturates HBM bandwidth (`GB/s`) and requires high KV-cache capacity.

## 2. Disaggregated Architecture (Splitwise / DistServe / NIXL)

Production clusters split inference replicas into two specialized pools connected over RDMA / NVLink:

```mermaid
flowchart TB
    CLIENT["Client Request"] --> ROUTER["AI Gateway Router"]
    ROUTER --> PREFILL["Prefill Pool\nHigh Compute FLOPs (TP=4)"]
    PREFILL -->|"Zero-Copy RDMA / NIXL\nKV-Cache Pages"| DECODE["Decode Pool\nHigh HBM Bandwidth & Capacity"]
    DECODE -->|"Stream Output Tokens"| CLIENT
```

- **Prefill Pool**: Runs short-lived high-compute iterations; emits the first token and pushes KV-cache pages asynchronously over GPUDirect RDMA to a Decode worker.
- **Decode Pool**: Never executes long prefills; maintains steady low-jitter TPOT (`<15ms/token`) at high batch concurrency.

## 3. Production Orchestrators: NVIDIA Dynamo, llm-d & Gateway API Inference Extension (GAIE)

Modern Kubernetes-native disaggregated serving stacks replace ad-hoc proxies with three tightly integrated layers:

1. **vLLM V1 + Model Runner V2 + NIXL** (`engines/vllm/disaggregated-pd-deployment.yaml`): vLLM V1 (`VLLM_USE_V1=1`, `VLLM_USE_V2_MODEL_RUNNER=1`) uses GPU-native persistent batching and async scheduling, pairing with **NIXL** (`NixlConnector`) so prefill workers (`kv_producer`) push KV pages directly into decode memory (`kv_consumer`) over RDMA/NVLink without router relays.
2. **Gateway API Inference Extension (`GAIE v1`) + `llm-d` Endpoint Picker (`EPP`)** (`gateways/gaie-llm-d/inference-pool.yaml`, `gateways/gaie-llm-d/epp-deployment.yaml`): Envoy routes traffic via `HTTPRoute` to a GA `inference.networking.k8s.io/v1` `InferencePool` after querying `llm-d-epp` over `ext-proc` (`:9002`), scoring real-time `prefix-cache-scorer`, `kv-cache-utilization-scorer`, and `queue-scorer` telemetry.
3. **NVIDIA Dynamo** (`engines/vllm/dynamo-disaggregated.yaml`): Declarative `DynamoGraphDeployment` (`nvidia.com/v1beta1`) orchestrating KV-aware routing (`DYN_ROUTER_MODE=kv`), disaggregated prefill/decode pools (`dynamo.vllm`), and NIXL RDMA transfers.

## 4. Constrained Decoding / Structured Outputs

When serving tool calls or strict JSON schemas (`xgrammar` via `--structured-outputs-config '{"backend":"xgrammar"}'` in vLLM V1 or `--grammar-backend xgrammar` in SGLang; verified by `benchmarks/structured_output_bench.py`):
- A compiled Finite State Machine (FSM) masks invalid vocabulary logits at each decode step (`-inf` before softmax) inside Model Runner V2's async sampling loop.
- **Jump-Forward Decoding (SGLang)**: Deterministic boilerplate tokens (`{"status": "`) advance the FSM without invoking a full GPU forward pass, accelerating structured JSON generation by 1.5x-2.5x.
