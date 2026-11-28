# Quantization & Speculative Decoding

## Weight & KV-Cache Quantization (`configs/quantization-matrix.yaml`)

| Format | Bits | Llama-3.1-8B VRAM | Llama-3.1-70B VRAM | Target Hardware | Kernel |
| :--- | ---: | ---: | ---: | :--- | :--- |
| BF16 / FP16 | 16 | 16.06 GiB | 141.1 GiB | Ampere / Hopper | cuBLAS BF16 GEMM |
| FP8 (E4M3) | 8 | 8.03 GiB | 70.5 GiB | Ada / Hopper / Blackwell | CUTLASS FP8 W8A8 Tensor Core |
| NVFP4 (FP4) | 4 | ~4.25 GiB | ~37.4 GiB | Blackwell (`B200` / `GB200`) | 2nd-Gen Transformer Engine Microscaled FP4 |
| AWQ (INT4) | 4 | 4.55 GiB | 39.8 GiB | Turing / Ampere / Ada / Hopper | Marlin W4A16 Fused Dequant |
| GPTQ (INT4) | 4 | 4.50 GiB | 39.5 GiB | Ampere / Ada / Hopper | Marlin / ExLlamaV2 |

- **Why FP8 requires Compute >= 8.9**: Ada Lovelace and Hopper GPUs include native FP8 Tensor Cores (`W8A8` compute throughput doubles vs FP16). On Ampere (A100), FP8 lacks native Tensor Core instructions and falls back to dequantizing to FP16, where `awq_marlin` (W4A16) provides superior decode bandwidth savings.
- **Blackwell NVFP4 (`FP4`)**: Uses hardware microscaled FP4 (block-level E4M3 scaling factors per 16 values), cutting 70B+ and frontier MoE weight footprints ~3.7x vs BF16 without `W4A16` dequant bottlenecks.

## Speculative Decoding & EAGLE-3 (`engines/vllm/speculative-deployment.yaml`)

Decode latency is limited by reading model weights from HBM for every single token. Speculative decoding amortizes weight loads across $K$ candidate tokens:

1. An **EAGLE-3** multi-layer feature-fusion draft head (`--speculative-config '{"method":"eagle3","model":"yuhuili/EAGLE3-LLaMA3.1-Instruct-8B","num_speculative_tokens":5}'`) predicts $K=5$ draft tokens directly from fused target hidden states inside vLLM V1 / Model Runner V2 without duplicating a full standalone draft LLM.
2. The target model (`Llama-3.1-8B-Instruct` or 70B) verifies all $K+1$ positions in **one parallel forward pass**.
3. If acceptance rate $\alpha = 0.75$ and $K = 5$, expected accepted tokens per verification step is:

$$\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{K+1}}{1 - \alpha} = \frac{1 - 0.75^6}{0.25} \approx 3.29 \text{ tokens/step}$$

Result: identical output distribution (lossless rejection sampling) with 1.8x–3.0x lower TPOT at low-to-moderate concurrency.
