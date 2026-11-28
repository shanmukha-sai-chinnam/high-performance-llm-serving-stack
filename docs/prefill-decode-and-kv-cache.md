# Prefill, Decode & KV-Cache Mechanics

## Two-Phase Transformer Execution

1. **Prefill Phase (TTFT)**:
   - Evaluates all $N_{\text{prompt}}$ input tokens in a single parallel forward pass using matrix-matrix multiplications (`GEMM`).
   - Compute-bound on GPU Tensor Cores (FP16/BF16/FP8).
   - Output: the first generated token and the initial Key-Value (KV) tensors across all transformer layers.

2. **Decode Phase (TPOT)**:
   - Generates tokens $t_1, t_2, \dots, t_M$ autoregressively one step at a time using matrix-vector products (`GEMV`).
   - Memory-bandwidth bound: each step reads all model weights plus the growing KV-cache from HBM into SRAM.
   - Arithmetic intensity is low (~1-2 FLOPs/byte at batch size 1), making HBM bandwidth (e.g. `3.35 TB/s` on H100 SXM) and continuous batching the primary throughput levers.

## KV-Cache Memory Formula

For a transformer using Grouped-Query Attention (GQA):

$$\text{Bytes}_{\text{KV}} = 2 \times L \times H_{\text{kv}} \times d_{\text{head}} \times S \times B \times \text{bytes/elem}$$

For `Llama-3.1-8B-Instruct` ($L=32$, $H_{\text{kv}}=8$, $d_{\text{head}}=128$, FP16 = 2 bytes):

$$2 \times 32 \times 8 \times 128 \times 2 = 131,072 \text{ bytes/token} = 128 \text{ KiB/token}$$

At context length $S = 8192$ and batch size $B = 64$:

$$128 \text{ KiB} \times 8192 \times 64 = 64 \text{ GiB of KV-cache alone}$$

With **FP8 KV-cache quantization (`--kv-cache-dtype fp8`)**, memory drops by 50% to `32 GiB`, doubling maximum concurrent batch capacity.

## Engine Optimizations

- **PagedAttention + Model Runner V2 (vLLM V1)**: Allocates KV-cache in fixed 16-token physical blocks mapped via a logical block table, cutting fragmentation waste from 60-80% down to `<4%`, while MRV2 keeps batch state GPU-resident with async CPU/GPU overlap.
- **Chunked Prefill (`--enable-chunked-prefill --max-num-batched-tokens 2048`)**: Splits long 8k-32k prompts into 2048-token chunks interleaved with decode iterations, preventing prefill stalls from spiking TPOT on concurrent streaming users.
- **RadixAttention + HiCache (SGLang)**: Retains KV blocks in an LRU radix tree across requests and spills cold prefix trees via `--enable-hierarchical-cache` (HiCache) from HBM to Host DRAM / NVMe / 3FS so shared system instructions and multi-turn conversations incur zero recomputation.
