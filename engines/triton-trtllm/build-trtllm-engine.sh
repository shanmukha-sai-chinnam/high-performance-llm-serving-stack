#!/usr/bin/env bash
set -euo pipefail

# Build a TensorRT-LLM engine with ModelOpt FP8 or Blackwell NVFP4 quantization,
# paged KV cache, and inflight batching for deployment inside NVIDIA Triton Inference Server.
# For PyTorch-native zero-AOT-compile serving, see engines/triton-trtllm/trtllm-serve-nvfp4.yaml.

MODEL_DIR="${MODEL_DIR:-/models/Llama-3.1-8B-Instruct}"
QUANT_FORMAT="${QUANT_FORMAT:-fp8}" # fp8 (Hopper/Ada/Blackwell) or nvfp4 (Blackwell SM100)
CKPT_DIR="${CKPT_DIR:-/checkpoints/llama-3.1-8b-${QUANT_FORMAT}}"
ENGINE_DIR="${ENGINE_DIR:-/engines/llama-3.1-8b-${QUANT_FORMAT}-tp1}"
TP_SIZE="${TP_SIZE:-1}"

echo "[trtllm] Step 1: Quantizing HuggingFace checkpoint via NVIDIA ModelOpt (${QUANT_FORMAT})..."
python3 /opt/TensorRT-LLM/examples/quantization/quantize.py \
  --model_dir "${MODEL_DIR}" \
  --output_dir "${CKPT_DIR}" \
  --dtype bfloat16 \
  --qformat "${QUANT_FORMAT}" \
  --kv_cache_dtype fp8 \
  --tp_size "${TP_SIZE}"

echo "[trtllm] Step 2: Compiling TensorRT-LLM engine with paged KV cache and FP8/NVFP4 GEMM plugins..."
trtllm-build \
  --checkpoint_dir "${CKPT_DIR}" \
  --output_dir "${ENGINE_DIR}" \
  --gemm_plugin auto \
  --gpt_attention_plugin auto \
  --paged_kv_cache enable \
  --remove_input_padding enable \
  --use_paged_context_fmha enable \
  --max_batch_size 128 \
  --max_input_len 8192 \
  --max_seq_len 16384 \
  --max_num_tokens 8192

echo "[trtllm] Engine compiled at ${ENGINE_DIR}"
