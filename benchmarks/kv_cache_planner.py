#!/usr/bin/env python3
"""KV-Cache Memory & GPU Concurrency Capacity Planner for LLM Serving.

Models LLM transformer architectures (`ModelArchitecture`) and GPU profiles
(`GPUHardwareProfile`) as typed registries consumed by `CapacityPlanner`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelArchitecture:
    name: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class GPUHardwareProfile:
    name: str
    vram_gib: float


MODEL_REGISTRY: dict[str, ModelArchitecture] = {
    "llama-3.1-8b": ModelArchitecture("llama-3.1-8b", 8.03, 32, 8, 128),
    "llama-3.1-70b": ModelArchitecture("llama-3.1-70b", 70.55, 80, 8, 128),
    "llama-3.3-70b": ModelArchitecture("llama-3.3-70b", 70.55, 80, 8, 128),
    "qwen-2.5-32b": ModelArchitecture("qwen-2.5-32b", 32.5, 64, 8, 128),
    "qwen3-32b": ModelArchitecture("qwen3-32b", 32.8, 64, 8, 128),
    "mistral-7b": ModelArchitecture("mistral-7b", 7.24, 32, 8, 128),
}

GPU_REGISTRY: dict[str, GPUHardwareProfile] = {
    "l4-24gb": GPUHardwareProfile("l4-24gb", 24.0),
    "a10g-24gb": GPUHardwareProfile("a10g-24gb", 24.0),
    "a100-40gb": GPUHardwareProfile("a100-40gb", 40.0),
    "l40s-48gb": GPUHardwareProfile("l40s-48gb", 48.0),
    "a100-80gb": GPUHardwareProfile("a100-80gb", 80.0),
    "h100-80gb": GPUHardwareProfile("h100-80gb", 80.0),
    "h200-141gb": GPUHardwareProfile("h200-141gb", 141.0),
    "b200-192gb": GPUHardwareProfile("b200-192gb", 192.0),
    "gb200-192gb": GPUHardwareProfile("gb200-192gb", 192.0),
}

# Backwards-compatible raw dictionary views
MODEL_SPECS = {
    k: {
        "params_b": v.params_b,
        "layers": v.layers,
        "kv_heads": v.kv_heads,
        "head_dim": v.head_dim,
    }
    for k, v in MODEL_REGISTRY.items()
}
GPU_PROFILES = {k: v.vram_gib for k, v in GPU_REGISTRY.items()}

WEIGHT_BYTES_PER_PARAM = {
    "bf16": 2.0,
    "fp8": 1.0,
    "awq_int4": 0.56,  # 4-bit weights + group-128 scale/zero-point overhead
    "nvfp4": 0.53,  # Blackwell microscaled 4-bit floating-point (FP4 + E4M3 block scale)
}

KV_BYTES_PER_ELEM = {
    "fp16": 2.0,
    "fp8": 1.0,
}


@dataclass(frozen=True)
class CapacityPlan:
    model: str
    gpu: str
    tp_size: int
    weight_quant: str
    kv_dtype: str
    seq_len: int
    total_vram_gib: float
    usable_vram_gib: float
    model_weights_gib: float
    activation_overhead_gib: float
    kv_pool_gib: float
    kv_kib_per_token: float
    max_kv_tokens: int
    max_concurrent_seqs: int
    fits: bool


class CapacityPlanner:
    """Computes VRAM allocation and KV-cache concurrency bounds across TP topologies."""

    def __init__(
        self,
        models: dict[str, ModelArchitecture] | None = None,
        gpus: dict[str, GPUHardwareProfile] | None = None,
    ) -> None:
        self.models = models or MODEL_REGISTRY
        self.gpus = gpus or GPU_REGISTRY

    def plan(
        self,
        model_name: str,
        gpu_name: str,
        tp_size: int = 1,
        weight_quant: str = "fp8",
        kv_dtype: str = "fp8",
        seq_len: int = 8192,
        gpu_memory_utilization: float = 0.90,
        activation_overhead_gib: float = 1.5,
    ) -> CapacityPlan:
        if model_name not in self.models:
            raise ValueError(f"Unknown model {model_name!r}; expected one of {list(self.models)}")
        if gpu_name not in self.gpus:
            raise ValueError(f"Unknown GPU {gpu_name!r}; expected one of {list(self.gpus)}")
        if weight_quant not in WEIGHT_BYTES_PER_PARAM:
            raise ValueError(f"Unsupported weight_quant {weight_quant!r}")
        if kv_dtype not in KV_BYTES_PER_ELEM:
            raise ValueError(f"Unsupported kv_dtype {kv_dtype!r}")
        if tp_size < 1 or seq_len < 1 or not (0.0 < gpu_memory_utilization <= 1.0):
            raise ValueError("Invalid tp_size, seq_len, or gpu_memory_utilization")

        spec = self.models[model_name]
        gpu_gib = self.gpus[gpu_name].vram_gib
        total_vram = gpu_gib * tp_size
        usable_vram = total_vram * gpu_memory_utilization

        weights_gib = (spec.params_b * 1e9 * WEIGHT_BYTES_PER_PARAM[weight_quant]) / (1024**3)
        total_act_gib = activation_overhead_gib * tp_size
        kv_pool_gib = usable_vram - weights_gib - total_act_gib

        kv_bytes_per_token = (
            2.0 * spec.layers * spec.kv_heads * spec.head_dim * KV_BYTES_PER_ELEM[kv_dtype]
        )
        kv_kib_per_token = kv_bytes_per_token / 1024.0

        if kv_pool_gib <= 0:
            max_tokens = 0
            max_seqs = 0
            clamped_pool = 0.0
        else:
            max_tokens = int((kv_pool_gib * (1024**3)) // kv_bytes_per_token)
            max_seqs = max_tokens // seq_len
            clamped_pool = kv_pool_gib

        return CapacityPlan(
            model=model_name,
            gpu=gpu_name,
            tp_size=tp_size,
            weight_quant=weight_quant,
            kv_dtype=kv_dtype,
            seq_len=seq_len,
            total_vram_gib=round(total_vram, 2),
            usable_vram_gib=round(usable_vram, 2),
            model_weights_gib=round(weights_gib, 2),
            activation_overhead_gib=round(total_act_gib, 2),
            kv_pool_gib=round(clamped_pool, 2),
            kv_kib_per_token=round(kv_kib_per_token, 2),
            max_kv_tokens=max_tokens,
            max_concurrent_seqs=max_seqs,
            fits=max_seqs >= 1,
        )


_DEFAULT_PLANNER = CapacityPlanner()


def plan_capacity(
    model_name: str,
    gpu_name: str,
    tp_size: int = 1,
    weight_quant: str = "fp8",
    kv_dtype: str = "fp8",
    seq_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    activation_overhead_gib: float = 1.5,
) -> CapacityPlan:
    return _DEFAULT_PLANNER.plan(
        model_name=model_name,
        gpu_name=gpu_name,
        tp_size=tp_size,
        weight_quant=weight_quant,
        kv_dtype=kv_dtype,
        seq_len=seq_len,
        gpu_memory_utilization=gpu_memory_utilization,
        activation_overhead_gib=activation_overhead_gib,
    )


def compare_tp_configs(
    model_name: str,
    gpu_name: str,
    tp_sizes: tuple[int, ...] = (1, 2, 4, 8),
    weight_quant: str = "fp8",
    kv_dtype: str = "fp8",
    seq_len: int = 8192,
) -> list[dict[str, object]]:
    return [
        asdict(
            _DEFAULT_PLANNER.plan(
                model_name,
                gpu_name,
                tp_size=tp,
                weight_quant=weight_quant,
                kv_dtype=kv_dtype,
                seq_len=seq_len,
            )
        )
        for tp in tp_sizes
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM KV-Cache & Concurrency Capacity Planner")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY), default="llama-3.1-8b")
    parser.add_argument("--gpu", choices=list(GPU_REGISTRY), default="h100-80gb")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--weight-quant", choices=list(WEIGHT_BYTES_PER_PARAM), default="fp8")
    parser.add_argument("--kv-dtype", choices=list(KV_BYTES_PER_ELEM), default="fp8")
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--compare-tp", action="store_true")
    args = parser.parse_args()

    if args.compare_tp:
        print(
            json.dumps(
                compare_tp_configs(
                    args.model,
                    args.gpu,
                    weight_quant=args.weight_quant,
                    kv_dtype=args.kv_dtype,
                    seq_len=args.seq_len,
                ),
                indent=2,
            )
        )
        return

    plan = plan_capacity(
        args.model,
        args.gpu,
        tp_size=args.tp,
        weight_quant=args.weight_quant,
        kv_dtype=args.kv_dtype,
        seq_len=args.seq_len,
    )
    print(json.dumps(asdict(plan), indent=2))


if __name__ == "__main__":
    main()
