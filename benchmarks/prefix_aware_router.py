"""Prefix-aware consistent-hash router vs. round-robin KV cache hit-rate evaluator."""

from __future__ import annotations

import argparse
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RoutingSimReport:
    total_requests: int
    prefix_aware_hits: int
    round_robin_hits: int
    prefix_aware_hit_rate: float
    round_robin_hit_rate: float
    max_worker_load_ratio: float


class RoutingStrategy(Protocol):
    loads: dict[str, int]
    def route(self, prompt: str) -> str: ...


class RoundRobinRouter:
    def __init__(self, worker_ids: list[str]) -> None:
        if not worker_ids:
            raise ValueError("worker_ids must not be empty")
        self.worker_ids = list(worker_ids)
        self.loads: dict[str, int] = dict.fromkeys(self.worker_ids, 0)
        self._cursor = 0

    def route(self, prompt: str) -> str:
        _ = prompt
        chosen = self.worker_ids[self._cursor % len(self.worker_ids)]
        self._cursor += 1
        self.loads[chosen] += 1
        return chosen


class PrefixAwareRouter:
    """Routes prompts sharing a system/RAG prefix to the same worker within a load bound."""

    def __init__(self, worker_ids: list[str], prefix_chars: int = 256, max_skew: float = 1.35) -> None:
        if not worker_ids:
            raise ValueError("worker_ids must not be empty")
        if max_skew < 1.0:
            raise ValueError("max_skew must be >= 1.0")
        self.worker_ids = list(worker_ids)
        self.prefix_chars = prefix_chars
        self.max_skew = max_skew
        self.loads: dict[str, int] = dict.fromkeys(self.worker_ids, 0)
        self._rr_fallback = RoundRobinRouter(self.worker_ids)

    def _hash_idx(self, prefix: str, salt: int = 0) -> int:
        digest = hashlib.sha256(f"{salt}:{prefix}".encode()).digest()
        return int.from_bytes(digest[:8], "big") % len(self.worker_ids)

    def route(self, prompt: str) -> str:
        prefix = prompt[: self.prefix_chars]
        avg_load = sum(self.loads.values()) / len(self.worker_ids)
        load_cap = max(4.0, avg_load * self.max_skew)

        chosen = None
        for salt in range(len(self.worker_ids)):
            candidate = self.worker_ids[self._hash_idx(prefix, salt=salt)]
            if self.loads[candidate] <= load_cap:
                chosen = candidate
                break
        if chosen is None:
            chosen = min(self.worker_ids, key=lambda wid: self.loads[wid])

        self.loads[chosen] += 1
        return chosen

    def release(self, worker_id: str) -> None:
        if worker_id in self.loads:
            self.loads[worker_id] = max(0, self.loads[worker_id] - 1)

    def route_round_robin(self) -> str:
        return self._rr_fallback.route("")


class WorkerLRUCachePool:
    """Tracks bounded per-worker KV prefix cache slots via LRU eviction."""

    def __init__(self, worker_ids: list[str], capacity_per_worker: int) -> None:
        self.capacity = capacity_per_worker
        self._caches: dict[str, OrderedDict[str, None]] = {
            w: OrderedDict() for w in worker_ids
        }

    def access(self, worker_id: str, key: str) -> bool:
        lru = self._caches[worker_id]
        if key in lru:
            lru.move_to_end(key)
            return True
        lru[key] = None
        if len(lru) > self.capacity:
            lru.popitem(last=False)
        return False


def _evaluate_strategy(
    strategy: RoutingStrategy,
    prompts: list[str],
    worker_ids: list[str],
    prefix_chars: int,
    max_cache_entries_per_worker: int,
) -> tuple[int, float]:
    cache = WorkerLRUCachePool(worker_ids, capacity_per_worker=max_cache_entries_per_worker)
    hits = 0
    for prompt in prompts:
        key = hashlib.sha256(prompt[:prefix_chars].encode("utf-8")).hexdigest()
        worker = strategy.route(prompt)
        if cache.access(worker, key):
            hits += 1
    avg_load = len(prompts) / len(worker_ids) if prompts else 0.0
    max_load = max(strategy.loads.values()) if prompts else 0
    ratio = round(max_load / avg_load, 3) if avg_load > 0 else 0.0
    return hits, ratio


def simulate_cache_locality(
    prompts: list[str],
    num_workers: int = 4,
    prefix_chars: int = 128,
    max_cache_entries_per_worker: int = 64,
) -> RoutingSimReport:
    """Compare prefix-cache hit rates between prefix-aware and round-robin scheduling."""
    workers = [f"vllm-{i}" for i in range(num_workers)]
    pa_hits, pa_ratio = _evaluate_strategy(
        PrefixAwareRouter(workers, prefix_chars=prefix_chars),
        prompts,
        workers,
        prefix_chars,
        max_cache_entries_per_worker,
    )
    rr_hits, _ = _evaluate_strategy(
        RoundRobinRouter(workers),
        prompts,
        workers,
        prefix_chars,
        max_cache_entries_per_worker,
    )
    n = len(prompts)
    return RoutingSimReport(
        total_requests=n,
        prefix_aware_hits=pa_hits,
        round_robin_hits=rr_hits,
        prefix_aware_hit_rate=round(pa_hits / n, 4) if n else 0.0,
        round_robin_hit_rate=round(rr_hits / n, 4) if n else 0.0,
        max_worker_load_ratio=pa_ratio,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefix-aware vs. round-robin KV cache hit simulator")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=200)
    args = parser.parse_args()

    templates = [
        "SYSTEM: You are an SRE analyzing Kubernetes GPU telemetry and NVLink topology across clusters.",
        "SYSTEM: Convert user SQL intent into read-only Postgres queries without dropping tables.",
        "SYSTEM: Audit Terraform and OpenTofu diffs for public S3 buckets or overly permissive IAM wildcards.",
        "SYSTEM: Summarize clinical trial inclusion criteria into structured JSON matching schema v2.",
    ]
    batch = [f"{templates[i % len(templates)]} User turn #{i}" for i in range(args.prompts)]
    print(simulate_cache_locality(batch, num_workers=args.workers))


if __name__ == "__main__":
    main()
