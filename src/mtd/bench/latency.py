"""Latency timing helpers for the runtime report (deliverable 7). Kept free of torch so they can be
tested without a GPU; `scripts/benchmark.py` passes `torch.cuda.synchronize` as `sync`."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np


def time_fn(fn: Callable[[], object], warmup: int, iters: int,
            sync: Callable[[], object] | None = None,
            clock: Callable[[], float] = time.perf_counter) -> list[float]:
    """Wall time in ms of `iters` calls of `fn`, after `warmup` untimed calls. `sync` (e.g. CUDA
    synchronize) runs before each stop so queued GPU work is counted."""
    sync = sync or (lambda: None)
    for _ in range(warmup):
        fn()
    sync()
    out = []
    for _ in range(iters):
        t0 = clock()
        fn()
        sync()
        out.append((clock() - t0) * 1000.0)
    return out


def latency_stats(times_ms: Sequence[float]) -> dict:
    """n, mean / p50 / p90 / p99 in ms, and throughput (1000 / mean) in frames per second."""
    t = np.asarray(times_ms, float)
    if t.size == 0:
        raise ValueError("no timings")
    mean = float(t.mean())
    return {"n": int(t.size), "mean_ms": mean, "p50_ms": float(np.percentile(t, 50)),
            "p90_ms": float(np.percentile(t, 90)), "p99_ms": float(np.percentile(t, 99)),
            "fps": 1000.0 / mean}
