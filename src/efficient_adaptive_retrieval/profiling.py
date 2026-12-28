"""Latency and resource profiling for the retrieval stages.

Cost *units* (postings visited + dense documents scored) are deterministic
and machine-independent, but they are not latency. This module measures the
wall-clock side honestly:

* per-stage single-query latency (batch size 1, the serving case) --
  BM25 search, query encoding, dense exact scan, fusion, and the two
  end-to-end policies (always-fuse vs adaptive routing);
* batch-amortised query-encoding throughput, reported separately and never
  mixed into the single-query numbers;
* index build time and in-memory size of each stage;
* the machine the numbers came from (platform, CPU count, library
  versions), because latencies do not transfer across hardware.

All summaries report mean, p50, p90, p95, p99, min, max and sd over the
measured queries, after a warm-up pass whose timings are discarded.
"""

from __future__ import annotations

import os
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def summarise_latencies(samples_ms: Sequence[float]) -> dict[str, float]:
    """Distribution summary for a list of per-query latencies in ms."""
    arr = np.asarray(list(samples_ms), dtype=float)
    if arr.size == 0:
        raise ValueError("no latency samples")
    mean = float(arr.mean())
    return {
        "n": int(arr.size),
        "mean_ms": mean,
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "sd_ms": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "throughput_qps_at_mean": 1000.0 / mean if mean > 0 else float("inf"),
    }


def time_per_item(fn: Callable[[Any], Any], items: Sequence[Any],
                  warmup: int = 3) -> list[float]:
    """Time ``fn(item)`` per item in ms, discarding the first ``warmup`` items.

    Warm-up items are still executed (so caches/JIT/ORT sessions are hot)
    but their timings are not returned.
    """
    samples: list[float] = []
    for i, item in enumerate(items):
        t0 = time.perf_counter()
        fn(item)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            samples.append(elapsed_ms)
    return samples


def time_repeated(fn: Callable[[], Any], repeats: int = 5,
                  warmup: int = 1) -> dict[str, float]:
    """Time a zero-argument callable repeatedly; summary in ms."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return summarise_latencies(samples)


def machine_info() -> dict[str, Any]:
    """Hardware/software context that latency numbers must be read with."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(),
        "numpy": np.__version__,
        "processor": platform.processor() or platform.machine(),
    }
    try:
        import onnxruntime

        info["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        info["onnxruntime"] = None
    # Linux-only load average is a useful contention caveat; absent elsewhere.
    try:
        info["load_average_1_5_15min"] = [round(v, 2) for v in os.getloadavg()]
    except (AttributeError, OSError):
        info["load_average_1_5_15min"] = None
    return info


def index_memory_report(bm25_index: Any, dense_index: Any) -> dict[str, Any]:
    """In-memory footprint of the BM25 and dense indexes (bytes, approximate).

    BM25 postings are counted exactly (entries) and sized with a stated
    per-entry estimate; the dense matrix size is exact.
    """
    n_postings = sum(len(pl) for pl in bm25_index.postings.values())
    dense_bytes = int(dense_index.doc_emb.nbytes) if dense_index is not None else 0
    return {
        "bm25_vocabulary_terms": len(bm25_index.postings),
        "bm25_posting_entries": int(n_postings),
        # (doc index, tf) as two int32 in a packed layout; the Python
        # list-of-tuples representation used here is larger -- this is the
        # packed lower bound, labelled as such.
        "bm25_postings_packed_bytes_estimate": int(n_postings * 8),
        "dense_embedding_matrix_bytes": dense_bytes,
        "dense_embedding_matrix_mb": dense_bytes / 1e6,
        "dense_dim": int(dense_index.dim) if dense_index is not None else 0,
        "corpus_docs": int(bm25_index.n),
    }


def median_of_runs(values: Sequence[float]) -> float:
    """Median helper kept for callers summarising repeated profile runs."""
    return float(statistics.median(values))
