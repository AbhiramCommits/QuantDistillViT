"""Benchmark helper tests."""

from __future__ import annotations

import numpy as np

from quantdistillvit.bench import benchmark_callable, percentile, timing_stats


def test_percentile_math():
    values = np.arange(1, 101, dtype=np.float64)
    assert abs(percentile(values, 50) - 50.5) < 1e-9
    assert abs(percentile(values, 95) - 95.05) < 1e-9
    assert abs(percentile(values, 99) - 99.01) < 1e-9
    stats = timing_stats(values)
    assert stats["n"] == 100
    assert abs(stats["mean_ms"] - 50.5) < 1e-9
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]


def test_benchmark_runner_schema():
    def double(x):
        return x * 2

    stats = benchmark_callable(double, warmup=1, iters=5, batch_size=2, batch_iters=2)
    required = {
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "mean_ms",
        "img_per_s",
        "batch_p50_ms",
        "batch_size",
        "n",
    }
    assert required.issubset(stats)
    assert stats["n"] == 5
    assert stats["img_per_s"] >= 0.0
