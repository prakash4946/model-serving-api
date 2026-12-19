"""Localhost load test with urllib: real latency/throughput numbers.

Numbers are for this machine, this model, loopback only -- they measure the
serving stack overhead, not any production deployment.
"""
from __future__ import annotations

import json
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SAMPLE = {"age": 41, "income_k": 72, "tenure_months": 18,
          "monthly_spend": 95, "support_tickets": 3}


def _one_request(url: str) -> tuple[float, int]:
    body = json.dumps({"features": SAMPLE}).encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
            return time.perf_counter() - start, resp.status
    except Exception:
        return time.perf_counter() - start, 0


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(pct / 100 * len(sorted_values)))
    return sorted_values[idx]


def run_load_test(base_url: str, n_requests: int = 200,
                  concurrency: int = 10) -> dict:
    url = base_url.rstrip("/") + "/predict"
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        outcomes = list(pool.map(lambda _: _one_request(url), range(n_requests)))
    wall = time.perf_counter() - wall_start
    latencies_ms = sorted(lat * 1000 for lat, _ in outcomes)
    errors = sum(1 for _, status in outcomes if status != 200)
    return {
        "n_requests": n_requests, "concurrency": concurrency, "errors": errors,
        "wall_seconds": round(wall, 4),
        "throughput_req_per_sec": round(n_requests / wall, 1),
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 3),
            "p50": round(_percentile(latencies_ms, 50), 3),
            "p95": round(_percentile(latencies_ms, 95), 3),
            "p99": round(_percentile(latencies_ms, 99), 3),
            "max": round(latencies_ms[-1], 3),
        },
        "note": "localhost loopback, single process, this machine only",
    }
