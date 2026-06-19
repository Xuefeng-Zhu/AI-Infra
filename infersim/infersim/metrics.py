"""Collect aggregate metrics from a SimResult."""
from __future__ import annotations

import statistics
from typing import Iterable

from infersim.engine import SimResult


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    # nearest-rank percentile
    idx = max(0, min(len(sorted_vals) - 1, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def collect_metrics(result: SimResult) -> dict:
    """Compute aggregate metrics from a SimResult."""
    done = result.done_requests()
    if not done:
        return {
            "policy": result.policy,
            "scenario": result.scenario,
            "seed": result.seed,
            "n_requests": len(result.requests),
            "n_done": 0,
            "throughput_tokens_per_sec": 0.0,
            "throughput_requests_per_sec": 0.0,
            "ttft_p50": 0.0, "ttft_p90": 0.0, "ttft_p99": 0.0,
            "e2e_p50": 0.0, "e2e_p90": 0.0, "e2e_p99": 0.0,
            "kv_used_peak_pct": 0.0,
            "kv_used_avg_pct": 0.0,
            "end_time": result.end_time,
        }
    ttfts = sorted(r.ttft for r in done if r.ttft is not None)
    e2es = sorted(r.end_to_end for r in done if r.end_to_end is not None)
    kv_pcts = [pct for _, pct in result.kv_timeline] if result.kv_timeline else [0.0]
    total_tokens = sum(r.decode_len for r in done)
    return {
        "policy": result.policy,
        "scenario": result.scenario,
        "seed": result.seed,
        "n_requests": len(result.requests),
        "n_done": len(done),
        "throughput_tokens_per_sec": round(total_tokens / result.end_time, 2) if result.end_time else 0.0,
        "throughput_requests_per_sec": round(len(done) / result.end_time, 2) if result.end_time else 0.0,
        "ttft_p50": round(_percentile(ttfts, 0.5), 4),
        "ttft_p90": round(_percentile(ttfts, 0.9), 4),
        "ttft_p99": round(_percentile(ttfts, 0.99), 4),
        "e2e_p50": round(_percentile(e2es, 0.5), 4),
        "e2e_p90": round(_percentile(e2es, 0.9), 4),
        "e2e_p99": round(_percentile(e2es, 0.99), 4),
        "kv_used_peak_pct": round(max(kv_pcts), 4),
        "kv_used_avg_pct": round(sum(kv_pcts) / len(kv_pcts), 4),
        "end_time": round(result.end_time, 4),
    }