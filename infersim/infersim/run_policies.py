"""Replay / A/B harness: run multiple policies on the same scenario.

This is the 'same workload, different policies' comparison that AI-infra
engineers use to justify scheduler changes.
"""
from __future__ import annotations

from infersim.engine import run
from infersim.gpu import Gpu
from infersim.metrics import collect_metrics
from infersim.request import Request
from infersim.schedulers import (
    NaiveBatch, ContinuousFCFS, ContinuousSJF, _ContinuousBase,
)


def make_policies() -> list:
    return [
        NaiveBatch(max_batch_size=8),
        ContinuousFCFS(max_batch_size=8),
        ContinuousSJF(max_batch_size=8),
    ]


def run_policies(
    scenario_name: str,
    requests: list[Request],
    gpu: Gpu,
    seed: int,
    policies: list | None = None,
) -> dict:
    """Run each policy against the same workload and collect metrics."""
    if policies is None:
        policies = make_policies()
    out = {
        "scenario": scenario_name,
        "seed": seed,
        "n_requests": len(requests),
        "policies": [],
    }
    for sched in policies:
        result = run(sched, requests, gpu, scenario=scenario_name, seed=seed)
        m = collect_metrics(result)
        out["policies"].append(m)
    return out


def policy_by_name(name: str) -> object | None:
    return {
        "naive": NaiveBatch(max_batch_size=8),
        "continuous_fcfs": ContinuousFCFS(max_batch_size=8),
        "continuous_sjf": ContinuousSJF(max_batch_size=8),
    }.get(name)