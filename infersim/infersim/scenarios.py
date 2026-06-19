"""Canned scenarios. Each generates a (gpu, requests) pair."""
from __future__ import annotations

import json
from pathlib import Path

from infersim.gpu import Gpu
from infersim.request import generate_poisson_trace, generate_burst_trace


# ---------------------------------------------------------------------------
# GPU presets (rough mappings to real hardware)
# ---------------------------------------------------------------------------

def gpu_7b_a100() -> Gpu:
    """A100 40GB serving a 7B FP16 model. 1.5 TB/s memory bandwidth."""
    return Gpu(
        name="a100-40gb-7b",
        peak_compute_flops=3.12e14,
        peak_memory_bandwidth_bytes_per_sec=1.5e12,
        kv_cache_blocks=4096,
        block_bytes=4096,
        model_dim=4096,
        model_weights_bytes=14 * 1024**3,
    )


def gpu_13b_a100_80gb() -> Gpu:
    """A100 80GB serving a 13B FP16 model."""
    return Gpu(
        name="a100-80gb-13b",
        peak_compute_flops=3.12e14,
        peak_memory_bandwidth_bytes_per_sec=2.0e12,
        kv_cache_blocks=8192,
        block_bytes=4096,
        model_dim=5120,
        model_weights_bytes=26 * 1024**3,
    )


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def scenario_chat_low(seed: int = 42) -> dict:
    """50 chat requests, modest prompts and decode lengths."""
    gpu = gpu_7b_a100()
    reqs = generate_poisson_trace(
        n=50, rate_per_sec=5.0,
        prompt_lens=(100, 500), decode_lens=(50, 300),
        seed=seed,
    )
    return {"name": "chat_low", "gpu": gpu, "requests": reqs}


def scenario_chat_burst(seed: int = 42) -> dict:
    """200 chat requests with a 50-request burst at t=2s."""
    gpu = gpu_7b_a100()
    reqs = generate_burst_trace(
        n_base=150, base_rate_per_sec=10.0,
        burst_at=2.0, burst_size=50,
        prompt_lens=(100, 500), decode_lens=(50, 300),
        seed=seed,
    )
    return {"name": "chat_burst", "gpu": gpu, "requests": reqs}


def scenario_code_completion(seed: int = 42) -> dict:
    """30 requests, very long prompts (heavy prefill), short decode."""
    gpu = gpu_7b_a100()
    reqs = generate_poisson_trace(
        n=30, rate_per_sec=2.0,
        prompt_lens=(2000, 4000), decode_lens=(50, 150),
        seed=seed,
    )
    return {"name": "code_completion", "gpu": gpu, "requests": reqs}


def scenario_long_generation(seed: int = 42) -> dict:
    """20 requests, each generating a long response (tests decode scaling)."""
    gpu = gpu_7b_a100()
    reqs = generate_poisson_trace(
        n=20, rate_per_sec=2.0,
        prompt_lens=(100, 300), decode_lens=(1000, 3000),
        seed=seed,
    )
    return {"name": "long_generation", "gpu": gpu, "requests": reqs}


ALL_SCENARIOS = [
    scenario_chat_low,
    scenario_chat_burst,
    scenario_code_completion,
    scenario_long_generation,
]