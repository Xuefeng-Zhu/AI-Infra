"""Request model and trace generators."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class Request:
    """A single inference request moving through the simulator.

    Lifecycle states (tracked by these timestamps):
      - arrival:        arrival_time is set
      - prefill_done:   prefill_done_at is set (request is in 'running' state)
      - decode_running: decode_started_at is set
      - decode_done:    decode_completed_at is set
    """
    id: str
    arrival_time: float
    prompt_len: int
    decode_len: int
    prefill_done_at: float | None = None
    decode_started_at: float | None = None
    decode_completed_at: float | None = None
    tokens_generated: int = 0
    kv_blocks_held: int = 0

    def is_done(self) -> bool:
        return self.decode_completed_at is not None

    def is_prefilled(self) -> bool:
        return self.prefill_done_at is not None

    @property
    def ttft(self) -> float | None:
        """Time-to-first-token = prefill_done - arrival."""
        if self.prefill_done_at is None:
            return None
        return self.prefill_done_at - self.arrival_time

    @property
    def end_to_end(self) -> float | None:
        if self.decode_completed_at is None:
            return None
        return self.decode_completed_at - self.arrival_time


def generate_poisson_trace(
    n: int,
    rate_per_sec: float,
    prompt_lens: tuple[int, int],
    decode_lens: tuple[int, int],
    seed: int,
    prefix: str = "r",
) -> list[Request]:
    """Generate `n` requests with exponential inter-arrival times.

    Arrival times are sorted. Prompt/decode lengths are sampled uniformly
    within the inclusive ranges. All randomness comes from a single local
    `random.Random(seed)` so runs are deterministic.
    """
    rng = random.Random(seed)
    arrivals: list[float] = []
    t = 0.0
    for _ in range(n):
        t += rng.expovariate(rate_per_sec)
        arrivals.append(t)
    requests = []
    for i, a in enumerate(arrivals):
        pl = rng.randint(prompt_lens[0], prompt_lens[1])
        dl = rng.randint(decode_lens[0], decode_lens[1])
        requests.append(Request(
            id=f"{prefix}{i:04d}",
            arrival_time=a,
            prompt_len=pl,
            decode_len=dl,
        ))
    return requests


def generate_burst_trace(
    n_base: int,
    base_rate_per_sec: float,
    burst_at: float,
    burst_size: int,
    prompt_lens: tuple[int, int],
    decode_lens: tuple[int, int],
    seed: int,
) -> list[Request]:
    """`n_base` Poisson arrivals + a `burst_size` spike at `burst_at`."""
    rng = random.Random(seed)
    arrivals: list[float] = []
    t = 0.0
    for _ in range(n_base):
        t += rng.expovariate(base_rate_per_sec)
        if t >= burst_at:
            break
        arrivals.append(t)
    # Add burst (all at burst_at, micro-jittered to keep heap deterministic)
    for i in range(burst_size):
        arrivals.append(burst_at + i * 1e-6)
    arrivals.sort()
    requests = []
    for i, a in enumerate(arrivals):
        pl = rng.randint(prompt_lens[0], prompt_lens[1])
        dl = rng.randint(decode_lens[0], decode_lens[1])
        requests.append(Request(id=f"b{i:04d}", arrival_time=a, prompt_len=pl, decode_len=dl))
    return requests