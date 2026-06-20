"""Token-bucket rate limiter per (client_key, model_name) tuple.

In-process state. Real prod would use Redis or a shared rate-limit service
so limits survive restarts and are consistent across replicas.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict


class RateLimiter:
    def __init__(self, requests_per_minute: int = 120, burst: int = 20):
        self._rpm = requests_per_minute
        self._burst = burst
        # refill_rate: tokens added per second
        self._refill = requests_per_minute / 60.0
        self._buckets: dict[tuple[str, str], float] = defaultdict(lambda: float(burst))
        self._last_refill: dict[tuple[str, str], float] = defaultdict(time.time)
        self._lock = threading.Lock()

    def allow(self, client_key: str, model_name: str) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds). If allowed, consume 1 token."""
        key = (client_key, model_name)
        with self._lock:
            now = time.time()
            elapsed = now - self._last_refill[key]
            self._buckets[key] = min(self._burst,
                                     self._buckets[key] + elapsed * self._refill)
            self._last_refill[key] = now
            if self._buckets[key] >= 1.0:
                self._buckets[key] -= 1.0
                return True, 0.0
            # Compute retry_after: seconds until 1 token is available
            deficit = 1.0 - self._buckets[key]
            retry_after = deficit / self._refill
            return False, retry_after