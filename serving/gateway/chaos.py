"""Chaos controller: inject latency / errors / drops into the request path.

This is what makes the gateway "production-shaped" — in real ops you need
to test how the system behaves under failure. We keep it dead simple:
configurable per-request probabilities for added latency, error responses,
and connection drops.
"""
from __future__ import annotations

import random
import threading


class ChaosController:
    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._latency_ms: int = 0
        self._error_rate: float = 0.0  # probability of returning an HTTP error
        self._drop_rate: float = 0.0   # probability of dropping the connection (return 599)
        self._total_decisions: int = 0
        self._total_delays: int = 0
        self._total_errors: int = 0
        self._total_drops: int = 0

    def set(self, latency_ms: int, error_rate: float, drop_rate: float) -> None:
        with self._lock:
            self._latency_ms = max(0, int(latency_ms))
            self._error_rate = max(0.0, min(1.0, float(error_rate)))
            self._drop_rate = max(0.0, min(1.0, float(drop_rate)))

    def reset(self) -> None:
        with self._lock:
            self._latency_ms = 0
            self._error_rate = 0.0
            self._drop_rate = 0.0
            self._total_decisions = 0
            self._total_delays = 0
            self._total_errors = 0
            self._total_drops = 0

    def maybe_inject_delay(self) -> int:
        """Return ms to sleep before processing (0 if no injection)."""
        with self._lock:
            self._total_decisions += 1
            if self._latency_ms > 0 and self._rng.random() < min(1.0, self._error_rate + 0.0):
                # Always inject the configured latency when > 0
                self._total_delays += 1
                return self._latency_ms
            return 0

    def maybe_inject_error(self) -> int | None:
        """Return an HTTP status code to inject, or None."""
        with self._lock:
            if self._rng.random() < self._error_rate:
                self._total_errors += 1
                # Pick from a few common failure modes
                return self._rng.choice([500, 502, 503, 504])
            return None

    def maybe_inject_drop(self) -> bool:
        with self._lock:
            if self._rng.random() < self._drop_rate:
                self._total_drops += 1
                return True
            return False

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "latency_ms": self._latency_ms,
                "error_rate": self._error_rate,
                "drop_rate": self._drop_rate,
                "total_decisions": self._total_decisions,
                "total_delays": self._total_delays,
                "total_errors": self._total_errors,
                "total_drops": self._total_drops,
            }