"""Hand-rolled Prometheus text-format metrics.

We support exactly the metric types we use:
  - Counter: monotonically increasing
  - Gauge:   up/down
  - Histogram: bucketed observations with sum + count

Why hand-rolled? Same answer as everything else in this project: no pip
install. The Prometheus text exposition format is small and well-specified;
this is ~150 lines.
"""
from __future__ import annotations

import bisect
import threading
from collections import defaultdict
from typing import Iterable


# ---------------------------------------------------------------------------
# Counter / Gauge / Histogram primitives
# ---------------------------------------------------------------------------

class Counter:
    def __init__(self, name: str, help_: str, labelnames: tuple[str, ...] = ()):
        self.name = name
        self.help = help_
        self.labelnames = labelnames
        self._values: dict[tuple[str, ...], float] = defaultdict(float)
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0, labels: dict[str, str] | None = None) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] += amount

    def render(self) -> Iterable[str]:
        yield f"# HELP {self.name} {self.help}"
        yield f"# TYPE {self.name} counter"
        with self._lock:
            items = sorted(self._values.items())
        for key, val in items:
            yield self._format(key, val)

    def _key(self, labels: dict | None) -> tuple[str, ...]:
        if not self.labelnames:
            return ()
        if labels is None:
            return ("",) * len(self.labelnames)
        return tuple(labels.get(n, "") for n in self.labelnames)

    def _format(self, key: tuple[str, ...], val: float) -> str:
        if not self.labelnames:
            return f"{self.name} {val}"
        parts = ",".join(f'{n}="{v}"' for n, v in zip(self.labelnames, key) if v)
        return f"{self.name}{{{parts}}} {val}"


class Gauge:
    def __init__(self, name: str, help_: str, labelnames: tuple[str, ...] = ()):
        self.name = name
        self.help = help_
        self.labelnames = labelnames
        self._values: dict[tuple[str, ...], float] = defaultdict(float)
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0, labels: dict[str, str] | None = None) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] += amount

    def dec(self, amount: float = 1.0, labels: dict[str, str] | None = None) -> None:
        self.inc(-amount, labels)

    def set(self, val: float, labels: dict[str, str] | None = None) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = val

    def render(self) -> Iterable[str]:
        yield f"# HELP {self.name} {self.help}"
        yield f"# TYPE {self.name} gauge"
        with self._lock:
            items = sorted(self._values.items())
        for key, val in items:
            yield self._format(key, val)

    def _key(self, labels: dict | None) -> tuple[str, ...]:
        if not self.labelnames:
            return ()
        return tuple((labels or {}).get(n, "") for n in self.labelnames)

    def _format(self, key: tuple[str, ...], val: float) -> str:
        if not self.labelnames:
            return f"{self.name} {val}"
        parts = ",".join(f'{n}="{v}"' for n, v in zip(self.labelnames, key) if v)
        return f"{self.name}{{{parts}}} {val}"


class Histogram:
    DEFAULT_BUCKETS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000)

    def __init__(self, name: str, help_: str, labelnames: tuple[str, ...] = (),
                 buckets: tuple[float, ...] = DEFAULT_BUCKETS):
        self.name = name
        self.help = help_
        self.labelnames = labelnames
        self.buckets = tuple(sorted(buckets))
        self._counts: dict[tuple[str, ...], dict[float, int]] = defaultdict(
            lambda: {b: 0 for b in self.buckets}
        )
        self._sums: dict[tuple[str, ...], float] = defaultdict(float)
        self._totals: dict[tuple[str, ...], int] = defaultdict(int)
        self._lock = threading.Lock()

    def observe(self, value: float, labels: dict[str, str] | None = None) -> None:
        key = self._key(labels)
        with self._lock:
            self._totals[key] += 1
            self._sums[key] += value
            for b in self.buckets:
                if value <= b:
                    self._counts[key][b] += 1

    def render(self) -> Iterable[str]:
        yield f"# HELP {self.name} {self.help}"
        yield f"# TYPE {self.name} histogram"
        with self._lock:
            keys = list(self._totals.keys())
        for key in keys:
            cumulative = 0
            for b in self.buckets:
                cumulative = self._counts[key][b]
                yield f'{self.name}_bucket{{le="{b}",{self._label_str(key)}}} {cumulative}'
            yield f'{self.name}_bucket{{le="+Inf",{self._label_str(key)}}} {self._totals[key]}'
            yield f'{self.name}_sum{{{self._label_str(key)}}} {self._sums[key]}'
            yield f'{self.name}_count{{{self._label_str(key)}}} {self._totals[key]}'

    def _key(self, labels: dict | None) -> tuple[str, ...]:
        if not self.labelnames:
            return ()
        return tuple((labels or {}).get(n, "") for n in self.labelnames)

    def _label_str(self, key: tuple[str, ...]) -> str:
        if not self.labelnames:
            return ""
        return ",".join(f'{n}="{v}"' for n, v in zip(self.labelnames, key) if v)


# ---------------------------------------------------------------------------
# Bundle of all our metrics
# ---------------------------------------------------------------------------

class Metrics:
    def __init__(self):
        self.requests_total = Counter(
            "inferserv_requests_total",
            "Total requests by endpoint and status.",
            labelnames=("endpoint", "status"),
        )
        self.request_latency_ms = Histogram(
            "inferserv_request_latency_ms",
            "End-to-end request latency in milliseconds.",
            labelnames=("model", "stream"),
        )
        self.tokens_generated = Histogram(
            "inferserv_tokens_generated",
            "Output tokens generated per request.",
            labelnames=("model",),
        )
        self.in_flight_requests = Gauge(
            "inferserv_in_flight_requests",
            "Currently in-flight chat completion requests.",
        )
        self.uptime_seconds = Gauge(
            "inferserv_uptime_seconds",
            "Gateway uptime in seconds.",
        )
        self._collectors: list = [
            self.requests_total, self.request_latency_ms,
            self.tokens_generated, self.in_flight_requests,
        ]

    def inc(self, metric_name: str, amount: float = 1.0,
            labels: dict[str, str] | None = None) -> None:
        c = getattr(self, metric_name, None)
        if c is None:
            return
        c.inc(amount, labels)

    def dec(self, metric_name: str, amount: float = 1.0,
            labels: dict[str, str] | None = None) -> None:
        c = getattr(self, metric_name, None)
        if c is None:
            return
        c.dec(amount, labels)

    def observe(self, metric_name: str, value: float,
                labels: dict[str, str] | None = None) -> None:
        h = getattr(self, metric_name, None)
        if h is None:
            return
        h.observe(value, labels)

    def set(self, metric_name: str, value: float,
            labels: dict[str, str] | None = None) -> None:
        c = getattr(self, metric_name, None)
        if c is None:
            return
        c.set(value, labels)

    def render_prometheus(self) -> str:
        lines: list[str] = []
        for c in self._collectors:
            lines.extend(c.render())
        return "\n".join(lines) + "\n"