"""Autoscaler simulator.

In a real production stack, the autoscaler:
  1. Polls Prometheus metrics from the gateway (or from each replica)
  2. Decides whether to scale up or down based on rules
  3. Calls the orchestrator (K8s API, Nomad, etc.) to add/remove replicas
  4. The replicas are separate processes / pods running the gateway

Here we can't actually spawn new gateway processes cheaply (each loads a
~400 MB GGUF in 1-2s, and we're CPU-constrained). So this script is a
*simulator*: it polls the running gateway's metrics, applies the scaling
rules, and emits a decision log. It does NOT actually scale anything.

The output of `python -m autoscaler.watcher` is a JSONL file
(`results/autoscale.jsonl`) where each line is a (timestamp, decision,
metrics_snapshot) record. The dashboard renders this as a timeline chart.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path


GATEWAY_URL = "http://127.0.0.1:8080"
DEFAULT_OUT = "results/autoscale.jsonl"

# Rules
SCALE_UP_IF_P95_LATENCY_MS = 1500     # if p95 latency crosses this, scale up
SCALE_UP_IF_INFLIGHT = 4              # or if in-flight requests crosses this
SCALE_DOWN_IF_P95_LATENCY_MS = 300    # if p95 stays below this, scale down
SCALE_DOWN_IF_INFLIGHT = 1            # and in-flight below this
COOLDOWN_SECONDS = 10                 # wait at least this long between actions


@dataclass
class MetricsSnapshot:
    in_flight: float = 0.0
    requests_per_sec: float = 0.0       # computed from counters (delta over interval)
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0


@dataclass
class Decision:
    ts: float
    action: str                 # "scale_up" | "scale_down" | "no_change"
    reason: str
    metrics: MetricsSnapshot
    current_replicas: int
    target_replicas: int


def fetch_metrics() -> MetricsSnapshot:
    """Scrape /metrics from the gateway, parse out the numbers we care about."""
    snap = MetricsSnapshot()
    try:
        with urllib.request.urlopen(f"{GATEWAY_URL}/metrics", timeout=5) as resp:
            body = resp.read().decode("utf-8")
    except Exception:
        return snap

    # in_flight gauge
    snap.in_flight = _read_gauge(body, "inferserv_in_flight_requests")

    # latency histogram (quantile estimation: take the bucket counts and
    # approximate p50/p95/p99 as the bucket edge where cumulative count
    # crosses the percentile)
    snap.latency_p50_ms = _histogram_quantile(body, "inferserv_request_latency_ms", 0.50)
    snap.latency_p95_ms = _histogram_quantile(body, "inferserv_request_latency_ms", 0.95)
    snap.latency_p99_ms = _histogram_quantile(body, "inferserv_request_latency_ms", 0.99)
    return snap


def _read_gauge(body: str, name: str) -> float:
    val = 0.0
    for line in body.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith(name + " "):
            try:
                val = float(line.split()[-1])
            except ValueError:
                pass
    return val


def _histogram_quantile(body: str, name: str, q: float) -> float:
    """Approximate q-th percentile from cumulative bucket counts.

    Walks the histogram's `_bucket{le="X"}` lines for the (no-label) series,
    finds the first bucket where cumulative_count/total_count >= q, and
    returns the bucket upper bound as a conservative estimate.
    """
    buckets: list[tuple[float, int]] = []
    total = 0
    for line in body.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        # Only the no-label series for simplicity
        if not line.startswith(name + "_bucket{"):
            continue
        if 'model="' in line or 'stream="' in line:
            continue  # skip labeled series
        # parse le="X" and count
        try:
            parts = line.split()
            count = int(parts[-1])
            label_part = parts[0].split("{", 1)[1].rstrip("}")
            le_val = None
            for kv in label_part.split(","):
                if kv.startswith("le="):
                    v = kv[4:].strip('"')
                    le_val = float("inf") if v == "+Inf" else float(v)
                    break
            if le_val is not None:
                buckets.append((le_val, count))
        except Exception:
            continue
    if not buckets:
        return 0.0
    buckets.sort()
    total = buckets[-1][1]  # +Inf bucket holds the total
    if total == 0:
        return 0.0
    target = q * total
    for le, c in buckets:
        if c >= target:
            return le
    return buckets[-1][0]


def decide(snap: MetricsSnapshot, current_replicas: int) -> Decision:
    """Apply the scaling rules."""
    action = "no_change"
    reason = "within steady-state band"
    target = current_replicas

    if (snap.latency_p95_ms > SCALE_UP_IF_P95_LATENCY_MS
            or snap.in_flight > SCALE_UP_IF_INFLIGHT):
        action = "scale_up"
        reason = (f"latency_p95={snap.latency_p95_ms:.0f}ms > {SCALE_UP_IF_P95_LATENCY_MS}ms "
                  f"OR in_flight={snap.in_flight:.0f} > {SCALE_UP_IF_INFLIGHT}")
        target = current_replicas + 1
    elif (snap.latency_p95_ms < SCALE_DOWN_IF_P95_LATENCY_MS
            and snap.in_flight < SCALE_DOWN_IF_INFLIGHT
            and current_replicas > 1):
        action = "scale_down"
        reason = (f"latency_p95={snap.latency_p95_ms:.0f}ms < {SCALE_DOWN_IF_P95_LATENCY_MS}ms "
                  f"AND in_flight={snap.in_flight:.0f} < {SCALE_DOWN_IF_INFLIGHT}")
        target = current_replicas - 1
    return Decision(
        ts=time.time(),
        action=action,
        reason=reason,
        metrics=snap,
        current_replicas=current_replicas,
        target_replicas=target,
    )


def run(poll_interval: float, duration: float, out_path: str) -> int:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    open(out, "w").close()  # truncate
    current_replicas = 1
    last_action_ts = 0.0
    deadline = time.time() + duration
    decisions: list[Decision] = []
    while time.time() < deadline:
        snap = fetch_metrics()
        dec = decide(snap, current_replicas)
        # Apply cooldown
        if dec.action != "no_change" and (time.time() - last_action_ts) < COOLDOWN_SECONDS:
            dec.action = "no_change"
            dec.reason = "cooldown"
        if dec.action == "scale_up":
            current_replicas += 1
            last_action_ts = time.time()
        elif dec.action == "scale_down" and current_replicas > 1:
            current_replicas -= 1
            last_action_ts = time.time()
        decisions.append(dec)
        out.write_text("")  # noop; we append below
        with open(out, "a") as fh:
            fh.write(json.dumps(asdict(dec)) + "\n")
        print(f"[autoscale] t={dec.ts:.1f} {dec.action:12s} replicas={current_replicas} "
              f"in_flight={dec.metrics.in_flight:.0f} p95={dec.metrics.latency_p95_ms:.0f}ms")
        time.sleep(poll_interval)
    summary = {
        "n_decisions": len(decisions),
        "n_scale_up": sum(1 for d in decisions if d.action == "scale_up"),
        "n_scale_down": sum(1 for d in decisions if d.action == "scale_down"),
        "n_no_change": sum(1 for d in decisions if d.action == "no_change"),
        "final_replicas": current_replicas,
    }
    print(f"[autoscale] summary: {summary}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()
    return run(args.interval, args.duration, args.out)


if __name__ == "__main__":
    raise SystemExit(main())