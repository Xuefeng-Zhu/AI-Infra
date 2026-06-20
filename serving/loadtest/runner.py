"""Stdlib load test for the inferserv gateway.

Spawns N concurrent "users" that each send requests with inter-arrival
times drawn from an exponential distribution (Poisson process). Workload
mix: chat / code / long-generation prompts.

Usage:
  python -m loadtest.runner [--users N] [--rate R] [--duration S] [--scenario S]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path


GATEWAY_URL = "http://127.0.0.1:8080"
API_KEY = "dev-key"

SCENARIOS = {
    # (prompt_template, max_tokens, weight)
    "chat": ("What is the capital of {country}? Answer in one short sentence.", 32, 5),
    "code": ("Write a Python function named `solve_{name}` that returns the {n}th Fibonacci number.", 128, 2),
    "long": ("Explain in 3-4 sentences why {topic} matters in modern software engineering.", 96, 1),
}

COUNTRIES = ["France", "Japan", "Brazil", "Egypt", "Norway", "Vietnam", "Peru", "Kenya"]
FIB_NAMES = [("fib", 10), ("prime", 7), ("triangular", 8), ("lucas", 12)]
TOPICS = ["observability", "graceful degradation", "idempotency",
          "eventual consistency", "load shedding", "backpressure"]


@dataclass
class Sample:
    ts_start: float
    ts_end: float = 0.0
    status: int = 0
    n_tokens: int = 0
    error: str | None = None
    scenario: str = ""

    @property
    def latency_ms(self) -> float:
        return (self.ts_end - self.ts_start) * 1000


@dataclass
class RunResult:
    started_at: float
    finished_at: float
    target_users: int
    target_rate: float
    duration_seconds: float
    samples: list[Sample] = field(default_factory=list)


def _build_request_body(scenario: str, rng: random.Random) -> dict:
    tpl, max_tokens, _ = SCENARIOS[scenario]
    if scenario == "chat":
        prompt = tpl.format(country=rng.choice(COUNTRIES))
    elif scenario == "code":
        name, n = rng.choice(FIB_NAMES)
        prompt = tpl.format(name=name, n=n)
    else:
        prompt = tpl.format(topic=rng.choice(TOPICS))
    return {
        "model": "qwen-0.5b-q4_k_m",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False,
    }


def _pick_scenario(rng: random.Random) -> str:
    weights = [v[2] for v in SCENARIOS.values()]
    return rng.choices(list(SCENARIOS.keys()), weights=weights, k=1)[0]


def _user_loop(user_id: int, target_rate: float, duration: float, results: list,
               ready_evt: threading.Event, stop_evt: threading.Event) -> None:
    rng = random.Random(user_id * 1009 + 1)
    session_rate = target_rate / max(1, target_rate)  # if multiple users, each takes a share
    ready_evt.wait()
    deadline = time.time() + duration
    while not stop_evt.is_set() and time.time() < deadline:
        body = _build_request_body(_pick_scenario(rng), rng)
        sample = Sample(ts_start=time.time(), scenario="unknown")
        try:
            req = urllib.request.Request(
                f"{GATEWAY_URL}/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {API_KEY}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                sample.status = resp.status
                sample.scenario = body["messages"][0]["content"][:20]
                sample.n_tokens = data.get("usage", {}).get("completion_tokens", 0)
        except urllib.error.HTTPError as e:
            sample.status = e.code
            try:
                err_body = json.loads(e.read())
                sample.error = err_body.get("error", str(e))
            except Exception:
                sample.error = str(e)
        except Exception as e:
            sample.status = 0
            sample.error = str(e)
        finally:
            sample.ts_end = time.time()
            results.append(sample)
        # Sleep until next request
        delay = rng.expovariate(session_rate)
        # Sleep in small slices so stop_evt is responsive
        slept = 0.0
        while slept < delay and not stop_evt.is_set() and time.time() < deadline:
            time.sleep(min(0.1, delay - slept))
            slept += 0.1


def run_loadtest(users: int, rate: float, duration: float, seed: int = 42) -> RunResult:
    results: list[Sample] = []
    ready_evt = threading.Event()
    stop_evt = threading.Event()
    threads = []
    started_at = time.time()
    for i in range(users):
        t = threading.Thread(target=_user_loop,
                             args=(i, rate, duration, results, ready_evt, stop_evt),
                             daemon=True, name=f"user-{i}")
        t.start()
        threads.append(t)
    ready_evt.set()  # release all threads simultaneously
    # Wait for duration
    time.sleep(duration + 1.0)
    stop_evt.set()
    for t in threads:
        t.join(timeout=5)
    finished_at = time.time()
    return RunResult(started_at=started_at, finished_at=finished_at,
                     target_users=users, target_rate=rate, duration_seconds=duration,
                     samples=results)


def summarize(result: RunResult) -> dict:
    samples = result.samples
    if not samples:
        return {"error": "no samples"}
    latencies = sorted(s.latency_ms for s in samples if s.status and s.status < 500)
    errors = [s for s in samples if not s.status or s.status >= 400]
    successes = [s for s in samples if 200 <= s.status < 400]
    total_tokens = sum(s.n_tokens for s in successes)
    wall = max(result.finished_at - result.started_at, 1.0)

    def pct(vs, p):
        if not vs:
            return 0.0
        idx = max(0, min(len(vs) - 1, int(round(p * (len(vs) - 1)))))
        return vs[idx]

    return {
        "n_samples": len(samples),
        "n_success": len(successes),
        "n_errors": len(errors),
        "error_rate": round(len(errors) / len(samples), 4),
        "wall_seconds": round(wall, 2),
        "throughput_rps": round(len(successes) / wall, 3),
        "throughput_tokens_per_sec": round(total_tokens / wall, 1),
        "latency_ms_p50": round(pct(latencies, 0.5), 1),
        "latency_ms_p90": round(pct(latencies, 0.9), 1),
        "latency_ms_p99": round(pct(latencies, 0.99), 1),
        "latency_ms_max": round(max(latencies, default=0), 1),
        "errors_by_status": {
            str(s): sum(1 for e in errors if e.status == s)
            for s in sorted({e.status for e in errors}, key=lambda x: (x == 0, x))
        },
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=4)
    p.add_argument("--rate", type=float, default=1.0, help="requests/sec per user")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/loadtest.json")
    args = p.parse_args()

    print(f"[loadtest] users={args.users} rate/user={args.rate}/s duration={args.duration}s")
    result = run_loadtest(args.users, args.rate, args.duration, args.seed)
    summary = summarize(result)
    print(json.dumps(summary, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # Save full samples for the dashboard
    payload = {
        "summary": summary,
        "config": {"users": args.users, "rate": args.rate, "duration": args.duration, "seed": args.seed},
        "samples": [asdict(s) for s in result.samples],
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"[loadtest] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())