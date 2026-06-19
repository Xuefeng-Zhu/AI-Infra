# infersim — discrete-event simulator for LLM inference serving

> **For implementer:** build task-by-task, stdlib-only (no numpy/matplotlib), inline SVG for charts, single HTML report. The full code blocks in this plan are copy-pasteable. Run tests after every task with `python -m unittest discover -s tests`.

**Goal:** A pure-Python discrete-event simulator that models an LLM inference server, runs a fixed workload under different scheduling policies, and emits comparable throughput/latency metrics + a single HTML report.

**Architecture:**
- **Discrete event loop** — sorted heap of future events (request arrivals, step completions)
- **Hardware model** — `Gpu` with `peak_compute_flops`, `peak_memory_bandwidth_bytes_per_sec`, `kv_cache_blocks`, `block_bytes`
- **Request model** — `{prompt_len, decode_len}` with TTFT and end-to-end targets
- **KV cache** — fixed-size blocks, paged; per-request block occupancy tracked
- **Schedulers** — pluggable strategies that pick which active requests to run each step
- **Metrics** — TTFT, end-to-end latency, throughput, KV utilization; recorded per-event for replay

**Tech stack:** Python 3.10 stdlib only (heapq, dataclasses, json, statistics, unittest). Inline SVG for charts. Single-file HTML report. No numpy, no matplotlib, no pytest (use unittest).

**Hardware reality target:** Run a workload of ~200 requests in <5 seconds on CPU. The simulator must be deterministic given a fixed RNG seed.

---

## File layout
```
infersim/
  infersim/
    __init__.py
    gpu.py        — Gpu dataclass + KV-cache bookkeeping
    request.py    — Request dataclass + trace generators
    event.py      — EventType enum + Event dataclass + heap helpers
    engine.py     — discrete event loop
    schedulers.py — NaiveBatch / ContinuousBatch / FCFS / SJF
    metrics.py    — per-run metric collection + summary stats
    run.py        — CLI entrypoint: load scenario, run policies, write JSON
    report.py     — generate site/index.html from JSON results
    scenarios.py  — canned scenarios (poisson + fixed seed)
  tests/
    test_request.py
    test_kv_cache.py
    test_event_loop.py
    test_schedulers.py
    test_metrics.py
    test_replay.py
  scenarios/      — JSON scenario files (generated)
  results/        — per-run JSON output
  site/index.html — rendered report
  README.md
  AGENTS.md
  run.py          — CLI: python run.py --scenario scenarios/X.json --policies naive,continuous --out results/Y.json
```

---

### Task 1: Project skeleton + dataclasses
**Files:** `infersim/request.py`, `infersim/__init__.py`, `tests/test_request.py`

Write `Request` dataclass: `id: str`, `arrival_time: float`, `prompt_len: int`, `decode_len: int`, `prefill_done_at: float = None`, `decode_started_at: float = None`, `decode_completed_at: float = None`, `tokens_generated: int = 0`, `kv_blocks_held: int = 0`. Helper: `Request.is_done()`. Test: `Request(id='r1', arrival_time=0, prompt_len=10, decode_len=20)` initializes with all defaults.

Verify: `python -m unittest tests.test_request`

---

### Task 2: Trace generators
**Files:** `infersim/request.py` (extend), `tests/test_request.py` (extend)

Add `generate_poisson_trace(n, rate_per_sec, prompt_lens, decode_lens, seed) -> list[Request]` that draws from a Poisson arrival process and uniform prompt/decode distributions. **All randomness MUST go through a single local `random.Random(seed)`** so runs are reproducible.

Verify: same seed produces identical trace.

---

### Task 3: KV cache + Gpu model
**Files:** `infersim/gpu.py`, `tests/test_kv_cache.py`

`Gpu` dataclass with `peak_compute_flops: float`, `peak_memory_bandwidth_bytes_per_sec: float`, `kv_cache_blocks: int`, `block_bytes: int`. Methods: `try_allocate(blocks: int) -> bool`, `release(blocks: int)`, `kv_used() -> int`, `kv_free() -> int`.

Cost model helpers (module-level functions, not methods): `prefill_seconds(gpu, prompt_len, model_dim)` and `decode_seconds(gpu, n_active_decode_seqs)` — prefill is compute-bound, decode is memory-bandwidth-bound. Both return float seconds.

Verify: allocating more than `kv_cache_blocks` fails (returns False); prefill_seconds scales with prompt_len; decode_seconds is constant per step regardless of n_seqs (memory-bound per-token).

---

### Task 4: Event types + heap
**Files:** `infersim/event.py`, `tests/test_event_loop.py`

`EventType` enum: `REQUEST_ARRIVAL`, `STEP_COMPLETE`. `Event` dataclass with `time: float`, `type: EventType`, `payload: dict`. Heap helpers: `push_event(heap, event)`, `pop_event(heap)`. Events ordered by `(time, type, payload["request_id"])`.

Verify: events popped in order; same-time events deterministic by `(type, request_id)`.

---

### Task 5: Step-cost helpers
**Files:** `infersim/engine.py` (start), `tests/test_event_loop.py` (extend)

Module-level `prefill_step_seconds(gpu, request)` returns `(compute_seconds, kv_blocks_needed)`. Module-level `decode_step_seconds(gpu, n_active_decode_seqs)` returns wall-clock seconds for one decode step (one new token per active seq). On a memory-bandwidth-bound GPU, this is roughly `model_weights_bytes / bandwidth / n_active_seqs` (since weights are read once per token per seq, but amortized across seqs).

Verify: decode time per token decreases as n_active grows (amortization), hits a floor when compute-bound.

---

### Task 6: NaiveBatch scheduler
**Files:** `infersim/schedulers.py`, `tests/test_schedulers.py`

`Scheduler` protocol: `select(pending: list[Request], running: list[Request], gpu: Gpu) -> list[Request]` — returns the requests to run this step.

`NaiveBatch(max_batch_size)`: only runs when `len(pending) + len(running) >= max_batch_size`; otherwise waits. When full, runs ALL of them through prefill + decode to completion before admitting new ones.

Verify: with 5 requests, max_batch=3, the first 3 start immediately and run to completion before the last 2 are admitted.

---

### Task 7: ContinuousBatch scheduler
**Files:** `infersim/schedulers.py` (extend), `tests/test_schedulers.py` (extend)

`ContinuousBatch(max_batch_size, kv_budget_blocks)`: every step, run all `running` requests (they advance one decode token). When a request finishes, release its KV blocks. If `pending` is non-empty and there's KV budget, promote one pending request through prefill (costs a full prefill step + uses KV blocks).

Verify: a finished request frees KV blocks; the freed budget lets a new request start even before the rest of the batch finishes.

---

### Task 8: FCFS + SJF schedulers on top of ContinuousBatch
**Files:** `infersim/schedulers.py` (extend), `tests/test_schedulers.py` (extend)

Wrap the continuous-batch logic with a request-pick policy: `FCFSPolicy` picks oldest pending; `SJFPolicy` picks shortest-decode pending. Both share the same "run all running, swap finished" core.

Verify: SJF picks shortest-decode among pending when admitted; FCFS picks oldest-arrival.

---

### Task 9: Engine — discrete event loop
**Files:** `infersim/engine.py`, `tests/test_event_loop.py` (extend)

`run(scheduler, requests, gpu, scenario_name, seed) -> SimResult`. Pre-load all REQUEST_ARRIVAL events. Loop: pop earliest event; for arrivals, push into `pending` and try to schedule; for STEP_COMPLETE, advance decode counters, free finished requests, schedule again. Emit SimResult dataclass with `requests` (each with TTFT, end-to-end latency), `events` (timeline for replay), `kv_used_timeline`.

Verify: end-to-end run with 50 requests on a ContinuousBatch scheduler finishes and reports non-zero throughput.

---

### Task 10: Metrics collection
**Files:** `infersim/metrics.py`, `tests/test_metrics.py`

`collect_metrics(sim_result) -> dict` computes: `throughput_tokens_per_sec`, `throughput_requests_per_sec`, `ttft_p50/p90/p99`, `e2e_p50/p90/p99`, `kv_cache_peak_pct`, `kv_cache_avg_pct`.

Verify: percentiles stable across reruns; throughput > 0 on a non-trivial run.

---

### Task 11: Replay / A/B comparison
**Files:** `infersim/run.py`, `tests/test_replay.py`

`run_policies(scenario, policies, gpu) -> dict[policy_name -> metrics_dict]` — same scenario, multiple policies. Returns JSON-serializable dict.

Verify: identical scenario fed to two policies produces comparable metrics; same seed + same scenario = reproducible.

---

### Task 12: Scenarios
**Files:** `infersim/scenarios.py`

Two canned scenarios, written to `scenarios/` as JSON:
- `chat_low.json` — 50 requests, rate=5/sec, prompt 100-500 tokens, decode 50-300 tokens. 7B-model-equivalent GPU config.
- `chat_burst.json` — 200 requests, base rate=2/sec with one 50-request burst at t=2s. Tests how policies handle spikes.
- `code_completion.json` — 30 requests, very long prompts (2000-4000 tokens), short decode (50-150 tokens). Heavy on prefill, light on decode.

Verify: scenarios load and the workload generator produces the expected number of requests from JSON.

---

### Task 13: HTML report
**Files:** `infersim/report.py`

Reads `results/*.json`, renders `site/index.html` (single file, inline SVG). Two charts per scenario: (a) TTFT p50/p99 by policy (bar chart), (b) throughput by policy (bar chart). Plus a table with all metrics. Same dark-theme aesthetic as `inferbench`.

Verify: HTML opens, SVG renders, policy names match scenario results.

---

### Task 14: README + AGENTS.md
**Files:** `README.md`, `AGENTS.md`

README: what it is, how to run, the concepts it teaches (PagedAttention, continuous batching, FCFS vs SJF), the metrics it surfaces. AGENTS.md: conventions, commands, anti-patterns.

Verify: open README in editor; quickstart is runnable end-to-end.

---

### Task 15: End-to-end smoke + finalize
**Files:** `run.py` (top-level)

Add a top-level `run.py` that runs all 3 scenarios × all 4 policies (naive, continuous, continuous+fcfs, continuous+sjf), writes results, renders the report. Final run + verify the HTML report opens and contains real numbers.

Verify: `python run.py` produces `results/*.json` + `site/index.html`; spot-check a scenario result.

---

## Concepts this project teaches
1. **Discrete-event simulation** — the technique that GPGPU-sim, gem5, ns-3, and most performance simulators use.
2. **Continuous batching** — the vLLM insight: don't wait for the longest request in a batch; swap finished sequences in mid-batch. Throughput multiplier of 10×+ vs naive batching on memory-bandwidth-bound decode.
3. **Paged KV cache** — without paging, a single long-running request can fragment the cache and lock out new arrivals even when there's free memory. Paging fixes this.
4. **FCFS vs SJF** — does prioritizing short requests help tail latency? Spoiler: helps p99 latency but can starve long requests; vLLM uses FCFS by default for fairness.
5. **Cost model** — prefill is compute-bound (scales with prompt_len × hidden_size), decode is memory-bandwidth-bound (each token reads all weights once). This is *why* vLLM's architecture works: it maximizes the number of decode sequences running in parallel to amortize the weight-read cost.

## Anti-patterns to avoid
- Don't import numpy or matplotlib — keep stdlib-only.
- Don't use `random.random()` directly in any generator — always go through a local `Random(seed)` so runs are reproducible.
- Don't mix policy logic into the engine — the engine is policy-agnostic, it just calls `scheduler.select()`.
- Don't conflate "batch size" with "KV budget" — they're separate constraints (compute vs memory).