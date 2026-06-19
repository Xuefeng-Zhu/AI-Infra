# infersim — discrete-event simulator for LLM inference serving

A pure-stdlib Python simulator that models an LLM inference server as a discrete-event system. It runs a fixed workload through different scheduling policies and produces comparable throughput / latency metrics.

The goal is to **teach the core AI-infrastructure axes** by simulating them:

- **Continuous batching** (vLLM's insight) vs **naive batching**
- **FCFS** vs **SJF** admission policies
- **Paged KV cache** pressure under different batch sizes
- The prefill / decode cost split (compute-bound vs memory-bandwidth-bound)

## Quick start

```bash
# Run all scenarios × all policies + render the report (~30 seconds)
python run.py

# Open the report
xdg-open site/index.html     # Linux
open site/index.html         # macOS
```

## What you get

```
infersim/
  infersim/
    __init__.py
    gpu.py            — Gpu dataclass + KV cache bookkeeping + step costs
    request.py        — Request model + trace generators (Poisson, burst)
    event.py          — EventType + Event + heap helpers
    schedulers.py     — NaiveBatch, ContinuousFCFS, ContinuousSJF
    engine.py         — Discrete event loop (hybrid sync-decode)
    metrics.py        — Aggregate metrics from a SimResult
    run_policies.py   — Run multiple policies on the same workload
    scenarios.py      — Canned scenarios with realistic GPU configs
    report.py         — Single-file HTML report (inline SVG)
  tests/
    test_request.py
    test_kv_cache.py
    test_event_loop.py
    test_schedulers.py
    test_engine.py
  docs/PLAN.md
  results/             — per-scenario JSON outputs
  site/index.html      — rendered report (open in any browser)
  run.py               — top-level CLI
  README.md, AGENTS.md
```

## What it measures

For each (scenario, policy) pair:

| Metric | What it tells you |
|---|---|
| `throughput_tokens_per_sec` | GPU utilization — total output tokens divided by total wall-clock time |
| `throughput_requests_per_sec` | Job throughput — number of completed requests per second |
| `ttft_p50 / p99` | Time to first token. Dominated by **prefill** cost (compute-bound, scales with prompt_len) |
| `e2e_p50 / p99` | End-to-end latency. Dominated by **decode** cost (memory-bandwidth-bound, scales with decode_len) |
| `kv_used_peak / avg (%)` | KV cache pressure — how close to OOM, and whether you're memory-bound |
| `end_time` | Wall-clock seconds for the whole workload |

## The headline findings (default scenarios)

```
chat_low (50 chat requests, mixed prompts):
  naive            done=48/50   19.5 tok/s   e2e_p99=410s
  continuous_fcfs  done=50/50  405   tok/s   e2e_p99= 13s     ~22× speedup
  continuous_sjf   done=50/50  418   tok/s   e2e_p99=0.02s    ~22× speedup

code_completion (30 requests, 2-4K-token prompts):
  naive            done=23/30    0.1 tok/s   e2e_p99=14710s
  continuous_sjf   done=30/30   26.4 tok/s   e2e_p99=   0.02s  ~264× speedup
```

Naive batching regularly **leaves requests unfinished** because the batch never fills. Continuous batching keeps the GPU saturated every step.

## Concepts the simulator teaches

1. **Discrete-event simulation** — heap-of-events + time-ordered execution. Used in GPGPU-Sim, gem5, ns-3, and most performance simulators.
2. **Continuous batching** — don't wait for the longest request in a batch to finish; swap finished sequences in mid-batch. vLLM, TGI, SGLang all do this.
3. **Paged KV cache** — without paging, a single long-running request can fragment the cache and lock out new arrivals even when there's free memory. (We model the block-level allocation directly.)
4. **FCFS vs SJF** — does prioritizing short requests help tail latency? Spoiler: SJF helps median latency but can starve the longest request; vLLM uses FCFS by default for fairness.
5. **Cost model** — prefill is compute-bound (`flops ≈ 2 × params × prompt_len`); decode is memory-bandwidth-bound (`bytes_per_token ≈ weights_size`). This is *why* vLLM's architecture works — it maximizes decode sequences running in parallel to amortize the weight-read cost.

## Extending it

- **New policy**: implement `Scheduler.step(state) -> StepDecision` in `infersim/schedulers.py` and add to `make_policies()` in `run_policies.py`.
- **New scenario**: add a function to `infersim/scenarios.py` returning `{"name", "gpu", "requests"}`, register it in `ALL_SCENARIOS`.
- **New metric**: add a field to `collect_metrics()` in `infersim/metrics.py`.

## Constraints / non-features

- **No GPU, no model weights, no real inference.** Pure simulation.
- **No Python dependencies beyond the stdlib.** No numpy, no matplotlib.
- **No streaming output.** Latencies are reported at request completion.
- **Single-GPU only.** Multi-GPU tensor parallelism is out of scope (would need a different simulator).
- **Simplified cost model.** Prefill and decode times are linear in their dominant factors (FLOPs / bandwidth). Real GPUs have non-linear effects at batch boundaries, but the *ratios* between policies hold.

## License

MIT.