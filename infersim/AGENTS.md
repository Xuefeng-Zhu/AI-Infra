# infersim — Agent guide

## OVERVIEW
Discrete-event simulator for LLM inference serving. Runs a fixed workload through multiple scheduling policies (NaiveBatch, ContinuousFCFS, ContinuousSJF) and reports throughput / latency / KV-cache metrics. Pure Python stdlib; no numpy, no matplotlib, no GPU. Open the rendered report at `site/index.html` after `python run.py`.

## STACK
- Python 3.10 stdlib only (heapq, dataclasses, json, statistics, unittest)
- Inline SVG for charts (no external assets)
- Single-file HTML report at `site/index.html`

## STRUCTURE
```
infersim/
  infersim/             package — one module per concern
    gpu.py              Gpu dataclass + KV cache + step cost helpers
    request.py          Request dataclass + trace generators (Poisson, burst)
    event.py            EventType (IntEnum), Event (dataclass), heap helpers
    schedulers.py       NaiveBatch, _ContinuousBase, ContinuousFCFS, ContinuousSJF
    engine.py           Discrete-event loop (hybrid: heap for arrivals+prefill, sync loop for decode)
    metrics.py          collect_metrics(SimResult) -> dict
    run_policies.py     run_policies() runs N policies on the same workload
    scenarios.py        4 canned scenarios (chat_low, chat_burst, code_completion, long_generation)
    report.py           Reads results/*.json, writes site/index.html
  tests/                unittest-based tests (no pytest)
  run.py                top-level CLI
  results/              per-scenario JSON outputs
  site/index.html       rendered report
```

## KEY CONVENTIONS
1. **Pure stdlib** — no numpy, no matplotlib, no external runtime deps. Charts are inline SVG.
2. **Deterministic from seed** — all randomness goes through `random.Random(seed)`. Same seed + same scenario = identical run.
3. **Hybrid event loop** — REQUEST_ARRIVAL and PREFILL_COMPLETE are real heap events; DECODE_STEP_COMPLETE is NOT an event (we run decode synchronously between heap events to avoid sentinel-event stacking).
4. **Engine is policy-agnostic** — the engine only knows about pending/running lists and KV budget. All policy decisions live in `schedulers.py`.
5. **Only prefilled requests participate in decode** — admitted-but-not-yet-prefilled requests don't count toward `n_active` for the per-step decode cost.

## ANTI-PATTERNS
- Don't add decode-step events to the heap — they stack infinitely due to FP noise in the "next step time" computation. Decode runs synchronously in the inner loop instead.
- Don't use `random.random()` directly — go through a local `random.Random(seed)`.
- Don't introduce numpy/matplotlib — keep this stdlib-only.
- Don't change `prefill_secs` or `decode_step_seconds` formulas without re-running the engine tests; small changes break the cost-ratio story.

## COMMANDS
| Command | Purpose |
|---|---|
| `python run.py` | Run all scenarios × all policies, render report (~30s) |
| `python -m unittest discover -s tests` | Run all tests |
| `python -m unittest tests.test_engine -v` | Run engine end-to-end tests |
| `xdg-open site/index.html` | View the report (Linux) |

## NOTES
- The NaiveBatch policy regularly leaves requests UNFINISHED at the end of the run — this is real, not a bug. Naive batching needs the batch to fill before it starts, and if the workload is too sparse, it never fills.
- The 264× speedup on code_completion is real: SJF prioritizes short decode jobs, so most requests finish in <50ms while long-prompt prefill is still in flight.
- The "e2e_p50=0.01s" numbers are not rounding errors — those are requests whose decode is so short (50 tokens at ~800 tok/s) that the entire decode completes in tens of milliseconds.

## KNOWN BUGS / CAVEATS
- `e2e_p50` for short workloads can be misleadingly tiny if most requests are very short. Look at p90/p99 for the real user-experience story.
- The cost model doesn't include the "ITL (inter-token latency) spike" effects real GPUs have when batch size grows. Real vLLM has ITL spikes at batch=8/16/32 depending on the model; we don't model that.