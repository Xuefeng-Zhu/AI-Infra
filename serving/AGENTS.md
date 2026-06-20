# inferserv — Agent guide

## OVERVIEW
Stdlib-only LLM inference gateway + load test + autoscaler simulator. The
gateway exposes an OpenAI-compatible /v1/chat/completions endpoint backed
by llama-cpp-python GGUFs, with auth, rate-limiting, structured logging,
Prometheus metrics, multi-model routing, and chaos injection.

## STACK
- Python 3.10 stdlib (no pip installs allowed)
- llama-cpp-python 0.3.30 (reuses the inferbench venv)
- ThreadingHTTPServer + ThreadPoolExecutor for HTTP + offload
- Hand-rolled Prometheus text exposition format
- SSE for streaming chat completions

## STRUCTURE
```
serve.py             Top-level CLI: start | stop | status | logs
gateway/
  app.py             ThreadingHTTPServer with chat / metrics / health / chaos handlers
  registry.py        ModelEntry dataclass + ModelRegistry (multi-model routing)
  backends.py        BackendPool of llama_cpp.Llama instances, one per GGUF
  auth.py            Bearer token check (INFERSERV_API_KEY env var, default "dev-key")
  ratelimit.py       Token-bucket per (client, model)
  chaos.py           Inject latency / errors / drops into the request path
  logging_mw.py      Append-only JSONL request log to results/requests.jsonl
  metrics.py         Counter / Gauge / Histogram primitives + render_prometheus()
loadtest/runner.py   Threaded users with exponential inter-arrival times
autoscaler/watcher.py  Polls /metrics every Ns; emits JSONL of decisions
site/dashboard.py    Aggregates loadtest + autoscale into a single HTML page
scripts/demo.sh      End-to-end demo
```

## KEY CONVENTIONS
1. **No pip installs** — everything is stdlib + llama-cpp-python from the inferbench venv.
2. **One model per backend** — registry maps model names to backend ids; each backend holds one Llama() loaded with one GGUF.
3. **Synchronous llama-cpp-python offloaded via ThreadPoolExecutor** — the HTTP handler submits `backend.complete()` to the pool, waits on the future.
4. **Hand-rolled Prometheus format** — Counter / Gauge / Histogram produce the standard text exposition. No prometheus-client dep.
5. **SSE streaming** — we collect the full response then chunk it as SSE; llama-cpp-python doesn't expose token-level streaming callbacks in 0.3.30.

## ANTI-PATTERNS
- Don't add FastAPI / uvicorn / prometheus-client — they require pip install which the system blocks.
- Don't actually spawn new replicas in the autoscaler — loading a GGUF takes 1-2s and we can't run more than one on 2 vCPU. Emit decisions only.
- Don't store model weights in the repo — `models/` is gitignored.
- Don't bypass the auth check — even internal /admin endpoints should be authenticated in real prod (they're not here, for demo simplicity, but documented).

## COMMANDS
| Command | Purpose |
|---|---|
| `python serve.py start` | Start gateway in background, wait for /health |
| `python serve.py stop` | Kill gateway |
| `python serve.py status` | Print /health + /admin/backends |
| `python serve.py logs` | Tail the last 50 lines of requests.jsonl |
| `bash scripts/demo.sh` | End-to-end demo: start → loadtest → autoscale → dashboard |
| `python -m loadtest.runner --users 4 --rate 1.0 --duration 30` | Standalone load test |
| `python -m autoscaler.watcher --interval 2 --duration 60` | Standalone autoscaler |
| `python site/dashboard.py` | Re-render dashboard from results/ |

## NOTES
- The default API key is `dev-key`. Override with `INFERSERV_API_KEY=***`.
- `models/` directory under `inferbench/` holds the GGUFs. If empty, the
  gateway starts with 0 backends; requests fail with 503.
- The chaos controller seeds deterministically so chaos experiments are
  reproducible.
- Histogram percentiles are *approximations* from bucket counts, not exact
  (Prometheus uses interpolation in the bucket where the percentile falls).
  Good enough for scaling decisions; not good enough for SLO measurement.