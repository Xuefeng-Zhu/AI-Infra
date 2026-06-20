# inferserv — production-style serving stack

A stdlib-only LLM inference gateway with auth, rate-limiting, structured
logging, Prometheus metrics, multi-model routing, load testing, an
autoscaler simulator, and a single-file HTML dashboard.

Built to teach the *production-ops layer* around inference that
`inferbench` (quantization) and `infersim` (scheduling) don't cover.

## What's here

```
serving/
  serve.py                      top-level CLI: start | stop | status | logs
  scripts/demo.sh               end-to-end demo (gateway + loadtest + autoscale + dashboard)
  gateway/                      stdlib HTTP server + OpenAI-compatible API
    app.py                      FastAPI-less ThreadingHTTPServer; chat / metrics / health / chaos
    registry.py                 multi-model routing (model name -> backend id)
    backends.py                 llama-cpp-python backend pool (one Llama() per GGUF)
    auth.py                     Bearer-token API key check
    ratelimit.py                per-(client, model) token-bucket rate limiter
    chaos.py                    failure injection (latency / errors / drops)
    logging_mw.py               structured JSON-lines request log
    metrics.py                  hand-rolled Prometheus exposition format
  loadtest/                     stdlib load test (no Locust / k6 needed)
    runner.py                   threaded users with Poisson arrivals
  autoscaler/                   watches /metrics and emits scaling decisions
    watcher.py                  polls /metrics; emits JSONL of decisions
  site/                         rendered dashboard
    dashboard.py                aggregates loadtest + autoscale into a single HTML page
  results/                      requests.jsonl, loadtest.json, autoscale.jsonl
  README.md, AGENTS.md
```

## Why stdlib-only?

The system policy blocks `pip install` of FastAPI / uvicorn / prometheus-client
in this environment. So everything that would normally be a dependency is
hand-rolled:
- HTTP server: `http.server.ThreadingHTTPServer`
- Metrics: hand-rolled Prometheus text exposition (Counter / Gauge / Histogram)
- Async offload: `concurrent.futures.ThreadPoolExecutor` for the synchronous
  llama-cpp-python call
- Streaming: SSE over plain text

This actually teaches MORE — every layer is visible. You see the raw HTTP,
the raw Prometheus format, the raw thread pool — not abstractions.

## Quick start

```bash
# 1. One-time: copy the Q4 GGUF from tiny-rag (or any source) into the
#    models dir. (Already done if you followed the AI-infra setup.)
ls /home/azureuser/workspace/ai-infra/inferbench/models/

# 2. End-to-end demo (~90 seconds):
bash scripts/demo.sh

# 3. View the dashboard
xdg-open site/index.html
```

The demo:
1. Starts the gateway (waits for `/health` to return 200)
2. Prints health + backend status
3. Runs a 30-second load test (4 users × 1 req/s = ~120 requests)
4. Runs the autoscaler for 60 seconds (polls /metrics every 2s)
5. Renders the dashboard

## Endpoints

The gateway exposes:

| Path | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness + backends loaded + chaos state |
| `/metrics` | GET | Prometheus text exposition |
| `/v1/models` | GET | List registered models |
| `/v1/chat/completions` | POST | OpenAI-compatible chat completions (sync + SSE stream) |
| `/admin/backends` | GET | Per-backend load state |
| `/admin/chaos` | GET / POST | Toggle latency / errors / drops |

All API routes require `Authorization: Bearer dev-key` (or whatever
`INFERSERV_API_KEY` is set to in the environment).

## What it teaches (in production-serv terms)

1. **API design** — OpenAI-compatible surface means existing SDKs (`openai-python`,
   `langchain`, `litellm`) work against the gateway without modification.
2. **Auth + rate limit** — token-bucket per (client, model). Real prod would
   use Redis + per-tenant quotas.
3. **Structured logging** — every request gets a UUID, JSON line with timing,
   model, token count, status. Shipped to Loki / Elasticsearch in real prod.
4. **Prometheus metrics** — counters for requests/errors, histograms for
   latency and tokens, gauge for in-flight. The `/metrics` endpoint is
   scraped by Prometheus in real prod.
5. **Multi-model routing** — registry maps public model names to backend
   instances. A single Q4 GGUF here; in prod you'd have 3-7B, 13B, 70B
   variants and route by tier.
6. **Chaos engineering** — inject latency, errors, and dropped connections
   to verify the system degrades gracefully.
7. **Autoscaling** — poll metrics, apply rules (latency + in-flight
   thresholds), emit decisions. Real prod calls K8s HPA / Nomad / Fleet.

## Limitations (honest)

- **Single process.** The gateway and backends all run in one process.
  Real prod has separate pods, separate failure domains, separate
  network namespaces.
- **Autoscaler simulator.** We don't actually spawn new replicas —
  loading a 400 MB GGUF takes 1-2s and our 2-vCPU box can't run more
  than one. The simulator emits what decisions *would* be made.
- **Streaming is approximated.** llama-cpp-python doesn't expose a
  token-streaming callback in our build, so we collect the full response
  then send it as SSE chunks. The wire format is correct; the timing
  isn't.
- **No TLS.** Real prod terminates TLS at a load balancer (nginx,
  Envoy, AWS ALB).
- **No auth beyond a single shared key.** Real prod uses OAuth / OIDC
  with per-user scopes.
- **No request priority.** FCFS only. Real prod often has free/pro/enterprise
  tiers with preemptible free tier.

## License

MIT.