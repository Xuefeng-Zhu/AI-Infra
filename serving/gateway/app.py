"""
gateway.app — stdlib HTTP gateway in front of one or more llama-cpp-python backends.

Why stdlib? Real FastAPI/uvicorn/prometheus-client requires a pip install
that the system policy blocks. So we hand-roll the HTTP layer with
http.server.ThreadingHTTPServer + a thread pool that offloads the
synchronous llama-cpp-python inference call.

This is roughly 400 lines instead of the 60-line FastAPI version, but
every layer is visible — which is the point of an AI-infra learning project.

Endpoints exposed:
  POST /v1/chat/completions     OpenAI-compatible; supports "stream": true (SSE)
  GET  /v1/models               List loaded models (registry)
  GET  /health                  Liveness + model load status
  GET  /metrics                 Prometheus text exposition
  GET  /admin/backends          Internal: list backends + their state
  POST /admin/chaos             Internal: toggle latency / error / drop injection
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Allow importing from sibling modules when run as `python serve.py`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gateway.auth import check_api_key  # noqa: E402
from gateway.backends import BackendPool  # noqa: E402
from gateway.chaos import ChaosController  # noqa: E402
from gateway.logging_mw import RequestLog  # noqa: E402
from gateway.metrics import Metrics  # noqa: E402
from gateway.ratelimit import RateLimiter  # noqa: E402
from gateway.registry import ModelRegistry  # noqa: E402

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080


# ---------------------------------------------------------------------------
# Global state — initialized in main(), passed to the handler at construction.
# ---------------------------------------------------------------------------

@dataclass
class GatewayState:
    backends: BackendPool
    registry: ModelRegistry
    metrics: Metrics
    ratelimit: RateLimiter
    chaos: ChaosController
    log: RequestLog
    started_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class GatewayHandler(BaseHTTPRequestHandler):
    server_version = "inferserv/0.1"

    # Per-request state injected by the server factory
    state: GatewayState = None  # type: ignore
    executor: ThreadPoolExecutor = None  # type: ignore

    # ---- low-level helpers -----------------------------------------------

    def _send_json(self, status: int, body: dict, extra_headers: dict | None = None) -> None:
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(payload)

    def _send_text(self, status: int, body: str, content_type: str = "text/plain") -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_sse_chunk(self, data: dict) -> None:
        # Server-Sent Events format: "data: <json>\n\n"
        line = f"data: {json.dumps(data)}\n\n".encode("utf-8")
        try:
            self.wfile.write(line)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            raise

    def _read_json_body(self) -> dict | None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length == 0:
            return {}
        try:
            raw = self.rfile.read(length)
            return json.loads(raw)
        except (ValueError, json.JSONDecodeError):
            return None

    # ---- log helper ------------------------------------------------------

    def _log_request(self, status: int, model: str | None, n_tokens: int,
                     latency_ms: float, error: str | None = None) -> None:
        self.state.log.record(
            request_id=self._request_id,
            method=self.command,
            path=self.path,
            status=status,
            model=model,
            n_tokens=n_tokens,
            latency_ms=latency_ms,
            client=self.client_address[0],
            error=error,
        )

    # ---- routing ---------------------------------------------------------

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            return self._handle_health()
        if self.path == "/metrics":
            return self._handle_metrics()
        if self.path == "/v1/models":
            return self._handle_list_models()
        if self.path == "/admin/backends":
            return self._handle_admin_backends()
        if self.path == "/admin/chaos":
            return self._handle_chaos_get()
        self._send_json(404, {"error": f"unknown path: {self.path}"})

    def do_POST(self):  # noqa: N802
        self._request_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        try:
            if self.path == "/v1/chat/completions":
                return self._handle_chat(t0)
            if self.path == "/admin/chaos":
                return self._handle_chaos_post()
            self._send_json(404, {"error": f"unknown path: {self.path}"})
        finally:
            pass

    # ---- endpoint implementations ---------------------------------------

    def _handle_health(self) -> None:
        health = {
            "status": "ok",
            "uptime_seconds": round(time.time() - self.state.started_at, 2),
            "backends_loaded": self.state.backends.loaded_count(),
            "models": self.state.registry.model_names(),
            "chaos": self.state.chaos.snapshot(),
        }
        self._send_json(200, health)

    def _handle_metrics(self) -> None:
        body = self.state.metrics.render_prometheus()
        self._send_text(200, body, content_type="text/plain; version=0.0.4")

    def _handle_list_models(self) -> None:
        self._send_json(200, {
            "object": "list",
            "data": [asdict(m) for m in self.state.registry.list_models()],
        })

    def _handle_admin_backends(self) -> None:
        self._send_json(200, {"backends": self.state.backends.status()})

    def _handle_chaos_get(self) -> None:
        self._send_json(200, self.state.chaos.snapshot())

    def _handle_chaos_post(self) -> None:
        body = self._read_json_body() or {}
        action = body.get("action")
        if action == "set":
            self.state.chaos.set(
                latency_ms=int(body.get("latency_ms", 0)),
                error_rate=float(body.get("error_rate", 0.0)),
                drop_rate=float(body.get("drop_rate", 0.0)),
            )
            self._send_json(200, {"ok": True, "chaos": self.state.chaos.snapshot()})
        elif action == "reset":
            self.state.chaos.reset()
            self._send_json(200, {"ok": True, "chaos": self.state.chaos.snapshot()})
        else:
            self._send_json(400, {"error": "action must be 'set' or 'reset'"})

    def _handle_chat(self, t0: float) -> None:
        # 1. Auth
        if not check_api_key(self.headers.get("Authorization")):
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": "401"})
            self._log_request(401, None, 0, (time.perf_counter() - t0) * 1000,
                              error="unauthorized")
            return self._send_json(401, {"error": "invalid or missing API key"})

        # 2. Parse body
        body = self._read_json_body()
        if body is None:
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": "400"})
            self._log_request(400, None, 0, (time.perf_counter() - t0) * 1000,
                              error="bad_json")
            return self._send_json(400, {"error": "invalid JSON body"})

        # 3. Validate
        model_name = body.get("model")
        messages = body.get("messages") or []
        if not model_name or not messages:
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": "400"})
            self._log_request(400, model_name, 0, (time.perf_counter() - t0) * 1000,
                              error="missing_field")
            return self._send_json(400, {"error": "model and messages are required"})

        # 4. Resolve model → backend
        entry = self.state.registry.resolve(model_name)
        if entry is None:
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": "404"})
            self._log_request(404, model_name, 0, (time.perf_counter() - t0) * 1000,
                              error="unknown_model")
            return self._send_json(404, {"error": f"unknown model: {model_name}"})
        backend = self.state.backends.get(entry.backend_id)
        if backend is None:
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": "503"})
            self._log_request(503, model_name, 0, (time.perf_counter() - t0) * 1000,
                              error="backend_unavailable")
            return self._send_json(503, {"error": f"backend {entry.backend_id} not loaded"})

        # 5. Rate limit (per API key + per model)
        client_key = self.headers.get("Authorization", "anon").split()[-1][:16]
        allowed, retry_after = self.state.ratelimit.allow(client_key, model_name)
        if not allowed:
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": "429"})
            self._log_request(429, model_name, 0, (time.perf_counter() - t0) * 1000,
                              error="rate_limited")
            return self._send_json(429, {"error": "rate limited", "retry_after_seconds": retry_after},
                                   extra_headers={"Retry-After": str(retry_after)})

        # 6. Chaos injection (latency / errors / drops)
        delay_ms = self.state.chaos.maybe_inject_delay()
        if delay_ms > 0:
            time.sleep(delay_ms / 1000)
        if self.state.chaos.maybe_inject_drop():
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": "599"})
            self._log_request(599, model_name, 0, (time.perf_counter() - t0) * 1000,
                              error="chaos_drop")
            return self._send_json(599, {"error": "chaos: request dropped"})
        injected_error = self.state.chaos.maybe_inject_error()
        if injected_error is not None:
            status = injected_error
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": str(status)})
            self._log_request(status, model_name, 0, (time.perf_counter() - t0) * 1000,
                              error=f"chaos_{status}")
            return self._send_json(status, {"error": f"chaos: injected {status}"})

        # 7. Dispatch (sync or streaming)
        max_tokens = int(body.get("max_tokens", entry.default_max_tokens))
        temperature = float(body.get("temperature", 0.7))
        stream = bool(body.get("stream", False))

        if stream:
            return self._handle_chat_stream(backend, entry, model_name, messages,
                                            max_tokens, temperature, t0)
        return self._handle_chat_sync(backend, entry, model_name, messages,
                                      max_tokens, temperature, t0)

    def _handle_chat_sync(self, backend, entry, model_name: str, messages: list,
                          max_tokens: int, temperature: float, t0: float) -> None:
        self.state.metrics.inc("in_flight_requests")
        try:
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            # Submit to thread pool (offload the blocking llama-cpp-python call)
            future: Future = self.executor.submit(
                backend.complete, messages, max_tokens, temperature
            )
            result = future.result()
            n_tokens = result.get("n_tokens", 0)
            latency_ms = (time.perf_counter() - t0) * 1000
            self.state.metrics.observe("request_latency_ms", latency_ms,
                                       labels={"model": model_name, "stream": "false"})
            self.state.metrics.observe("tokens_generated", n_tokens,
                                       labels={"model": model_name})
            self.state.metrics.inc("requests_total",
                                   labels={"endpoint": "chat", "status": "200"})
            self._log_request(200, model_name, n_tokens, latency_ms)
            self._send_json(200, {
                "id": completion_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": result["text"]},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": result.get("n_prompt_tokens", 0),
                    "completion_tokens": n_tokens,
                    "total_tokens": result.get("n_prompt_tokens", 0) + n_tokens,
                },
                "backend": entry.backend_id,
                "request_id": self._request_id,
            })
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000
            self.state.metrics.inc("requests_total", labels={"endpoint": "chat", "status": "500"})
            self._log_request(500, model_name, 0, latency_ms, error=str(e))
            self._send_json(500, {"error": "inference failed", "detail": str(e),
                                  "request_id": self._request_id})
        finally:
            self.state.metrics.dec("in_flight_requests")

    def _handle_chat_stream(self, backend, entry, model_name, messages,
                            max_tokens, temperature, t0) -> None:
        # SSE response
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        self.state.metrics.inc("in_flight_requests")
        n_tokens = 0
        try:
            # We collect the full response from the pool, then stream it as
            # SSE chunks (one per token). True token-by-token streaming would
            # require a deeper llama-cpp-python integration; this approximation
            # still exercises the SSE wire format.
            future: Future = self.executor.submit(
                backend.complete, messages, max_tokens, temperature
            )
            result = future.result()
            text = result.get("text", "")
            tokens = result.get("tokens", text.split())  # rough approximation
            n_tokens = len(tokens)

            # Role chunk
            self._send_sse_chunk({
                "id": completion_id, "object": "chat.completion.chunk",
                "created": int(time.time()), "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            })
            # Content chunks
            for tok in tokens:
                self._send_sse_chunk({
                    "id": completion_id, "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": tok + " "}, "finish_reason": None}],
                })
            # Stop chunk
            self._send_sse_chunk({
                "id": completion_id, "object": "chat.completion.chunk",
                "created": int(time.time()), "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            })
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            latency_ms = (time.perf_counter() - t0) * 1000
            self.state.metrics.observe("request_latency_ms", latency_ms,
                                       labels={"model": model_name, "stream": "true"})
            self.state.metrics.observe("tokens_generated", n_tokens,
                                       labels={"model": model_name})
            self.state.metrics.inc("requests_total",
                                   labels={"endpoint": "chat", "status": "200"})
            self._log_request(200, model_name, n_tokens, latency_ms)
        except (BrokenPipeError, ConnectionResetError):
            latency_ms = (time.perf_counter() - t0) * 1000
            self._log_request(200, model_name, n_tokens, latency_ms,
                              error="client_disconnected")
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000
            self._send_sse_chunk({"error": str(e)})
            self.state.metrics.inc("requests_total",
                                   labels={"endpoint": "chat", "status": "500"})
            self._log_request(500, model_name, n_tokens, latency_ms, error=str(e))
        finally:
            self.state.metrics.dec("in_flight_requests")

    # ---- access log (suppress default per-request stderr noise) ----------

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Handled by RequestLog instead of stderr.
        pass


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def build_state(args) -> GatewayState:
    """Construct the gateway state from CLI args."""
    # 1. Model registry: maps model name → backend id + metadata
    registry = ModelRegistry.from_yaml(args.registry) if args.registry else ModelRegistry.default()

    # 2. Backend pool: loads llama-cpp-python backends per registry entry
    backends = BackendPool.from_registry(registry, threads_per_backend=args.threads_per_backend)

    # 3. Metrics
    metrics = Metrics()

    # 4. Rate limiter (token bucket per client+model)
    ratelimit = RateLimiter(
        requests_per_minute=args.rate_limit_rpm,
        burst=args.rate_limit_burst,
    )

    # 5. Chaos controller
    chaos = ChaosController(seed=args.chaos_seed)

    # 6. Structured request log (JSON lines to file or stdout)
    log = RequestLog(path=args.log_path)

    return GatewayState(
        backends=backends,
        registry=registry,
        metrics=metrics,
        ratelimit=ratelimit,
        chaos=chaos,
        log=log,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="inferserv gateway")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--registry", default=None,
                   help="path to model registry YAML; defaults to a single-Q4_GPU-free config")
    p.add_argument("--threads-per-backend", type=int, default=2)
    p.add_argument("--rate-limit-rpm", type=int, default=120,
                   help="requests/minute per (client, model)")
    p.add_argument("--rate-limit-burst", type=int, default=20)
    p.add_argument("--chaos-seed", type=int, default=0)
    p.add_argument("--log-path", default="results/requests.jsonl")
    p.add_argument("--max-workers", type=int, default=16,
                   help="thread-pool size for the gateway")
    args = p.parse_args()

    state = build_state(args)
    print(f"[inferserv] loading backends...", flush=True)
    state.backends.load_all()
    print(f"[inferserv] loaded {state.backends.loaded_count()} backend(s); "
          f"models: {state.registry.model_names()}", flush=True)

    executor = ThreadPoolExecutor(max_workers=args.max_workers,
                                  thread_name_prefix="inferserv-worker")

    # Bind state to handler class
    GatewayHandler.state = state
    GatewayHandler.executor = executor

    httpd = ThreadingHTTPServer((args.host, args.port), GatewayHandler)
    print(f"[inferserv] gateway listening on http://{args.host}:{args.port}", flush=True)
    print(f"[inferserv] docs: GET /health, /metrics, /v1/models", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[inferserv] shutting down...", flush=True)
    finally:
        httpd.shutdown()
        executor.shutdown(wait=False, cancel_futures=True)
        state.backends.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())