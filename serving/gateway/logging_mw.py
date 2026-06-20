"""Structured JSON-lines request log.

Real prod would ship these to Loki / Elasticsearch / CloudWatch. For the
demo we write to a local file (one JSON object per line) so the
dashboard generator can replay the access log.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


class RequestLog:
    def __init__(self, path: str):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Append mode so restarts don't clobber history
        self._fh = open(self._path, "a", buffering=1)  # line-buffered
        self._lock = threading.Lock()

    def record(self, request_id: str, method: str, path: str, status: int,
               model: str | None, n_tokens: int, latency_ms: float,
               client: str, error: str | None = None) -> None:
        entry = {
            "ts": time.time(),
            "request_id": request_id,
            "method": method,
            "path": path,
            "status": status,
            "model": model,
            "n_tokens": n_tokens,
            "latency_ms": round(latency_ms, 2),
            "client": client,
            "error": error,
        }
        line = json.dumps(entry)
        with self._lock:
            self._fh.write(line + "\n")

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass