"""Backend pool: one llama-cpp-python Llama instance per registered backend.

The pool keeps a dict of `backend_id -> Backend`. Each Backend wraps a
single `Llama()` instance loaded with one GGUF file. The gateway routes
requests to a specific backend based on the model name in the registry.

In a real production stack, "backends" would be separate processes (or
separate machines) running llama-server. Here we collapse the worker
process into the gateway process itself — different from real prod, but
it lets us measure the gateway's behavior end-to-end on one box.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gateway.registry import ModelEntry


@dataclass
class Backend:
    backend_id: str
    model_path: str
    n_ctx: int = 2048
    n_threads: int = 2
    _llm: Any = None  # lazy-loaded llama_cpp.Llama
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _in_flight: int = 0
    total_requests: int = 0
    total_tokens: int = 0
    load_time_seconds: float = 0.0

    def load(self) -> None:
        if self._llm is not None:
            return
        import time
        from llama_cpp import Llama
        t0 = time.perf_counter()
        self._llm = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=0,
            verbose=False,
        )
        self.load_time_seconds = round(time.perf_counter() - t0, 3)

    def complete(self, messages: list, max_tokens: int, temperature: float) -> dict:
        """Run a chat completion. Blocks until done.

        Concurrency: llama_cpp.Llama is NOT thread-safe at the C level.
        Concurrent calls into the same Llama() instance crash the process
        (we hit this in load testing). We hold self._lock across the entire
        forward pass + post-processing so only one thread is in the C call
        at a time. The trade-off: zero intra-backend concurrency, which on
        a 2-vCPU box is fine (the model is single-threaded anyway).
        """
        if self._llm is None:
            raise RuntimeError(f"backend {self.backend_id} not loaded")
        with self._lock:
            self._in_flight += 1
            try:
                result = self._llm.create_chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=False,
                )
                text = result["choices"][0]["message"]["content"]
                usage = result.get("usage", {})
                n_prompt = usage.get("prompt_tokens", 0)
                n_completion = usage.get("completion_tokens", len(text.split()))
                self.total_requests += 1
                self.total_tokens += n_completion
                return {
                    "text": text,
                    "n_tokens": n_completion,
                    "n_prompt_tokens": n_prompt,
                    "tokens": text.split(),  # rough; for SSE chunking
                }
            finally:
                self._in_flight -= 1

    def status(self) -> dict:
        return {
            "backend_id": self.backend_id,
            "model_path": self.model_path,
            "loaded": self._llm is not None,
            "load_time_seconds": self.load_time_seconds,
            "in_flight": self._in_flight,
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
        }

    def close(self) -> None:
        if self._llm is not None:
            try:
                self._llm.close()
            except Exception:
                pass
            self._llm = None


class BackendPool:
    def __init__(self):
        self._backends: dict[str, Backend] = {}

    @classmethod
    def from_registry(cls, registry, threads_per_backend: int = 2) -> "BackendPool":
        pool = cls()
        for entry in registry.list_models():
            pool._backends[entry.backend_id] = Backend(
                backend_id=entry.backend_id,
                model_path=entry.model_path,
                n_ctx=entry.n_ctx,
                n_threads=threads_per_backend,
            )
        return pool

    def load_all(self) -> None:
        for b in self._backends.values():
            b.load()

    def get(self, backend_id: str) -> Backend | None:
        return self._backends.get(backend_id)

    def loaded_count(self) -> int:
        return sum(1 for b in self._backends.values() if b._llm is not None)

    def status(self) -> list[dict]:
        return [b.status() for b in self._backends.values()]

    def close(self) -> None:
        for b in self._backends.values():
            b.close()