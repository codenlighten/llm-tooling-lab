"""Response cache keyed on a canonical hash of the whole request, with hit/miss accounting."""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, replace

from llm_tooling_lab.canonical import request_json
from llm_tooling_lab.types import ModelClient, ModelResponse, ModelTimeout, Request


def canonical_key(request: Request) -> str:
    """SHA-256 over every request field (model, system, messages, tools, temperature, max_tokens).
    The call timeout is deliberately not part of the key: it does not change the answer."""
    return hashlib.sha256(request_json(request).encode()).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class CachingClient:
    """Wraps any ModelClient. Hits return the stored response flagged cached=True, so the cost
    tracker bills them at zero. Failures are never cached.

    Safe to share between threads: callers asking the same thing at once make one backend call, and
    the others wait for it (no longer than their own timeout). Different requests do not wait."""

    def __init__(self, inner: ModelClient) -> None:
        self._inner = inner
        self._store: dict[str, ModelResponse] = {}
        self.stats = CacheStats()
        self._guard = threading.Lock()  # protects the lock table and the counters
        self._locks: dict[str, threading.Lock] = {}

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        key = canonical_key(request)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        deadline = time.monotonic() + timeout
        if not lock.acquire(timeout=timeout):
            raise ModelTimeout(f"timed out after {timeout}s waiting for the same request in flight")
        try:
            stored = self._store.get(key)
            if stored is not None:
                with self._guard:
                    self.stats.hits += 1
                return replace(stored, cached=True)
            # Time spent waiting for the lock comes out of the caller's allowance.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ModelTimeout(f"timed out after {timeout}s waiting for the same request")
            response = self._inner.complete(request, timeout=remaining)
            self._store[key] = response
            with self._guard:
                self.stats.misses += 1
            return response
        finally:
            lock.release()
