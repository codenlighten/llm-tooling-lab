"""Response cache keyed on a canonical hash of the whole request, with hit/miss accounting."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

from llm_tooling_lab.canonical import request_json
from llm_tooling_lab.types import ModelClient, ModelResponse, Request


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
    tracker bills them at zero. Failures are never cached."""

    def __init__(self, inner: ModelClient) -> None:
        self._inner = inner
        self._store: dict[str, ModelResponse] = {}
        self.stats = CacheStats()

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        key = canonical_key(request)
        stored = self._store.get(key)
        if stored is not None:
            self.stats.hits += 1
            return replace(stored, cached=True)
        response = self._inner.complete(request, timeout=timeout)
        self._store[key] = response
        self.stats.misses += 1
        return response
