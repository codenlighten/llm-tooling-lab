"""Canonical JSON for requests: one place, used for cache keys and token estimates."""

from __future__ import annotations

import json
from dataclasses import asdict

from llm_tooling_lab.types import Request


def request_json(request: Request) -> str:
    """Stable, key-sorted JSON of every field of a request."""
    return json.dumps(asdict(request), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
