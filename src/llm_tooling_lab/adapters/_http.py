"""Shared HTTP plumbing for the optional live adapters. Not exercised against live services."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import httpx

from llm_tooling_lab.types import ConfigError, ModelError, ModelTimeout, TransientModelError


def read_key(env_name: str, environ: Mapping[str, str] | None) -> str:
    key = (os.environ if environ is None else environ).get(env_name, "")
    if not key:
        raise ConfigError(
            f"environment variable {env_name} is not set; export it to use this adapter"
        )
    return key


def post_json(
    http: httpx.Client, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> dict[str, Any]:
    try:
        resp = http.post(url, json=payload, headers=headers, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise ModelTimeout(f"no response within {timeout}s") from exc
    except httpx.TransportError as exc:
        raise TransientModelError(f"network error: {type(exc).__name__}") from exc
    if resp.status_code == 429 or resp.status_code >= 500:
        raise TransientModelError(f"HTTP {resp.status_code} from provider; retry later")
    if resp.status_code >= 400:
        raise ModelError(f"HTTP {resp.status_code} from provider: {resp.text[:200]}")
    try:
        body = resp.json()
    except ValueError as exc:
        raise ModelError("provider returned a non-JSON body") from exc
    if not isinstance(body, dict):
        raise ModelError("provider returned an unexpected JSON shape")
    return body
