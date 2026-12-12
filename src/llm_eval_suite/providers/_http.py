"""Shared helpers for HTTP based providers."""

import json
import time
from typing import Any

import httpx

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.core.models import TargetOutput


def redact(text: str, headers: dict[str, str] | None) -> str:
    secrets = set()
    for name, value in (headers or {}).items():
        if any(w in name.lower() for w in ("authorization", "key", "token", "secret", "cookie")):
            secrets.update([value, value.split()[-1] if value.split() else ""])
    # Add JSON-escaped versions of secrets
    for secret in list(secrets):
        escaped = json.dumps(secret)[1:-1]  # Remove surrounding quotes
        secrets.add(escaped)
    # Sort by length descending to replace longer strings first
    for secret in sorted(filter(None, secrets), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def post_json(
    client: httpx.Client, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None
) -> tuple[dict[str, Any], float]:
    """POST JSON and return (parsed body, latency_ms). Raises ProviderError on any failure."""
    start = time.perf_counter()
    try:
        response = client.post(url, json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise ProviderError(
            f"Request to {url} failed: {type(exc).__name__}: {redact(str(exc), headers)}"
        ) from exc
    latency_ms = (time.perf_counter() - start) * 1000
    if response.status_code >= 400:
        raise ProviderError(
            f"HTTP {response.status_code} from {url}: {redact(response.text, headers)[:200]}"
        )
    try:
        body = response.json()
    except ValueError as exc:
        raise ProviderError(f"Invalid JSON from {url}") from exc
    if not isinstance(body, dict):
        raise ProviderError(f"Unexpected JSON from {url}")
    return body, latency_ms


def error_output(exc: ProviderError) -> TargetOutput:
    return TargetOutput(text="", error=str(exc))
