import re
import time
from typing import Any

import httpx

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.core.models import TargetOutput
from llm_eval_suite.providers._http import redact
from llm_eval_suite.providers.jsonpath import extract


def _fill(value: Any, prompt: str, system: str) -> Any:
    """Return a copy of ``value`` with {prompt}/{system} replaced in every string."""
    if isinstance(value, str):
        values = {"{prompt}": prompt, "{system}": system}
        return re.sub(r"\{prompt\}|\{system\}", lambda m: values[m.group(0)], value)
    if isinstance(value, dict):
        return {key: _fill(item, prompt, system) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, prompt, system) for item in value]
    return value


class HttpEndpointProvider:
    """Calls any HTTP endpoint: a body template in, a JSONPath out."""

    def __init__(
        self,
        name: str,
        url: str,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        body_template: dict[str, Any] | None = None,
        response_path: str = "$.text",
        timeout_s: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.url = url
        self.method = method.upper()
        self.headers = dict(headers or {})
        self.body_template = body_template if body_template is not None else {"prompt": "{prompt}"}
        self.response_path = response_path
        self._client = client or httpx.Client(timeout=timeout_s)

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        body = _fill(self.body_template, prompt, system or "")
        has_body = self.method in ("POST", "PUT", "PATCH")
        start = time.perf_counter()
        try:
            response = self._client.request(
                self.method,
                self.url,
                headers=self.headers,
                json=body if has_body else None,
                params=None if has_body else body,
            )
        except httpx.HTTPError as exc:
            return TargetOutput(text="", error=f"Request failed: {type(exc).__name__}")
        latency_ms = (time.perf_counter() - start) * 1000
        if response.status_code >= 400:
            return TargetOutput(
                text="",
                error=f"HTTP {response.status_code}: {redact(response.text, self.headers)[:200]}",
            )
        try:
            data = response.json()
            text = str(extract(data, self.response_path))
        except ValueError:
            return TargetOutput(text="", error="Invalid JSON in response")
        except ProviderError as exc:
            return TargetOutput(text="", error=str(exc))
        raw = data if isinstance(data, dict) else {"response": data}
        return TargetOutput(text=text, latency_ms=latency_ms, raw=raw)
