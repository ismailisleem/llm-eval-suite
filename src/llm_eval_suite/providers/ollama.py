from typing import Any

import httpx

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.core.models import TargetOutput
from llm_eval_suite.providers._http import error_output, post_json


class OllamaProvider:
    """Chat and embeddings against a local or remote Ollama server."""

    def __init__(
        self,
        name: str,
        base_url: str = "http://localhost:11434",
        model: str | None = None,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = client or httpx.Client(timeout=timeout_s)

    def _model(self, override: str | None = None) -> str:
        model = override or self.model
        if not model:
            raise ProviderError("model is required")
        return model

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        model = self._model(params.pop("model", None))
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        payload = {"model": model, "messages": messages, "stream": False, "options": params}
        try:
            body, latency_ms = post_json(self._client, f"{self.base_url}/api/chat", payload)
            text = str(body["message"]["content"])
        except ProviderError as exc:
            return error_output(exc)
        except (KeyError, TypeError):
            return TargetOutput(text="", error="Unexpected response shape from Ollama")
        return TargetOutput(text=text, latency_ms=latency_ms, raw=body)

    def embed(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self._model(), "input": texts}
        body, _ = post_json(self._client, f"{self.base_url}/api/embed", payload)
        try:
            return [[float(x) for x in vec] for vec in body["embeddings"]]
        except (KeyError, TypeError) as exc:
            raise ProviderError("Unexpected embeddings response from Ollama") from exc
