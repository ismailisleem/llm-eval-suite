from typing import Any, Protocol

from llm_eval_suite.core.models import TargetOutput


class Provider(Protocol):
    name: str

    def generate(
        self, prompt: str, *, system: str | None = None, **params: Any
    ) -> TargetOutput: ...


class EmbeddingProvider(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...
