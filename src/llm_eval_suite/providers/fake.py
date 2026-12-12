import hashlib
from typing import Any

from llm_eval_suite.core.models import TargetOutput


class FakeProvider:
    def __init__(
        self, name: str = "fake", responses: list[str] | None = None, embedding_dim: int = 8
    ):
        self.name = name
        self.responses = responses or []
        self.embedding_dim = embedding_dim
        self.calls: list[str] = []

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        response = (
            self.responses[len(self.calls) % len(self.responses)]
            if self.responses
            else "fake response"
        )
        self.calls.append(prompt)
        return TargetOutput(
            text=response, raw={"prompt": prompt, "system": system, "params": params}
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            # Create a deterministic vector from the SHA256 hash of the text
            hash_object = hashlib.sha256(text.encode())
            hex_dig = hash_object.hexdigest()
            # Convert each byte to a float between 0 and 1
            vector = [int(hex_dig[i : i + 2], 16) / 255.0 for i in range(0, len(hex_dig), 2)]
            # Truncate or pad to embedding_dim
            if len(vector) > self.embedding_dim:
                vector = vector[: self.embedding_dim]
            elif len(vector) < self.embedding_dim:
                vector.extend([0.0] * (self.embedding_dim - len(vector)))
            vectors.append(vector)
        return vectors
