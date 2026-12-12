"""Live checks against a local Ollama. Skipped when Ollama or the model is not available.

Run explicitly with: LES_LIVE_MODEL=qwen2.5-coder:7b uv run pytest tests/integration -q
"""

import os

import httpx
import pytest

from llm_eval_suite.providers.ollama import OllamaProvider
from llm_eval_suite.providers.openai_compat import OpenAICompatProvider

BASE = "http://localhost:11434"
MODEL = os.environ.get("LES_LIVE_MODEL", "qwen2.5-coder:7b")


def _available() -> bool:
    try:
        tags = httpx.get(f"{BASE}/api/tags", timeout=2).json()
    except (httpx.HTTPError, ValueError):
        return False
    return any(m.get("name") == MODEL for m in tags.get("models", []))


pytestmark = pytest.mark.skipif(not _available(), reason="local Ollama/model not available")


def test_ollama_provider_generates_text() -> None:
    provider = OllamaProvider("live", base_url=BASE, model=MODEL)
    output = provider.generate("Reply with the single word: pong", temperature=0)
    assert output.error is None
    assert output.text.strip()


def test_openai_compat_provider_works_against_ollama_v1() -> None:
    provider = OpenAICompatProvider("live", base_url=f"{BASE}/v1", model=MODEL)
    output = provider.generate("Reply with the single word: pong")
    assert output.error is None
    assert output.text.strip()


def test_ollama_unknown_model_reports_error_not_crash() -> None:
    provider = OllamaProvider("live", base_url=BASE, model="definitely-not-a-model")
    output = provider.generate("hi")
    assert output.error
