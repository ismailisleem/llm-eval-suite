import httpx
import pytest

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.providers.openai_compat import OpenAICompatProvider


def test_openai_compat_generate_success():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model="m", client=client
    )

    result = provider.generate("hello")

    assert result.text == "hi"
    assert result.latency_ms is not None
    assert result.error is None


def test_openai_compat_generate_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model="m", client=client
    )

    result = provider.generate("hello")

    assert result.text == ""
    assert result.error is not None
    assert "HTTP 500" in result.error


def test_openai_compat_generate_invalid_json():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model="m", client=client
    )

    result = provider.generate("hello")

    assert result.text == ""
    assert result.error is not None
    assert "Invalid JSON" in result.error


def test_openai_compat_generate_no_choices():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model="m", client=client
    )

    result = provider.generate("hello")

    assert result.text == ""
    assert result.error is not None
    assert "Unexpected response" in result.error


def test_openai_compat_embed_success():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model="m", client=client
    )

    result = provider.embed(["hello"])

    assert result == [[0.1, 0.2]]


def test_openai_compat_embed_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model="m", client=client
    )

    with pytest.raises(ProviderError):
        provider.embed(["hello"])


def test_openai_compat_embed_invalid_json():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model="m", client=client
    )

    with pytest.raises(ProviderError):
        provider.embed(["hello"])


def test_openai_compat_generate_no_model():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model=None, client=client
    )

    with pytest.raises(ProviderError):
        provider.generate("hello")


def test_openai_compat_embed_no_model():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        name="o", base_url="http://localhost:11434", model=None, client=client
    )

    with pytest.raises(ProviderError):
        provider.embed(["hello"])
