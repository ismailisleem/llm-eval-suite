import httpx
import pytest

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.providers.ollama import OllamaProvider


def test_ollama_provider_generate_success():
    # REQ: R-PRV-05
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "hi"}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    provider = OllamaProvider(
        name="test", base_url="http://localhost:11434", model="gpt-model", client=client
    )

    output = provider.generate("prompt", system="system prompt")
    assert output.text == "hi"
    assert output.latency_ms is not None
    assert "message" in output.raw
    assert output.error is None


def test_ollama_provider_generate_invalid_json():
    # REQ: R-PRV-05
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            return httpx.Response(200, content="invalid json")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    provider = OllamaProvider(
        name="test", base_url="http://localhost:11434", model="gpt-model", client=client
    )

    output = provider.generate("prompt", system="system prompt")
    assert output.text == ""
    assert output.error is not None


def test_ollama_provider_generate_http_error():
    # REQ: R-PRV-05
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    provider = OllamaProvider(
        name="test", base_url="http://localhost:11434", model="gpt-model", client=client
    )

    output = provider.generate("prompt", system="system prompt")
    assert output.text == ""
    assert output.error is not None


def test_ollama_provider_generate_missing_model():
    # REQ: R-PRV-05
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "hi"}})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    provider = OllamaProvider(name="test", base_url="http://localhost:11434", client=client)

    with pytest.raises(ProviderError):
        provider.generate("prompt", system="system prompt")


def test_ollama_provider_generate_connection_error():
    # REQ: R-PRV-06
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("x")

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    provider = OllamaProvider(
        name="test", base_url="http://localhost:11434", model="gpt-model", client=client
    )

    output = provider.generate("prompt", system="system prompt")
    assert output.text == ""
    assert output.error is not None


def test_ollama_provider_embed_success():
    # REQ: R-PRV-07
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    provider = OllamaProvider(
        name="test", base_url="http://localhost:11434", model="gpt-model", client=client
    )

    vectors = provider.embed(["text1", "text2"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]


def test_ollama_provider_embed_http_error():
    # REQ: R-PRV-07
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    provider = OllamaProvider(
        name="test", base_url="http://localhost:11434", model="gpt-model", client=client
    )

    with pytest.raises(ProviderError):
        provider.embed(["text1", "text2"])


def test_ollama_provider_embed_missing_model():
    # REQ: R-PRV-07
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    provider = OllamaProvider(name="test", base_url="http://localhost:11434", client=client)

    with pytest.raises(ProviderError):
        provider.embed(["text1", "text2"])
