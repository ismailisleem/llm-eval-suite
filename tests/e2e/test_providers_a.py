import httpx
import pytest

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.providers.ollama import OllamaProvider
from llm_eval_suite.providers.python_callable import PythonCallableProvider


# Mock transport and client for HTTP requests
def mock_handler(request: httpx.Request) -> httpx.Response:
    if "chat" in request.url.path:
        return httpx.Response(200, json={"message": {"content": "hi"}})
    elif "embed" in request.url.path:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
    return httpx.Response(404, json={"error": "not found"})


mock_transport = httpx.MockTransport(mock_handler)
client = httpx.Client(transport=mock_transport)


# Helper functions for PythonCallableProvider
def echo(prompt):
    return prompt


def non_string_return(prompt):
    return 42


def raise_error(prompt):
    raise ValueError("An error occurred")


# Tests for requirements


# REQ: R-PRV-01
def test_fake_provider_response_order():
    provider = FakeProvider(name="fake", responses=["response1", "response2"])
    assert provider.generate("prompt1").text == "response1"
    assert provider.generate("prompt2").text == "response2"
    assert provider.calls == ["prompt1", "prompt2"]


def test_fake_provider_response_cycle():
    provider = FakeProvider(name="fake", responses=["response1", "response2"])
    assert provider.generate("prompt1").text == "response1"
    assert provider.generate("prompt2").text == "response2"
    assert provider.generate("prompt3").text == "response1"


def test_fake_provider_no_response():
    provider = FakeProvider(name="fake", responses=[])
    assert provider.generate("prompt").text == "fake response"


# REQ: R-PRV-02
def test_fake_provider_embed_deterministic():
    provider = FakeProvider(name="fake", embedding_dim=2)
    result1 = provider.embed(["text1"])
    result2 = provider.embed(["text1"])
    assert result1 == result2


def test_fake_provider_embed_different_texts():
    provider = FakeProvider(name="fake", embedding_dim=2)
    result1 = provider.embed(["text1"])
    result2 = provider.embed(["text2"])
    assert result1 != result2


def test_fake_provider_embed_length():
    provider = FakeProvider(name="fake", embedding_dim=2)
    result = provider.embed(["text1"])
    assert len(result[0]) == 2


# REQ: R-PRV-03
def test_python_callable_provider_os_path_basename():
    provider = PythonCallableProvider(name="test", target="os.path:basename")
    result = provider.generate("/a/b.txt")
    assert result.text == "b.txt"


def test_python_callable_provider_builtin_len():
    provider = PythonCallableProvider(name="test", target="builtins:len")
    result = provider.generate("abcd")
    assert result.text == "4"


# REQ: R-PRV-04
def test_python_callable_provider_json_error():
    provider = PythonCallableProvider(name="test", target="json:loads")
    result = provider.generate("not json")
    assert result.text == ""
    assert result.error.startswith("JSONDecodeError")


def test_python_callable_provider_bad_target():
    with pytest.raises(ProviderError):
        PythonCallableProvider(name="test", target="nocolon")
    with pytest.raises(ProviderError):
        PythonCallableProvider(name="test", target="no_such_module_xyz:f")
    with pytest.raises(ProviderError):
        PythonCallableProvider(name="test", target="os.path:no_such_function")


# Tests for OllamaProvider and OpenAICompatProvider


def test_ollama_provider_chat():
    provider = OllamaProvider(
        name="ollama", base_url="http://localhost:11434", model="text-ada-001", client=client
    )
    result = provider.generate("prompt")
    assert result.text == "hi"


def test_ollama_provider_embed():
    provider = OllamaProvider(
        name="ollama", base_url="http://localhost:11434", model="text-ada-001", client=client
    )
    result = provider.embed(["text1"])
    assert result == [[0.1, 0.2], [0.3, 0.4]]
