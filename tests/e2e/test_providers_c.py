import httpx
import pytest

from llm_eval_suite.core.errors import PluginError, ProviderError
from llm_eval_suite.core.registry import Registry
from llm_eval_suite.providers.factory import create_provider, register_builtin_providers
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.providers.openai_compat import OpenAICompatProvider


# Helper function for inline tests
def echo(text):
    return text


def test_register_builtin_providers():
    # REQ: R-PRV-09
    registry = Registry()
    register_builtin_providers(registry)
    assert registry.names("providers") == [
        "fake",
        "http_endpoint",
        "ollama",
        "openai_compat",
        "python_callable",
    ]


def test_create_provider_fake():
    # REQ: R-PRV-09
    register_builtin_providers()
    provider = create_provider("n", "fake", {})
    assert isinstance(provider, FakeProvider)
    assert provider.name == "n"


def test_create_provider_unknown_type():
    # REQ: R-PRV-09
    register_builtin_providers()
    with pytest.raises(PluginError):
        create_provider("n", "unknown", {})


import json


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_compat_generate_builds_request_and_parses_response():
    # REQ: R-PRV-08
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    provider = OpenAICompatProvider(
        name="o", base_url="http://api.test/v1", model="m", client=_client(handler)
    )
    out = provider.generate("question", system="be brief")
    assert out.text == "hi"
    assert out.error is None
    assert seen["url"] == "http://api.test/v1/chat/completions"
    assert seen["body"]["model"] == "m"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "be brief"}
    assert seen["body"]["messages"][-1] == {"role": "user", "content": "question"}


def test_openai_compat_embed_returns_vectors():
    # REQ: R-PRV-08
    def handler(request):
        return httpx.Response(
            200, json={"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]}
        )

    provider = OpenAICompatProvider(
        name="o", base_url="http://api.test", model="m", client=_client(handler)
    )
    assert provider.embed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]


def test_openai_compat_auth_header_only_when_api_key_given():
    # REQ: R-PRV-08
    headers = []

    def handler(request):
        headers.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    OpenAICompatProvider(
        name="o", base_url="http://a", model="m", api_key="sk-secret", client=_client(handler)
    ).generate("p")
    OpenAICompatProvider(
        name="o", base_url="http://a", model="m", client=_client(handler)
    ).generate("p")
    assert headers == ["Bearer sk-secret", None]


def test_openai_compat_api_key_never_leaks_into_error_or_raw():
    # REQ: R-PRV-08
    def handler(request):
        return httpx.Response(401, text="unauthorized")

    provider = OpenAICompatProvider(
        name="o", base_url="http://a", model="m", api_key="sk-secret", client=_client(handler)
    )
    out = provider.generate("p")
    assert out.text == ""
    assert out.error
    assert "sk-secret" not in out.error
    assert "sk-secret" not in json.dumps(out.raw)


def test_openai_compat_failures_do_not_raise_from_generate():
    # REQ: R-PRV-08
    def bad_json(request):
        return httpx.Response(200, content=b"not json")

    def conn_error(request):
        raise httpx.ConnectError("down")

    for handler in (bad_json, conn_error):
        provider = OpenAICompatProvider(
            name="o", base_url="http://a", model="m", client=_client(handler)
        )
        out = provider.generate("p")
        assert out.text == ""
        assert out.error


def test_openai_compat_embed_errors_raise_provider_error():
    # REQ: R-PRV-08
    provider = OpenAICompatProvider(
        name="o",
        base_url="http://a",
        model="m",
        client=_client(lambda r: httpx.Response(500, text="boom")),
    )
    with pytest.raises(ProviderError):
        provider.embed(["a"])
    with pytest.raises(ProviderError):
        OpenAICompatProvider(
            name="o", base_url="http://a", client=_client(lambda r: httpx.Response(200))
        ).embed(["a"])
