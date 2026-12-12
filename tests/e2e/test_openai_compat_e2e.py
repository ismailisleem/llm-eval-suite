"""End-to-end tests for OpenAICompatProvider (R-PRV-08).

HTTP is mocked with httpx.MockTransport; no network access is needed.
"""

import json
from collections.abc import Callable

import httpx
import pytest

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.providers.openai_compat import OpenAICompatProvider

BASE = "http://mock.invalid/v1"
SECRET = "sk-test-secret-7f3a91"

Handler = Callable[[httpx.Request], httpx.Response]


def make_provider(
    handler: Handler,
    api_key: str | None = None,
    model: str | None = "m-1",
) -> tuple[OpenAICompatProvider, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(recording))
    provider = OpenAICompatProvider("oa", BASE, api_key=api_key, model=model, client=client)
    return provider, seen


def chat_ok(text: str = "hello") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
        },
    )


def embed_ok(vectors: list[list[float]]) -> httpx.Response:
    return httpx.Response(
        200,
        json={"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]},
    )


def raise_connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("x")


def server_error(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, text="server boom")


def invalid_json(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=b"<<not json>>")


# ------------------------------------------------------------ generate


# REQ: R-PRV-08
def test_generate_posts_to_chat_completions_and_returns_text():
    provider, seen = make_provider(lambda req: chat_ok("answer text"))

    out = provider.generate("question?")

    assert out.error is None
    assert out.text == "answer text"
    assert out.latency_ms is not None
    assert out.raw["id"] == "chatcmpl-1"
    assert out.raw["choices"][0]["message"]["content"] == "answer text"
    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/v1/chat/completions"
    body = json.loads(request.content)
    assert body["model"] == "m-1"
    assert body["messages"] == [{"role": "user", "content": "question?"}]


# REQ: R-PRV-08
def test_generate_puts_system_message_first_when_given():
    provider, seen = make_provider(lambda req: chat_ok())

    provider.generate("the question", system="be brief")

    body = json.loads(seen[0].content)
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "the question"},
    ]


# REQ: R-PRV-08
def test_generate_sends_sampling_params_in_request_body():
    provider, seen = make_provider(lambda req: chat_ok())

    provider.generate("q", temperature=0.2)

    body = json.loads(seen[0].content)
    assert body["temperature"] == 0.2


# REQ: R-PRV-08
def test_generate_without_model_raises_provider_error():
    provider, _ = make_provider(lambda req: chat_ok(), model=None)
    with pytest.raises(ProviderError):
        provider.generate("q")


@pytest.mark.parametrize(
    "handler",
    [server_error, invalid_json, raise_connect_error],
    ids=["http-500", "invalid-json", "connect-error"],
)
# REQ: R-PRV-08
def test_generate_failures_return_error_output_without_raising(handler):
    provider, _ = make_provider(handler)

    out = provider.generate("q")

    assert out.text == ""
    assert out.error
    assert out.error.strip() != ""


# REQ: R-PRV-08
def test_generate_unexpected_response_shape_returns_error_output():
    provider, _ = make_provider(lambda req: httpx.Response(200, json={"choices": []}))

    out = provider.generate("q")

    assert out.text == ""
    assert out.error


# ------------------------------------------------------------ auth header


# REQ: R-PRV-08
def test_bearer_authorization_header_sent_when_api_key_given():
    provider, seen = make_provider(lambda req: chat_ok(), api_key=SECRET)

    provider.generate("q")

    assert seen[0].headers["authorization"] == f"Bearer {SECRET}"


# REQ: R-PRV-08
def test_no_authorization_header_when_api_key_absent():
    provider, seen = make_provider(lambda req: chat_ok(), api_key=None)

    provider.generate("q")

    assert "authorization" not in seen[0].headers


# REQ: R-PRV-08
def test_bearer_header_sent_on_embeddings_when_api_key_given():
    provider, seen = make_provider(lambda req: embed_ok([[1.0, 0.0]]), api_key=SECRET)

    provider.embed(["a"])

    assert seen[0].headers["authorization"] == f"Bearer {SECRET}"


# REQ: R-PRV-08
def test_no_authorization_header_on_embeddings_when_api_key_absent():
    provider, seen = make_provider(lambda req: embed_ok([[1.0, 0.0]]), api_key=None)

    provider.embed(["a"])

    assert "authorization" not in seen[0].headers


# ------------------------------------------------------------ embed


# REQ: R-PRV-08
def test_embed_returns_vectors_from_embeddings_endpoint_in_one_request():
    provider, seen = make_provider(
        lambda req: embed_ok([[0.1, 0.2], [0.3, 0.4]]),
    )

    vectors = provider.embed(["a", "b"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert len(seen) == 1
    assert seen[0].url.path == "/v1/embeddings"
    body = json.loads(seen[0].content)
    assert body["input"] == ["a", "b"]
    assert body["model"] == "m-1"


# REQ: R-PRV-08
def test_embed_http_error_raises_provider_error():
    provider, _ = make_provider(server_error)
    with pytest.raises(ProviderError):
        provider.embed(["a"])


# REQ: R-PRV-08
def test_embed_without_model_raises_provider_error():
    provider, _ = make_provider(lambda req: embed_ok([[1.0]]), model=None)
    with pytest.raises(ProviderError):
        provider.embed(["a"])


# ------------------------------------------------------------ secrecy


# REQ: R-PRV-08
def test_api_key_not_in_error_text_on_http_failure():
    provider, _ = make_provider(
        lambda req: httpx.Response(401, text="invalid api key supplied"),
        api_key=SECRET,
    )

    out = provider.generate("q")

    assert out.error
    assert SECRET not in out.error
    assert SECRET not in repr(out.raw)


# REQ: R-PRV-08
def test_api_key_not_in_error_text_on_connection_failure():
    provider, _ = make_provider(raise_connect_error, api_key=SECRET)

    out = provider.generate("q")

    assert out.error
    assert SECRET not in out.error


# REQ: R-PRV-08
def test_api_key_not_in_embed_error_text():
    provider, _ = make_provider(server_error, api_key=SECRET)

    with pytest.raises(ProviderError) as exc_info:
        provider.embed(["a"])

    assert SECRET not in str(exc_info.value)


# REQ: R-PRV-08
def test_api_key_not_in_successful_output_text_or_raw():
    provider, _ = make_provider(lambda req: chat_ok("plain answer"), api_key=SECRET)

    out = provider.generate("q")

    assert SECRET not in out.text
    assert SECRET not in repr(out.raw)
