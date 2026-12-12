"""Black-box e2e checks for R-PRV-10: request secrets never leak into provider error text.

The fake server echoes the headers it received back in its error body, so any
leak of the secret would show up in the error text returned by the provider.
"""

import json
from collections.abc import Callable

import httpx
import pytest

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.providers.http_endpoint import HttpEndpointProvider
from llm_eval_suite.providers.openai_compat import OpenAICompatProvider

API_KEY = "sk-live-7Hq2Zx9KpLw4Rt8Vb3Nm6Yc1Ud5Gf0Js"
ESCAPED_KEY = 'SEKRIT-Q"Z9kd0Lm3Xv7'
OPENAI_BASE = "http://fake-provider.test/v1"
ENDPOINT_URL = "http://fake-provider.test/chat"


def _echo(
    header_names: list[str],
    *,
    status: int = 500,
    filler: int = 0,
    as_json: bool = False,
    transform: Callable[[str], str] = lambda value: value,
) -> Callable[[httpx.Request], httpx.Response]:
    """Fake server that echoes the named request headers in its error body."""

    def handler(request: httpx.Request) -> httpx.Response:
        values = [
            transform(request.headers[name]) for name in header_names if name in request.headers
        ]
        if as_json:
            body = json.dumps({"pad": "x" * filler, "received": values})
        else:
            body = "x" * filler + " echoed=" + "; ".join(values)
        return httpx.Response(status, text=body)

    return handler


def _openai(
    handler: Callable[[httpx.Request], httpx.Response], api_key: str = API_KEY
) -> OpenAICompatProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatProvider(
        "fake-openai", OPENAI_BASE, api_key=api_key, model="m", client=client
    )


def _endpoint(
    handler: Callable[[httpx.Request], httpx.Response],
    headers: dict[str, str],
    method: str = "POST",
) -> HttpEndpointProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return HttpEndpointProvider(
        "fake-endpoint", ENDPOINT_URL, method=method, headers=headers, client=client
    )


def _assert_no_leak(text: str, key: str) -> None:
    for fragment in (key, key[:12], key[-12:]):
        assert fragment not in text, f"secret fragment {fragment!r} leaked into error text"


# REQ: R-PRV-10
def test_openai_compat_bearer_key_echoed_in_error_is_redacted() -> None:
    out = _openai(_echo(["authorization"], status=401)).generate("hi")
    assert out.error is not None
    assert out.error.startswith("HTTP 401")
    _assert_no_leak(out.error, API_KEY)
    assert "***" in out.error


# REQ: R-PRV-10
def test_openai_compat_bearer_key_echoed_as_json_is_redacted() -> None:
    out = _openai(_echo(["authorization"], as_json=True)).generate("hi")
    assert out.error is not None
    _assert_no_leak(out.error, API_KEY)
    assert "***" in out.error


# REQ: R-PRV-10
def test_openai_compat_bare_key_without_bearer_prefix_is_redacted() -> None:
    handler = _echo(["authorization"], transform=lambda value: value.split()[-1])
    out = _openai(handler).generate("hi")
    assert out.error is not None
    _assert_no_leak(out.error, API_KEY)
    assert "***" in out.error


# REQ: R-PRV-10
@pytest.mark.parametrize("filler", [150, 170, 184])
def test_openai_compat_key_crossing_200_char_cut_is_redacted(filler: int) -> None:
    out = _openai(_echo(["authorization"], filler=filler)).generate("hi")
    assert out.error is not None
    assert out.error.startswith("HTTP 500")
    _assert_no_leak(out.error, API_KEY)


# REQ: R-PRV-10
def test_openai_compat_json_escaped_key_echo_is_redacted() -> None:
    handler = _echo(
        ["authorization"], as_json=True, transform=lambda value: value.replace("Bearer ", "")
    )
    out = _openai(handler, api_key=ESCAPED_KEY).generate("hi")
    assert out.error is not None
    assert "SEKRIT-Q" not in out.error
    assert "Z9kd0Lm3Xv7" not in out.error


# REQ: R-PRV-10
def test_openai_compat_embed_error_does_not_contain_key() -> None:
    provider = _openai(_echo(["authorization"], status=500, filler=160))
    with pytest.raises(ProviderError) as info:
        provider.embed(["a", "b"])
    message = str(info.value)
    assert "HTTP 500" in message
    _assert_no_leak(message, API_KEY)
    assert "***" in message


# REQ: R-PRV-10
def test_http_endpoint_x_api_key_header_echo_is_redacted() -> None:
    provider = _endpoint(_echo(["x-api-key"], status=403), {"X-API-Key": API_KEY})
    out = provider.generate("hi")
    assert out.error is not None
    assert out.error.startswith("HTTP 403")
    _assert_no_leak(out.error, API_KEY)
    assert "***" in out.error


# REQ: R-PRV-10
def test_http_endpoint_bearer_authorization_echo_is_redacted() -> None:
    provider = _endpoint(_echo(["authorization"]), {"Authorization": f"Bearer {API_KEY}"})
    out = provider.generate("hi")
    assert out.error is not None
    _assert_no_leak(out.error, API_KEY)
    assert "***" in out.error


# REQ: R-PRV-10
def test_http_endpoint_authorization_without_bearer_prefix_is_redacted() -> None:
    provider = _endpoint(_echo(["authorization"]), {"Authorization": API_KEY})
    out = provider.generate("hi")
    assert out.error is not None
    _assert_no_leak(out.error, API_KEY)
    assert "***" in out.error


# REQ: R-PRV-10
@pytest.mark.parametrize("filler", [150, 170, 184])
def test_http_endpoint_key_crossing_200_char_cut_is_redacted(filler: int) -> None:
    provider = _endpoint(
        _echo(["authorization"], filler=filler), {"Authorization": f"Bearer {API_KEY}"}
    )
    out = provider.generate("hi")
    assert out.error is not None
    assert out.error.startswith("HTTP 500")
    _assert_no_leak(out.error, API_KEY)


# REQ: R-PRV-10
def test_http_endpoint_get_request_key_echo_is_redacted() -> None:
    provider = _endpoint(_echo(["x-api-key"], status=401), {"X-API-Key": API_KEY}, method="GET")
    out = provider.generate("hi")
    assert out.error is not None
    _assert_no_leak(out.error, API_KEY)
    assert "***" in out.error


# REQ: R-PRV-10
def test_http_endpoint_multiple_secret_headers_are_all_redacted() -> None:
    other_key = "tok-second-9Qa8Wz3Rr6Ty1Uu4Ii7Oo0Pp"
    handler = _echo(["x-api-key", "authorization"], status=502)
    provider = _endpoint(handler, {"X-API-Key": API_KEY, "Authorization": f"Bearer {other_key}"})
    out = provider.generate("hi")
    assert out.error is not None
    _assert_no_leak(out.error, API_KEY)
    _assert_no_leak(out.error, other_key)
