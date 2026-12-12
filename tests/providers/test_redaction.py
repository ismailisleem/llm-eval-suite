import httpx

from llm_eval_suite.providers._http import redact
from llm_eval_suite.providers.http_endpoint import HttpEndpointProvider


def test_redact_bearer_token():
    """Test that bearer token is masked when echoed with 'Bearer ' prefix."""
    headers = {"Authorization": "Bearer my-secret-token-123"}
    text = "Bearer my-secret-token-123 is echoed back by server"

    result = redact(text, headers)
    assert result == "*** is echoed back by server"


def test_redact_token_without_bearer():
    """Test that token is masked when echoed without 'Bearer ' prefix."""
    headers = {"Authorization": "my-secret-token-123"}
    text = "my-secret-token-123 is echoed back by server"

    result = redact(text, headers)
    assert result == "*** is echoed back by server"


def test_redact_x_api_key():
    """Test that X-API-Key value is masked in http_endpoint."""
    headers = {"X-API-Key": "secret-key-value"}
    text = "X-API-Key: secret-key-value is echoed back by server"

    result = redact(text, headers)
    assert result == "X-API-Key: *** is echoed back by server"


def test_redact_token_crossing_limit():
    """Test that token crossing the 200-character cut is masked."""
    headers = {"Authorization": "my-secret-token-123"}
    # Create a long text with the token at the end, close to 200 chars
    text = "A" * 190 + "my-secret-token-123"

    result = redact(text, headers)
    assert result == "A" * 190 + "***"


def test_redact_no_headers():
    """Test that no headers leaves text unchanged."""
    text = "This response has no headers"

    result = redact(text, None)
    assert result == text


def test_http_endpoint_error_redaction():
    """Test that HttpEndpointProvider redacts secrets in HTTP error responses."""

    def handler(request):
        return httpx.Response(500, text="Error: Bearer my-secret-token-123")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = HttpEndpointProvider(
        name="test",
        url="http://example.com",
        client=client,
        headers={"Authorization": "Bearer my-secret-token-123"},
    )

    output = provider.generate("test prompt")
    assert output.text == ""
    assert "***" in output.error
    assert "my-secret-token-123" not in output.error
