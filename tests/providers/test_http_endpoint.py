import json

import httpx

from llm_eval_suite.providers.http_endpoint import HttpEndpointProvider


def _provider(handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return HttpEndpointProvider(name="t", url="http://x.test/api", client=client, **kwargs)


def test_default_template_and_path():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"text": "hello"})

    out = _provider(handler).generate("hi")
    assert seen["body"] == {"prompt": "hi"}
    assert out.text == "hello"
    assert out.error is None
    assert out.latency_ms is not None
    assert out.raw == {"text": "hello"}


def test_template_substitutes_prompt_and_system_recursively():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"data": {"answer": "ok"}})

    template = {"q": "Ask: {prompt}", "nested": {"msgs": ["{system}", "{prompt}"]}}
    out = _provider(handler, body_template=template, response_path="$.data.answer").generate(
        "why", system="be nice"
    )
    assert seen["body"] == {"q": "Ask: why", "nested": {"msgs": ["be nice", "why"]}}
    assert out.text == "ok"


def test_missing_system_becomes_empty_and_template_is_not_mutated():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"text": "x"})

    template = {"s": "{system}", "p": "{prompt}"}
    provider = _provider(handler, body_template=template)
    provider.generate("one")
    provider.generate("two", system="sys")
    assert seen == [{"s": "", "p": "one"}, {"s": "sys", "p": "two"}]
    assert template == {"s": "{system}", "p": "{prompt}"}


def test_custom_headers_are_sent():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("x-api-key")
        return httpx.Response(200, json={"text": "x"})

    _provider(handler, headers={"x-api-key": "k1"}).generate("p")
    assert seen["auth"] == "k1"


def test_get_method_sends_template_as_query_params():
    seen = {}

    def handler(request):
        seen["method"] = request.method
        seen["query"] = dict(request.url.params)
        return httpx.Response(200, json={"text": "x"})

    out = _provider(handler, method="get").generate("hello")
    assert seen == {"method": "GET", "query": {"prompt": "hello"}}
    assert out.text == "x"


def test_http_error_returns_error_output():
    out = _provider(lambda r: httpx.Response(500, text="boom")).generate("p")
    assert out.text == ""
    assert out.error is not None and "500" in out.error


def test_invalid_json_returns_error_output():
    out = _provider(lambda r: httpx.Response(200, content=b"nope")).generate("p")
    assert out.text == ""
    assert out.error == "Invalid JSON in response"


def test_missing_response_path_returns_error_output():
    out = _provider(lambda r: httpx.Response(200, json={"other": 1})).generate("p")
    assert out.text == ""
    assert out.error is not None and "not found" in out.error


def test_connection_error_returns_error_output_without_leaking_headers():
    def handler(request):
        raise httpx.ConnectError("down")

    out = _provider(handler, headers={"authorization": "Bearer sekret"}).generate("p")
    assert out.text == ""
    assert out.error is not None and "sekret" not in out.error


def test_response_path_with_index():
    provider = _provider(
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "deep"}}]}),
        response_path="$.choices[0].message.content",
    )
    assert provider.generate("p").text == "deep"
