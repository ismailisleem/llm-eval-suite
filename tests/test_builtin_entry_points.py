from llm_eval_suite.core.registry import Registry


def test_builtin_providers_and_storage_are_discoverable():
    reg = Registry()
    reg.discover()
    assert reg.load_errors == []
    assert reg.names("providers") == [
        "fake",
        "http_endpoint",
        "ollama",
        "openai_compat",
        "python_callable",
    ]
    assert reg.names("storage") == ["sqlite"]
