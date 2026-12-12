from llm_eval_suite.providers.factory import create_provider, register_builtin_providers


def test_create_provider_ollama():
    register_builtin_providers()

    provider = create_provider("test", "ollama", {"model": "llama3"})

    assert provider.name == "test"
    assert provider.model == "llama3"


def test_create_provider_openai_compat():
    register_builtin_providers()

    provider = create_provider(
        "test", "openai_compat", {"base_url": "http://localhost:11434", "model": "llama3"}
    )

    assert provider.name == "test"
    assert provider.model == "llama3"


def test_create_provider_python_callable():
    register_builtin_providers()

    provider = create_provider(
        "test", "python_callable", {"target": "tests.providers.helpers:echo"}
    )

    assert provider.name == "test"
    assert provider.generate("hi").text == "hi"
