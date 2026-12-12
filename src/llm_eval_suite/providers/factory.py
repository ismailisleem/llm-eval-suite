from typing import Any

from llm_eval_suite.core.registry import Registry, registry
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.providers.http_endpoint import HttpEndpointProvider
from llm_eval_suite.providers.ollama import OllamaProvider
from llm_eval_suite.providers.openai_compat import OpenAICompatProvider
from llm_eval_suite.providers.python_callable import PythonCallableProvider


def create_provider(name: str, type_: str, options: dict[str, Any]) -> Any:
    """Create a provider instance by registered type name (PluginError if unknown)."""
    provider_cls = registry.get("providers", type_)
    return provider_cls(name=name, **options)


def register_builtin_providers(reg: Registry = registry) -> None:
    """Register the built-in provider types."""
    reg.register("providers", "fake", FakeProvider)
    reg.register("providers", "python_callable", PythonCallableProvider)
    reg.register("providers", "http_endpoint", HttpEndpointProvider)
    reg.register("providers", "ollama", OllamaProvider)
    reg.register("providers", "openai_compat", OpenAICompatProvider)
