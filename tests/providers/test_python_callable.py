import pytest

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.providers.python_callable import PythonCallableProvider


def test_python_callable_provider_success():
    provider = PythonCallableProvider(name="test", target="tests.providers.helpers:echo")

    result = provider.generate("hello")

    assert result.text == "hello"


def test_python_callable_provider_target_output():
    provider = PythonCallableProvider(
        name="test", target="tests.providers.helpers:return_target_output"
    )

    result = provider.generate("hello")

    assert result.text == "x"


def test_python_callable_provider_raises():
    provider = PythonCallableProvider(name="test", target="tests.providers.helpers:raises")

    result = provider.generate("hello")

    assert result.error == "ValueError: boom"


def test_python_callable_provider_invalid_target_no_colon():
    with pytest.raises(ProviderError) as exc:
        PythonCallableProvider(name="test", target="nomodule")

    assert "Invalid target" in str(exc.value)


def test_python_callable_provider_invalid_target_module_not_found():
    with pytest.raises(ProviderError) as exc:
        PythonCallableProvider(name="test", target="no_such_module_xyz:f")

    assert "No module named 'no_such_module_xyz'" in str(exc.value)


def test_python_callable_provider_invalid_target_function_not_found():
    with pytest.raises(ProviderError) as exc:
        PythonCallableProvider(name="test", target="tests.providers.helpers:missing")

    assert "Function 'missing' not found in 'tests.providers.helpers'" in str(exc.value)


def test_kwargs_function_called_without_system_when_not_given():
    provider = PythonCallableProvider(name="t", target="json:loads")
    assert provider.generate("[1]").text == "[1]"
