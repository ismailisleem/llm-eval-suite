from llm_eval_suite.core.errors import (
    ConfigError,
    EvaluatorError,
    LLMEvalError,
    PluginError,
    ProviderError,
    StorageError,
    SuiteError,
)


def test_base_error():
    """Test that LLMEvalError is the base exception."""
    assert issubclass(LLMEvalError, Exception)


def test_config_error():
    """Test ConfigError functionality."""
    # Test basic error
    error = ConfigError("test message")
    assert str(error) == "test message"

    # Test error with key path
    error = ConfigError("test message", key_path="config.path")
    assert str(error) == "config.path: test message"


def test_subclass_errors():
    """Test that all subclass errors are properly defined."""
    assert issubclass(PluginError, LLMEvalError)
    assert issubclass(ProviderError, LLMEvalError)
    assert issubclass(EvaluatorError, LLMEvalError)
    assert issubclass(StorageError, LLMEvalError)
    assert issubclass(SuiteError, LLMEvalError)
