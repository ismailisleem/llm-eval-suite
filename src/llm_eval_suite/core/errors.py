class LLMEvalError(Exception):
    """Base exception for all LLM eval suite errors."""


class ConfigError(LLMEvalError):
    """Error related to configuration issues."""

    def __init__(self, message: str, key_path: str | None = None):
        self.key_path = key_path
        if key_path:
            super().__init__(f"{key_path}: {message}")
        else:
            super().__init__(message)


class PluginError(LLMEvalError):
    """Error related to plugin loading or execution."""


class ProviderError(LLMEvalError):
    """Error related to provider operations."""


class EvaluatorError(LLMEvalError):
    """Error related to evaluator operations."""


class StorageError(LLMEvalError):
    """Error related to storage operations."""


class SuiteError(LLMEvalError):
    """Error related to suite operations."""
