import importlib
import inspect
import time
from typing import Any

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.core.models import TargetOutput


class PythonCallableProvider:
    """Provider that calls a Python function given as ``package.module:function``."""

    def __init__(self, name: str, target: str) -> None:
        self.name = name
        module_name, sep, attr_name = target.partition(":")
        if not sep or not module_name or not attr_name:
            raise ProviderError(f"Invalid target '{target}'. Expected 'package.module:function'")
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ProviderError(f"Cannot import module '{module_name}': {exc}") from exc
        func = getattr(module, attr_name, None)
        if func is None:
            raise ProviderError(f"Function '{attr_name}' not found in '{module_name}'")
        if not callable(func):
            raise ProviderError(f"'{target}' is not callable")
        self._func = func
        params = inspect.signature(func).parameters.values()
        self._accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        start = time.perf_counter()
        try:
            extra = dict(params)
            if system is not None:
                extra["system"] = system
            if self._accepts_kwargs and extra:
                result = self._func(prompt, **extra)
            else:
                result = self._func(prompt)
        except Exception as exc:  # noqa: BLE001
            return TargetOutput(text="", error=f"{type(exc).__name__}: {exc}")
        latency_ms = (time.perf_counter() - start) * 1000
        if isinstance(result, TargetOutput):
            return result
        return TargetOutput(text=str(result), latency_ms=latency_ms)
