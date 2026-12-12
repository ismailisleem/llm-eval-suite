"""Minimal JSONPath subset: ``$``, ``.key``, ``['key']`` and ``[N]``."""

import re
from typing import Any

from llm_eval_suite.core.errors import ProviderError

_TOKEN = re.compile(r"""\.([A-Za-z_][\w-]*)|\['([^']*)'\]|\["([^"]*)"\]|\[(\d+)\]""")


def _parse(path: str) -> list[str | int]:
    if not path.startswith("$"):
        raise ProviderError(f"Invalid path '{path}': must start with '$'")
    steps: list[str | int] = []
    pos = 1
    while pos < len(path):
        match = _TOKEN.match(path, pos)
        if match is None:
            raise ProviderError(f"Invalid path '{path}': unexpected input at position {pos}")
        key = match.group(1) or match.group(2) or match.group(3)
        steps.append(int(match.group(4)) if match.group(4) is not None else key or "")
        pos = match.end()
    return steps


def extract(data: Any, path: str) -> Any:
    """Return the value at ``path`` in ``data`` or raise ProviderError."""
    current = data
    for step in _parse(path):
        if isinstance(step, int):
            if not isinstance(current, list) or step >= len(current):
                raise ProviderError(f"Path '{path}' not found")
            current = current[step]
        else:
            if not isinstance(current, dict) or step not in current:
                raise ProviderError(f"Path '{path}' not found")
            current = current[step]
    return current
