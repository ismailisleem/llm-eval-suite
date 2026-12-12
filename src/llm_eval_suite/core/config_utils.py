from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from llm_eval_suite.core.errors import ConfigError

# Pattern to match ${VAR} or ${VAR:-default}
ENV_VAR_PATTERN = re.compile(r"\$\{([^}:]+)(?::-(.*?))?\}")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Deep merge two dictionaries.

    Args:
        base: The base dictionary to merge into
        override: The dictionary with values that should override base values

    Returns:
        A new dictionary with merged values, preserving original structures
    """
    # Create a deep copy of the base dict to avoid mutation
    result = {}
    for key, value in base.items():
        if key in override:
            if isinstance(value, dict) and isinstance(override[key], dict):
                # Recursively merge nested dictionaries
                result[key] = deep_merge(value, override[key])
            else:
                # Override with the new value
                result[key] = override[key]
        else:
            # Keep the original value from base
            result[key] = value

    # Add keys that are only in override
    for key, value in override.items():
        if key not in base:
            result[key] = value

    return result


def interpolate_env(data: Any, env: Mapping[str, str], _path: str = "") -> Any:
    """
    Recursively interpolate environment variables in data structures.

    Args:
        data: The data structure to process (dict, list, or scalar)
        env: Environment variables mapping
        _path: Internal path for error reporting

    Returns:
        Data with environment variables interpolated

    Raises:
        ConfigError: If an environment variable is required but not set
    """
    if isinstance(data, dict):
        result_dict: dict[str, Any] = {}
        for key, value in data.items():
            new_path = f"{_path}.{key}" if _path else key
            result_dict[key] = interpolate_env(value, env, new_path)
        return result_dict
    elif isinstance(data, list):
        result_list: list[Any] = []
        for i, item in enumerate(data):
            new_path = f"{_path}[{i}]"
            result_list.append(interpolate_env(item, env, new_path))
        return result_list
    elif isinstance(data, str):
        # Process environment variable interpolation in strings
        def replace_var(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_value = match.group(2)

            if var_name in env:
                return env[var_name]
            elif default_value is not None:
                return default_value
            else:
                raise ConfigError(f"environment variable {var_name} is not set", key_path=_path)

        return ENV_VAR_PATTERN.sub(replace_var, data)
    else:
        # Return non-string scalars unchanged
        return data


def _parse_env_value(value: str) -> Any:
    """JSON scalars/lists become typed values; everything else (keys, ids, 0123) stays text."""
    try:
        return json.loads(value)
    except ValueError:
        return value


def env_overrides(env: Mapping[str, str], prefix: str = "LES_") -> dict[str, Any]:
    """Convert ``LES_A__B=value`` variables into a nested dict ``{"a": {"b": value}}``.

    A name without ``__`` is split on single underscores (``LES_TEST_BOOL`` -> test.bool).
    """
    result: dict[str, Any] = {}
    for key, value in env.items():
        if not prefix or not key.startswith(prefix) or key == prefix:
            continue
        parts = [p.lower() for p in key[len(prefix) :].split("__") if p]
        if len(parts) == 1:
            parts = [p for p in parts[0].split("_") if p]
        if not parts:
            continue
        current = result
        for part in parts[:-1]:
            child = current.setdefault(part, {})
            if not isinstance(child, dict):
                child = current[part] = {}
            current = child
        current[parts[-1]] = _parse_env_value(value)
    return result
