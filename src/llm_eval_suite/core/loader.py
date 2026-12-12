from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from llm_eval_suite.core.config import Config, config_from_dict
from llm_eval_suite.core.config_utils import deep_merge, env_overrides, interpolate_env
from llm_eval_suite.core.errors import ConfigError

DEFAULT_USER_CONFIG = Path("~/.config/llm-eval-suite/config.yaml").expanduser()
DEFAULT_PROJECT_CONFIG = Path("llm-eval.yaml")


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file and return its content as a dictionary.

    Args:
        path: Path to the YAML file

    Returns:
        Dictionary containing the YAML content

    Raises:
        ConfigError: If the file doesn't exist, is not a mapping, or has invalid YAML
    """
    if not path.exists():
        raise ConfigError(f"{path}: file does not exist")

    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
    except OSError as e:
        raise ConfigError(f"failed to read {path}: {e}") from e

    # Handle empty file
    if not content.strip():
        return {}

    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e

    # Check that top level is a mapping
    if data is not None and not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")

    return data or {}


def load_config(
    project_path: Path | None = None,
    user_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Load configuration from multiple sources with proper precedence.

    Layers (in order of precedence):
    1. Built-in defaults (empty dict)
    2. User file (user_path or DEFAULT_USER_CONFIG, skipped silently if missing)
    3. Project file (project_path or DEFAULT_PROJECT_CONFIG, raises ConfigError if explicitly passed but missing)
    4. Environment overrides (env_overrides(env))
    5. Explicit overrides

    Args:
        project_path: Path to project config file
        user_path: Path to user config file
        env: Environment variables mapping
        overrides: Explicit override values

    Returns:
        Config object with merged configuration

    Raises:
        ConfigError: If project file is explicitly specified but doesn't exist, or if environment interpolation fails
    """
    if env is None:
        import os

        env = os.environ

    # Start with built-in defaults
    config_data: dict[str, Any] = {}

    # Load user config if it exists
    if user_path is not None:
        user_config_path = user_path
    else:
        user_config_path = DEFAULT_USER_CONFIG

    if user_config_path.exists():
        user_data = read_yaml(user_config_path)
        user_data = interpolate_env(user_data, env)
        config_data = deep_merge(config_data, user_data)

    # Load project config
    if project_path is not None:
        project_config_path = project_path
    else:
        project_config_path = DEFAULT_PROJECT_CONFIG

    if project_config_path.exists():
        project_data = read_yaml(project_config_path)
        project_data = interpolate_env(project_data, env)
        config_data = deep_merge(config_data, project_data)
    elif project_path is not None:
        # If project_path was explicitly provided but file doesn't exist, raise error
        raise ConfigError(f"project config {project_config_path} does not exist")

    # Apply environment overrides
    env_overrides_data = {
        key: value for key, value in env_overrides(env).items() if key in Config.model_fields
    }
    config_data = deep_merge(config_data, env_overrides_data)

    # Apply explicit overrides
    if overrides:
        config_data = deep_merge(config_data, overrides)

    return config_from_dict(config_data)
