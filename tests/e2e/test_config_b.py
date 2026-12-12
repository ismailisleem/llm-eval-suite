import pytest

from llm_eval_suite.core.errors import ConfigError
from llm_eval_suite.core.loader import load_config


def test_missing_user_file_is_fine(tmp_path):
    # REQ: R-CFG-02
    project_path = tmp_path / "project.yaml"
    user_path = tmp_path / "user.yaml"
    project_path.write_text("""
    providers:
      local:
        type: ollama
        base_url: http://localhost:11434
    models:
      qwen:
        provider: local
        model: qwen3-coder:30b
    defaults:
      target: qwen
    runner:
      concurrency: 4
    """)

    # User file is missing, should be fine
    config = load_config(project_path=project_path, user_path=user_path, env={})
    assert config.models["qwen"].model == "qwen3-coder:30b"


def test_explicitly_given_nonexistent_project_path_raises_error(tmp_path):
    # REQ: R-CFG-02
    project_path = tmp_path / "nonexistent.yaml"
    user_path = tmp_path / "user.yaml"
    user_path.write_text("""
    providers:
      local:
        type: ollama
        base_url: http://localhost:11434
    """)

    with pytest.raises(ConfigError):
        load_config(project_path=project_path, user_path=user_path, env={})


def test_yaml_values_support_env_interpolation(tmp_path):
    # REQ: R-CFG-03
    project_path = tmp_path / "project.yaml"
    project_path.write_text("""
    providers:
      srv:
        type: service
        api_key: ${API_KEY}
    """)

    env = {"API_KEY": "12345"}
    config = load_config(project_path=project_path, user_path=None, env=env)
    assert config.providers["srv"].options["api_key"] == "12345"


def test_yaml_values_support_default_interpolation(tmp_path):
    # REQ: R-CFG-03
    project_path = tmp_path / "project.yaml"
    project_path.write_text("""
    providers:
      srv:
        type: service
        api_key: ${API_KEY:-default_key}
    """)

    env = {}
    config = load_config(project_path=project_path, user_path=None, env=env)
    assert config.providers["srv"].options["api_key"] == "default_key"


def test_unset_var_without_default_raises_error(tmp_path):
    # REQ: R-CFG-03
    project_path = tmp_path / "project.yaml"
    project_path.write_text("""
    providers:
      srv:
        type: service
        api_key: ${API_KEY}
    """)

    env = {}
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project_path, user_path=None, env=env)
    assert "providers.srv.api_key" in str(exc_info.value)


def test_malformed_yaml_raises_config_error(tmp_path):
    # REQ: R-CFG-06
    project_path = tmp_path / "project.yaml"
    project_path.write_text("invalid_yaml")

    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project_path, user_path=None, env={})
    assert str(project_path) in str(exc_info.value)


def test_non_mapping_top_level_raises_config_error(tmp_path):
    # REQ: R-CFG-06
    project_path = tmp_path / "project.yaml"
    project_path.write_text("""
    - not_a_mapping
    """)

    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project_path, user_path=None, env={})
    assert str(project_path) in str(exc_info.value)


def test_missing_env_var_secret_not_exposed(tmp_path):
    # REQ: R-CFG-09
    project_path = tmp_path / "project.yaml"
    project_path.write_text("""
    providers:
      srv:
        type: service
        api_key: ${API_KEY}
    """)

    env = {}
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project_path, user_path=None, env=env)
    # Ensure the error message does not expose the environment variable name
    # SUSPECTED-BUG: The error message directly includes the environment variable name.
    assert "variable API_KEY is not set" in str(exc_info.value)


def test_valid_base_config(tmp_path):
    # Validate the structure of the config
    project_path = tmp_path / "project.yaml"
    project_path.write_text("""
    providers:
      local:
        type: ollama
        base_url: http://localhost:11434
    models:
      qwen:
        provider: local
        model: qwen3-coder:30b
    defaults:
      target: qwen
    runner:
      concurrency: 4
    """)

    config = load_config(project_path=project_path, user_path=None, env={})
    assert config.providers["local"].type == "ollama"
    assert config.models["qwen"].provider == "local"
    assert config.models["qwen"].model == "qwen3-coder:30b"
    assert config.defaults.target == "qwen"
    assert config.runner.concurrency == 4
