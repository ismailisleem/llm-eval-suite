import os
from pathlib import Path
from unittest.mock import patch

import pytest

from llm_eval_suite.core.config import Config
from llm_eval_suite.core.errors import ConfigError
from llm_eval_suite.core.loader import (
    load_config,
    read_yaml,
)


def test_read_yaml_empty_file(tmp_path):
    """Test reading an empty YAML file."""
    file_path = tmp_path / "empty.yaml"
    file_path.write_text("")

    result = read_yaml(file_path)
    assert result == {}


def test_read_yaml_valid_mapping(tmp_path):
    """Test reading a valid YAML mapping."""
    file_path = tmp_path / "valid.yaml"
    file_path.write_text("key: value\nnested:\n  subkey: subvalue")

    result = read_yaml(file_path)
    assert result == {"key": "value", "nested": {"subkey": "subvalue"}}


def test_read_yaml_invalid_yaml(tmp_path):
    """Test reading invalid YAML raises ConfigError."""
    file_path = tmp_path / "invalid.yaml"
    file_path.write_text("key: [unclosed list")

    with pytest.raises(ConfigError) as exc_info:
        read_yaml(file_path)

    assert "invalid YAML" in str(exc_info.value)


def test_read_yaml_non_mapping(tmp_path):
    """Test reading YAML with non-mapping top level raises ConfigError."""
    file_path = tmp_path / "non_mapping.yaml"
    file_path.write_text("['list', 'of', 'strings']")

    with pytest.raises(ConfigError) as exc_info:
        read_yaml(file_path)

    assert "top level must be a mapping" in str(exc_info.value)


def test_read_yaml_missing_file():
    """Test reading a non-existent file raises ConfigError."""
    file_path = Path("/non/existent/file.yaml")

    with pytest.raises(ConfigError) as exc_info:
        read_yaml(file_path)

    assert "file does not exist" in str(exc_info.value)


def test_load_config_defaults(tmp_path, monkeypatch):
    """Test loading config with defaults only."""
    # Ensure no config files exist
    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", tmp_path / "user.yaml")
    monkeypatch.setattr(
        "llm_eval_suite.core.loader.DEFAULT_PROJECT_CONFIG", tmp_path / "project.yaml"
    )

    config = load_config()
    assert isinstance(config, Config)


def test_load_config_user_file(tmp_path, monkeypatch):
    """Test loading config with user file."""
    user_file = tmp_path / "user.yaml"
    user_file.write_text("runner:\n  concurrency: 4\n")

    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", user_file)
    monkeypatch.setattr(
        "llm_eval_suite.core.loader.DEFAULT_PROJECT_CONFIG", tmp_path / "project.yaml"
    )

    config = load_config()
    assert config.runner.concurrency == 4


def test_load_config_project_file(tmp_path, monkeypatch):
    """Test loading config with project file."""
    project_file = tmp_path / "project.yaml"
    project_file.write_text("runner:\n  concurrency: 8\n")

    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_PROJECT_CONFIG", project_file)
    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", tmp_path / "user.yaml")

    config = load_config()
    assert config.runner.concurrency == 8


def test_load_config_precedence(tmp_path, monkeypatch):
    """Test that precedence order works: user < project < env < overrides."""
    # User config
    user_file = tmp_path / "user.yaml"
    user_file.write_text("runner:\n  concurrency: 2")

    # Project config
    project_file = tmp_path / "project.yaml"
    project_file.write_text("runner:\n  concurrency: 4")

    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", user_file)
    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_PROJECT_CONFIG", project_file)

    # Mock env with higher value
    with patch.dict(os.environ, {"LES_RUNNER__CONCURRENCY": "6"}):
        config = load_config()
        assert config.runner.concurrency == 6  # Should come from env

    # Test with overrides (highest precedence)
    config = load_config(overrides={"runner": {"concurrency": 10}})
    assert config.runner.concurrency == 10


def test_load_config_env_interpolation(tmp_path, monkeypatch):
    """Test environment variable interpolation in YAML files."""
    user_file = tmp_path / "user.yaml"
    user_file.write_text("runner:\n  concurrency: ${CONCURRENCY:-4}")

    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", user_file)
    monkeypatch.setattr(
        "llm_eval_suite.core.loader.DEFAULT_PROJECT_CONFIG", tmp_path / "project.yaml"
    )

    with patch.dict(os.environ, {"CONCURRENCY": "8"}):
        config = load_config()
        assert config.runner.concurrency == 8


def test_load_config_env_interpolation_missing_var(tmp_path, monkeypatch):
    """Test that missing environment variables raise ConfigError."""
    user_file = tmp_path / "user.yaml"
    user_file.write_text("runner:\n  concurrency: ${MISSING_VAR}")

    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", user_file)
    monkeypatch.setattr(
        "llm_eval_suite.core.loader.DEFAULT_PROJECT_CONFIG", tmp_path / "project.yaml"
    )

    with patch.dict(os.environ, {}):
        with pytest.raises(ConfigError) as exc_info:
            load_config()

        assert "MISSING_VAR" in str(exc_info.value)


def test_load_config_explicit_project_path(tmp_path):
    """Test explicitly specifying project config path."""
    project_file = tmp_path / "explicit.yaml"
    project_file.write_text("runner:\n  concurrency: 12")

    config = load_config(project_path=project_file)
    assert config.runner.concurrency == 12


def test_load_config_explicit_project_path_missing(tmp_path):
    """Test explicitly specifying non-existent project config path raises ConfigError."""
    missing_file = tmp_path / "missing.yaml"

    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=missing_file)

    assert "does not exist" in str(exc_info.value)


def test_load_config_explicit_user_path(tmp_path, monkeypatch):
    """Test explicitly specifying user config path."""
    user_file = tmp_path / "explicit_user.yaml"
    user_file.write_text("runner:\n  concurrency: 16")

    # Mock the default to ensure we use our explicit path
    monkeypatch.setattr(
        "llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", tmp_path / "default_user.yaml"
    )

    config = load_config(user_path=user_file)
    assert config.runner.concurrency == 16


def test_load_config_cross_layer_reference(tmp_path, monkeypatch):
    """Test that references across layers work (e.g., model from project file with provider from user file)."""
    # User config defines a provider
    user_file = tmp_path / "user.yaml"
    user_file.write_text("providers:\n  openai:\n    type: openai_compat\n    api_key: test-key\n")

    # Project config references the provider
    project_file = tmp_path / "project.yaml"
    project_file.write_text("models:\n  gpt:\n    provider: openai\n    model: gpt-4o\n")

    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", user_file)
    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_PROJECT_CONFIG", project_file)

    config = load_config()
    # Should be able to access the merged configuration
    assert config.models["gpt"].provider == "openai"
    assert config.providers["openai"].options["api_key"] == "test-key"


def test_load_config_override_types(tmp_path, monkeypatch):
    """Test that override types are properly handled."""
    project_file = tmp_path / "project.yaml"
    project_file.write_text("runner:\n  concurrency: 4")

    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_PROJECT_CONFIG", project_file)
    monkeypatch.setattr("llm_eval_suite.core.loader.DEFAULT_USER_CONFIG", tmp_path / "user.yaml")

    # Test with integer override
    config = load_config(overrides={"runner": {"concurrency": 8}})
    assert config.runner.concurrency == 8

    # Env var values are parsed to ints
    config = load_config(env={"LES_RUNNER__CONCURRENCY": "6"})
    assert config.runner.concurrency == 6
