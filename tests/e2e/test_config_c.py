import pytest

from llm_eval_suite.core.errors import ConfigError
from llm_eval_suite.core.loader import load_config


@pytest.fixture
def tmp_path(tmp_path_factory):
    return tmp_path_factory.mktemp("test_llm_eval_suite")


# REQ: R-CFG-04
def test_valid_new_model(tmp_path):
    config_content = """
    providers:
      local:
        type: ollama
        base_url: http://localhost:11434
    models:
      new-model:
        provider: local
        model: new-model-v1
    defaults:
      target: new-model
    runner:
      concurrency: 4
    """
    config_path = tmp_path / "valid_new_model.yaml"
    config_path.write_text(config_content)

    config = load_config(user_path=config_path, project_path=None)
    assert config.models["new-model"].provider == "local"
    assert config.defaults.target == "new-model"


# REQ: R-CFG-04
def test_unknown_provider_raises_config_error(tmp_path):
    config_content = """
    providers:
      local:
        type: ollama
    models:
      test-model:
        provider: nonexistent
        model: test-model-v1
    defaults:
      target: test-model
    runner:
      concurrency: 4
    """
    config_path = tmp_path / "unknown_provider.yaml"
    config_path.write_text(config_content)

    with pytest.raises(ConfigError) as exc_info:
        load_config(user_path=config_path, project_path=None)
    assert "models.test-model.provider" in str(exc_info.value)


# REQ: R-CFG-04
def test_unknown_model_raises_config_error(tmp_path):
    config_content = """
    providers:
      local:
        type: ollama
        base_url: http://localhost:11434
    models:
      qwen:
        provider: local
        model: qwen3-coder:30b
    defaults:
      target: missing-model
    runner:
      concurrency: 4
    """
    config_path = tmp_path / "unknown_model.yaml"
    config_path.write_text(config_content)

    with pytest.raises(ConfigError) as exc_info:
        load_config(user_path=config_path, project_path=None)
    assert "defaults.target" in str(exc_info.value)


# REQ: R-CFG-05
def test_invalid_concurrency_raises_config_error(tmp_path):
    config_content = """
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
      concurrency: 0
    """
    config_path = tmp_path / "invalid_concurrency.yaml"
    config_path.write_text(config_content)

    with pytest.raises(ConfigError) as exc_info:
        load_config(user_path=config_path, project_path=None)
    assert "runner.concurrency" in str(exc_info.value)


# REQ: R-CFG-05
def test_valid_runner_configuration(tmp_path):
    config_content = """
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
    """
    config_path = tmp_path / "valid_runner.yaml"
    config_path.write_text(config_content)

    config = load_config(user_path=config_path, project_path=None)
    assert config.runner.concurrency == 4


# REQ: R-CFG-05
def test_invalid_timeout_raises_config_error(tmp_path):
    config_content = """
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
      timeout_s: -1
    """
    config_path = tmp_path / "invalid_timeout.yaml"
    config_path.write_text(config_content)

    with pytest.raises(ConfigError) as exc_info:
        load_config(user_path=config_path, project_path=None)
    assert "runner.timeout" in str(exc_info.value)


# REQ: R-CFG-05
def test_invalid_runner_concurrency_raises_config_error(tmp_path):
    config_content = """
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
      concurrency: -1
    """
    config_path = tmp_path / "invalid_runner_concurrency.yaml"
    config_path.write_text(config_content)

    with pytest.raises(ConfigError) as exc_info:
        load_config(user_path=config_path, project_path=None)
    assert "runner.concurrency" in str(exc_info.value)
