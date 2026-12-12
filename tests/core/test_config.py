import pytest

from llm_eval_suite.core.config import (
    Config,
    DefaultsConfig,
    ModelConfig,
    ProviderConfig,
    RunnerConfig,
    StorageConfig,
    config_from_dict,
)
from llm_eval_suite.core.errors import ConfigError


def test_provider_config_defaults():
    """Test that ProviderConfig works with default values."""
    provider = ProviderConfig(type="openai")
    assert provider.type == "openai"
    assert provider.options == {}


def test_provider_config_extra_keys_moved_to_options():
    """Test that extra keys are moved into options."""
    provider = ProviderConfig(type="openai", base_url="https://api.openai.com", api_key="secret")
    assert provider.type == "openai"
    assert provider.options == {"base_url": "https://api.openai.com", "api_key": "secret"}


def test_provider_config_explicit_options_preserved():
    """Test that explicit options are preserved and merged with extra keys."""
    provider = ProviderConfig(
        type="openai", base_url="https://api.openai.com", api_key="secret", options={"timeout": 30}
    )
    assert provider.type == "openai"
    assert provider.options == {
        "base_url": "https://api.openai.com",
        "api_key": "secret",
        "timeout": 30,
    }


def test_provider_config_explicit_options_win():
    """Test that explicit options win over extra keys."""
    provider = ProviderConfig(
        type="openai",
        base_url="https://api.openai.com",
        api_key="secret",
        options={"base_url": "https://custom.api.com"},
    )
    assert provider.type == "openai"
    assert provider.options == {"base_url": "https://custom.api.com", "api_key": "secret"}


def test_model_config_defaults():
    """Test that ModelConfig works with default values."""
    model = ModelConfig(provider="openai", model="gpt-4")
    assert model.provider == "openai"
    assert model.model == "gpt-4"
    assert model.kind == "chat"
    assert model.params == {}


def test_model_config_with_all_fields():
    """Test that ModelConfig works with all fields specified."""
    model = ModelConfig(
        provider="openai", model="gpt-4", kind="embedding", params={"temperature": 0.7}
    )
    assert model.provider == "openai"
    assert model.model == "gpt-4"
    assert model.kind == "embedding"
    assert model.params == {"temperature": 0.7}


def test_defaults_config_defaults():
    """Test that DefaultsConfig works with default values."""
    defaults = DefaultsConfig()
    assert defaults.target is None
    assert defaults.judge is None
    assert defaults.embedding is None


def test_defaults_config_with_values():
    """Test that DefaultsConfig works with specified values."""
    defaults = DefaultsConfig(target="gpt-4", judge="gpt-3.5")
    assert defaults.target == "gpt-4"
    assert defaults.judge == "gpt-3.5"
    assert defaults.embedding is None


def test_runner_config_defaults():
    """Test that RunnerConfig works with default values."""
    runner = RunnerConfig()
    assert runner.concurrency == 4
    assert runner.timeout_s == 60.0
    assert runner.retries == 2


def test_runner_config_validation_concurrency():
    """Test that RunnerConfig validates concurrency."""
    with pytest.raises(ConfigError) as exc_info:
        RunnerConfig(concurrency=0)
    assert exc_info.value.key_path == "runner.concurrency"


def test_runner_config_validation_timeout_s():
    """Test that RunnerConfig validates timeout_s."""
    with pytest.raises(ConfigError) as exc_info:
        RunnerConfig(timeout_s=0)
    assert exc_info.value.key_path == "runner.timeout_s"

    with pytest.raises(ConfigError) as exc_info:
        RunnerConfig(timeout_s=-1)
    assert exc_info.value.key_path == "runner.timeout_s"


def test_runner_config_validation_retries():
    """Test that RunnerConfig validates retries."""
    with pytest.raises(ConfigError) as exc_info:
        RunnerConfig(retries=-1)
    assert exc_info.value.key_path == "runner.retries"


def test_storage_config_defaults():
    """Test that StorageConfig works with default values."""
    storage = StorageConfig()
    assert storage.type == "sqlite"
    assert storage.path == "./.les/results.db"
    assert storage.options == {}


def test_storage_config_extra_keys_moved_to_options():
    """Test that extra keys are moved into options for StorageConfig."""
    storage = StorageConfig(type="postgresql", host="localhost", port=5432)
    assert storage.type == "postgresql"
    assert storage.options == {"host": "localhost", "port": 5432}


def test_storage_config_explicit_options_preserved():
    """Test that explicit options are preserved and merged with extra keys for StorageConfig."""
    storage = StorageConfig(type="postgresql", host="localhost", port=5432, options={"timeout": 30})
    assert storage.type == "postgresql"
    assert storage.options == {"host": "localhost", "port": 5432, "timeout": 30}


def test_storage_config_explicit_options_win():
    """Test that explicit options win over extra keys for StorageConfig."""
    storage = StorageConfig(
        type="postgresql", host="localhost", port=5432, options={"host": "custom.host.com"}
    )
    assert storage.type == "postgresql"
    assert storage.options == {"host": "custom.host.com", "port": 5432}


def test_config_defaults():
    """Test that Config works with default values."""
    config = Config(storage=StorageConfig())
    assert config.providers == {}
    assert config.models == {}
    assert config.defaults == DefaultsConfig()
    assert config.evaluators == {}
    assert config.runner == RunnerConfig()
    assert config.storage == StorageConfig()


def test_config_with_valid_full_example():
    """Test that a valid full configuration works."""
    data = {
        "providers": {"openai": {"type": "openai", "api_key": "sk-1234567890"}},
        "models": {"gpt-4": {"provider": "openai", "model": "gpt-4"}},
        "defaults": {"target": "gpt-4"},
        "storage": {"type": "sqlite", "path": "./test.db"},
        "runner": {"concurrency": 2, "timeout_s": 30.0, "retries": 1},
    }

    config = config_from_dict(data)
    assert config.providers["openai"].type == "openai"
    assert config.models["gpt-4"].provider == "openai"
    assert config.defaults.target == "gpt-4"
    assert config.storage.path == "./test.db"
    assert config.runner.concurrency == 2


def test_config_unknown_model_provider():
    """Test that Config raises error for unknown model provider."""
    data = {
        "providers": {},
        "models": {"gpt-4": {"provider": "unknown-provider", "model": "gpt-4"}},
        "storage": {"type": "sqlite"},
    }

    with pytest.raises(ConfigError) as exc_info:
        config_from_dict(data)
    assert exc_info.value.key_path == "models.gpt-4.provider"


def test_config_default_naming_unknown_model():
    """Test that Config raises error for default naming unknown model."""
    data = {
        "providers": {"openai": {"type": "openai"}},
        "models": {"gpt-4": {"provider": "openai", "model": "gpt-4"}},
        "defaults": {"judge": "non-existent-model"},
        "storage": {"type": "sqlite"},
    }

    with pytest.raises(ConfigError) as exc_info:
        config_from_dict(data)
    assert exc_info.value.key_path == "defaults.judge"


def test_config_unknown_top_level_key():
    """Test that Config rejects unknown top-level keys."""
    data = {"providers": {}, "models": {}, "storage": {"type": "sqlite"}, "unknown_key": "value"}

    with pytest.raises(ConfigError):
        config_from_dict(data)
    # This should raise a validation error, but we can't easily predict the exact key path
    # The important thing is that it raises an error


def test_config_adding_new_local_model():
    """Test that adding a new local model works through dict config."""
    data = {
        "providers": {"local": {"type": "local", "base_url": "http://localhost:8000"}},
        "models": {"local-model": {"provider": "local", "model": "test-model"}},
        "storage": {"type": "sqlite"},
    }

    config = config_from_dict(data)
    assert config.models["local-model"].provider == "local"
    assert config.providers["local"].options["base_url"] == "http://localhost:8000"


def test_config_from_dict_validation_error():
    """Test that config_from_dict converts pydantic ValidationError to ConfigError."""
    data = {
        "providers": {},
        "models": {},
        "storage": {
            "type": "sqlite",
            "path": 123,  # Invalid type
        },
    }

    with pytest.raises(ConfigError) as exc_info:
        config_from_dict(data)
    assert exc_info.value.key_path == "storage.path"
