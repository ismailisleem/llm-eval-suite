from typing import Any, Literal

from pydantic import BaseModel, ValidationError, field_validator, model_validator

from llm_eval_suite.core.errors import ConfigError


class ProviderConfig(BaseModel):
    type: str
    options: dict[str, Any] = {}

    @model_validator(mode="before")
    @classmethod
    def move_extra_keys_to_options(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Define the expected keys for provider config
            expected_keys = {"type", "options"}

            # Extract extra keys that are not in expected_keys
            extra_keys = {k: v for k, v in data.items() if k not in expected_keys}

            # Remove extra keys from the main dict
            clean_data = {k: v for k, v in data.items() if k in expected_keys}

            # If there are no existing options, create empty one
            if "options" not in clean_data:
                clean_data["options"] = {}

            # Add extra keys to options (but explicit options should win)
            # We need to merge them properly - extra keys go first, then explicit options override
            merged_options = extra_keys.copy()
            merged_options.update(clean_data.get("options", {}))
            clean_data["options"] = merged_options

            return clean_data
        return data


class ModelConfig(BaseModel):
    provider: str
    model: str
    kind: Literal["chat", "embedding"] = "chat"
    params: dict[str, Any] = {}


class DefaultsConfig(BaseModel):
    target: str | None = None
    judge: str | None = None
    embedding: str | None = None


class RunnerConfig(BaseModel):
    concurrency: int = 4
    timeout_s: float = 60.0
    retries: int = 2

    @field_validator("concurrency")
    @classmethod
    def validate_concurrency(cls, v: int) -> int:
        if v < 1:
            raise ConfigError("Concurrency must be at least 1", key_path="runner.concurrency")
        return v

    @field_validator("timeout_s")
    @classmethod
    def validate_timeout_s(cls, v: float) -> float:
        if v <= 0:
            raise ConfigError("Timeout must be greater than 0", key_path="runner.timeout_s")
        return v

    @field_validator("retries")
    @classmethod
    def validate_retries(cls, v: int) -> int:
        if v < 0:
            raise ConfigError("Retries must be non-negative", key_path="runner.retries")
        return v


class StorageConfig(BaseModel):
    type: str = "sqlite"
    path: str = "./.les/results.db"
    options: dict[str, Any] = {}

    @model_validator(mode="before")
    @classmethod
    def move_extra_keys_to_options(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Define the expected keys for storage config
            expected_keys = {"type", "path", "options"}

            # Extract extra keys that are not in expected_keys
            extra_keys = {k: v for k, v in data.items() if k not in expected_keys}

            # Remove extra keys from the main dict
            clean_data = {k: v for k, v in data.items() if k in expected_keys}

            # If there are no existing options, create empty one
            if "options" not in clean_data:
                clean_data["options"] = {}

            # Add extra keys to options (but explicit options should win)
            merged_options = extra_keys.copy()
            merged_options.update(clean_data.get("options", {}))
            clean_data["options"] = merged_options

            return clean_data
        return data


class Config(BaseModel):
    providers: dict[str, ProviderConfig] = {}
    models: dict[str, ModelConfig] = {}
    defaults: DefaultsConfig = DefaultsConfig()
    evaluators: dict[str, dict[str, Any]] = {}
    storage: StorageConfig = StorageConfig()
    runner: RunnerConfig = RunnerConfig()

    model_config = {"extra": "forbid"}


def validate_references(config: Config) -> None:
    """Validate that all references in the config are valid."""
    # Check that all models' providers exist
    for name, model in config.models.items():
        if model.provider not in config.providers:
            raise ConfigError(
                f"Model '{name}' references unknown provider '{model.provider}'",
                key_path=f"models.{name}.provider",
            )

    # Check that defaults reference existing models
    if config.defaults.target and config.defaults.target not in config.models:
        raise ConfigError(
            f"Default target '{config.defaults.target}' does not reference a known model",
            key_path="defaults.target",
        )

    if config.defaults.judge and config.defaults.judge not in config.models:
        raise ConfigError(
            f"Default judge '{config.defaults.judge}' does not reference a known model",
            key_path="defaults.judge",
        )

    if config.defaults.embedding and config.defaults.embedding not in config.models:
        raise ConfigError(
            f"Default embedding '{config.defaults.embedding}' does not reference a known model",
            key_path="defaults.embedding",
        )


def config_from_dict(data: dict[str, Any]) -> Config:
    """Build Config from dictionary, validating references."""
    try:
        config = Config.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        loc = ".".join(str(part) for part in first.get("loc", ()))
        raise ConfigError(str(first.get("msg", "Validation error")), key_path=loc or None) from e
    validate_references(config)
    return config
