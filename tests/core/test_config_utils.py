import pytest

from llm_eval_suite.core.config_utils import deep_merge, env_overrides, interpolate_env
from llm_eval_suite.core.errors import ConfigError


def test_deep_merge():
    # Test nested merge
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    override = {"b": {"c": 4}, "e": 5}
    result = deep_merge(base, override)

    assert result == {"a": 1, "b": {"c": 4, "d": 3}, "e": 5}
    # Ensure original dicts are not mutated
    assert base == {"a": 1, "b": {"c": 2, "d": 3}}
    assert override == {"b": {"c": 4}, "e": 5}

    # Test replace non-dict values
    base = {"a": {"x": 1}, "b": 2}
    override = {"a": 3, "b": {"y": 4}}
    result = deep_merge(base, override)

    assert result == {"a": 3, "b": {"y": 4}}

    # Test empty cases
    assert deep_merge({}, {}) == {}
    assert deep_merge({"a": 1}, {}) == {"a": 1}
    assert deep_merge({}, {"a": 1}) == {"a": 1}


def test_interpolate_env():
    # Test string interpolation with present variables
    env = {"API_KEY": "secret123", "PORT": "8080"}
    result = interpolate_env("${API_KEY}", env)
    assert result == "secret123"

    # Test string interpolation with default values
    result = interpolate_env("${MISSING:-default_value}", env)
    assert result == "default_value"

    # Test nested dict interpolation
    data = {"api_key": "${API_KEY}", "port": "${PORT}"}
    result = interpolate_env(data, env)
    assert result == {"api_key": "secret123", "port": "8080"}

    # Test list interpolation
    data = ["${API_KEY}", {"port": "${PORT}"}]
    result = interpolate_env(data, env)
    assert result == ["secret123", {"port": "8080"}]

    # Test non-string scalars unchanged
    data = 42
    result = interpolate_env(data, env)
    assert result == 42

    data = True
    result = interpolate_env(data, env)
    assert result is True

    # Test missing variable without default raises ConfigError
    with pytest.raises(ConfigError) as exc_info:
        interpolate_env("${MISSING}", env)

    assert "environment variable MISSING is not set" in str(exc_info.value)
    assert exc_info.value.key_path == ""

    # Test missing variable with default works
    result = interpolate_env("${MISSING:-default}", env)
    assert result == "default"

    # Test path reporting for nested structures
    data = {"server": {"api_key": "${API_KEY}"}}
    with pytest.raises(ConfigError) as exc_info:
        interpolate_env(data, {}, _path="providers.my-server")

    assert exc_info.value.key_path == "providers.my-server.server.api_key"


def test_env_overrides():
    # Test basic functionality
    env = {"LES_RUNNER__CONCURRENCY": "8"}
    result = env_overrides(env)
    assert result == {"runner": {"concurrency": 8}}

    # Test boolean parsing
    env = {"LES_TEST_BOOL": "true"}
    result = env_overrides(env)
    assert result == {"test": {"bool": True}}

    # Test string parsing
    env = {"LES_TEST_STRING": "hello"}
    result = env_overrides(env)
    assert result == {"test": {"string": "hello"}}

    # Test multiple variables merging into same parent
    env = {"LES_DATABASE__HOST": "localhost", "LES_DATABASE__PORT": "5432"}
    result = env_overrides(env)
    assert result == {"database": {"host": "localhost", "port": 5432}}

    # Test ignoring unrelated variables
    env = {"OTHER_VAR": "value", "LES_TEST": "1"}
    result = env_overrides(env)
    assert result == {"test": 1}

    # Test with custom prefix
    env = {"CUSTOM_PREFIX_TEST": "value"}
    result = env_overrides(env, prefix="CUSTOM_PREFIX_")
    assert result == {"test": "value"}

    # Test ignoring vars that are just the prefix
    env = {"LES_": "value"}
    result = env_overrides(env)
    assert result == {}

    # Test YAML parsing failure keeps raw string
    env = {"LES_TEST": "not_a_yaml_value"}
    result = env_overrides(env)
    assert result == {"test": "not_a_yaml_value"}


def test_interpolate_env_in_list():
    # Test that list items are processed with correct path reporting
    env = {"API_KEY": "secret123"}

    data = ["${API_KEY}", {"nested": "${API_KEY}"}]

    result = interpolate_env(data, env)
    assert result == ["secret123", {"nested": "secret123"}]


def test_deep_merge_no_mutation():
    # Ensure that the original dictionaries are not mutated
    base = {"a": 1, "b": {"c": 2}}
    override = {"b": {"d": 3}}

    original_base = {"a": 1, "b": {"c": 2}}
    original_override = {"b": {"d": 3}}

    result = deep_merge(base, override)

    assert base == original_base
    assert override == original_override
    assert result == {"a": 1, "b": {"c": 2, "d": 3}}


def test_interpolate_env_no_mutation():
    # Test that input data is not mutated
    original_data = {"api_key": "${API_KEY}"}
    env = {"API_KEY": "secret123"}

    result = interpolate_env(original_data, env)

    assert original_data == {"api_key": "${API_KEY}"}
    assert result == {"api_key": "secret123"}


def test_env_overrides_no_mutation():
    # Test that input env is not mutated
    original_env = {"LES_TEST": "value"}

    result = env_overrides(original_env)

    assert original_env == {"LES_TEST": "value"}
    assert result == {"test": "value"}
