"""End-to-end tests for layered configuration loading (R-CFG-01..03)."""

import copy
import textwrap
from pathlib import Path

import pytest

from llm_eval_suite.core.errors import ConfigError
from llm_eval_suite.core.loader import load_config


def write(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


@pytest.fixture
def empty_project(tmp_path: Path) -> Path:
    return write(tmp_path / "project.yaml", "")


@pytest.fixture
def missing_user(tmp_path: Path) -> Path:
    return tmp_path / "no-such-user.yaml"


# ---------------------------------------------------------------- R-CFG-01


# REQ: R-CFG-01
def test_user_file_value_is_used_when_nothing_overrides_it(tmp_path, empty_project):
    user = write(tmp_path / "user.yaml", "runner:\n  concurrency: 2\n")
    config = load_config(project_path=empty_project, user_path=user, env={})
    assert config.runner.concurrency == 2


# REQ: R-CFG-01
def test_project_file_wins_over_user_file(tmp_path):
    user = write(tmp_path / "user.yaml", "runner:\n  concurrency: 2\n")
    project = write(tmp_path / "project.yaml", "runner:\n  concurrency: 3\n")
    config = load_config(project_path=project, user_path=user, env={})
    assert config.runner.concurrency == 3


# REQ: R-CFG-01
def test_env_var_wins_over_project_file_and_is_typed_int(tmp_path):
    project = write(tmp_path / "project.yaml", "runner:\n  concurrency: 3\n")
    config = load_config(
        project_path=project,
        user_path=tmp_path / "none.yaml",
        env={"LES_RUNNER__CONCURRENCY": "8"},
    )
    assert config.runner.concurrency == 8
    assert isinstance(config.runner.concurrency, int)


# REQ: R-CFG-01
def test_overrides_dict_wins_over_env_var(tmp_path, empty_project):
    config = load_config(
        project_path=empty_project,
        user_path=tmp_path / "none.yaml",
        env={"LES_RUNNER__CONCURRENCY": "8"},
        overrides={"runner": {"concurrency": 9}},
    )
    assert config.runner.concurrency == 9


# REQ: R-CFG-01
def test_full_precedence_chain_each_layer_applies_its_own_key(tmp_path):
    user = write(tmp_path / "user.yaml", "runner:\n  timeout_s: 10\n  concurrency: 1\n")
    project = write(tmp_path / "project.yaml", "runner:\n  concurrency: 3\n  retries: 1\n")
    config = load_config(
        project_path=project,
        user_path=user,
        env={"LES_RUNNER__CONCURRENCY": "8"},
        overrides={"runner": {"retries": 5}},
    )
    assert config.runner.timeout_s == 10
    assert config.runner.concurrency == 8
    assert config.runner.retries == 5


# ---------------------------------------------------------------- R-CFG-02


# REQ: R-CFG-02
def test_missing_user_file_is_fine(tmp_path, empty_project, missing_user):
    config = load_config(project_path=empty_project, user_path=missing_user, env={})
    assert config.runner.concurrency == 4


# REQ: R-CFG-02
def test_explicit_project_path_that_does_not_exist_raises(tmp_path, missing_user):
    with pytest.raises(ConfigError):
        load_config(project_path=tmp_path / "absent.yaml", user_path=missing_user, env={})


# ---------------------------------------------------------------- R-CFG-03


# REQ: R-CFG-03
def test_env_var_interpolated_inside_yaml(tmp_path, missing_user):
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          srv:
            type: openai_compat
            api_key: "${SRV_KEY}"
        """,
    )
    config = load_config(project_path=project, user_path=missing_user, env={"SRV_KEY": "abc123"})
    assert config.providers["srv"].options["api_key"] == "abc123"


# REQ: R-CFG-03
def test_default_used_when_env_var_unset(tmp_path, missing_user):
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          srv:
            type: openai_compat
            api_key: "${SRV_KEY:-fallback}"
        """,
    )
    config = load_config(project_path=project, user_path=missing_user, env={})
    assert config.providers["srv"].options["api_key"] == "fallback"


# REQ: R-CFG-03
def test_env_value_beats_default_when_set(tmp_path, missing_user):
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          srv:
            type: openai_compat
            api_key: "${SRV_KEY:-fallback}"
        """,
    )
    config = load_config(project_path=project, user_path=missing_user, env={"SRV_KEY": "real"})
    assert config.providers["srv"].options["api_key"] == "real"


# REQ: R-CFG-03
def test_unset_var_without_default_raises_with_key_path(tmp_path, missing_user):
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          srv:
            type: openai_compat
            api_key: "${SRV_KEY}"
        """,
    )
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project, user_path=missing_user, env={})
    assert exc_info.value.key_path == "providers.srv.api_key"


# ---------------------------------------------------------------- R-CFG-04


# REQ: R-CFG-04
def test_new_local_and_hosted_models_added_purely_by_config(tmp_path, missing_user):
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          local:
            type: ollama
            base_url: http://localhost:11434
          hosted:
            type: openai_compat
            base_url: https://api.example.invalid/v1
        models:
          llama-local:
            provider: local
            model: llama3
          gpt-hosted:
            provider: hosted
            model: some-model
          embed-local:
            provider: local
            model: nomic-embed
            kind: embedding
        defaults:
          target: llama-local
          judge: gpt-hosted
          embedding: embed-local
        """,
    )
    config = load_config(project_path=project, user_path=missing_user, env={})
    assert config.models["llama-local"].provider == "local"
    assert config.models["gpt-hosted"].model == "some-model"
    assert config.models["embed-local"].kind == "embedding"
    assert config.defaults.target == "llama-local"
    assert config.defaults.judge == "gpt-hosted"
    assert config.defaults.embedding == "embed-local"


# REQ: R-CFG-04
def test_model_with_unknown_provider_raises_key_path(tmp_path, missing_user):
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          real:
            type: ollama
        models:
          bad:
            provider: nope
            model: x
        """,
    )
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project, user_path=missing_user, env={})
    assert exc_info.value.key_path == "models.bad.provider"


# REQ: R-CFG-04
@pytest.mark.parametrize("which", ["target", "judge", "embedding"])
def test_default_naming_unknown_model_raises_key_path(tmp_path, missing_user, which):
    project = write(
        tmp_path / "project.yaml",
        f"""\
        providers:
          real:
            type: ollama
        models:
          known:
            provider: real
            model: m
        defaults:
          {which}: ghost
        """,
    )
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project, user_path=missing_user, env={})
    assert exc_info.value.key_path == f"defaults.{which}"


# ---------------------------------------------------------------- R-CFG-05


# REQ: R-CFG-05
@pytest.mark.parametrize(
    ("yaml_text", "key_path"),
    [
        ("runner:\n  concurrency: 0\n", "runner.concurrency"),
        ("runner:\n  concurrency: lots\n", "runner.concurrency"),
        ("runner:\n  timeout_s: 0\n", "runner.timeout_s"),
        ("runner:\n  timeout_s: -2\n", "runner.timeout_s"),
        ("runner:\n  retries: -1\n", "runner.retries"),
    ],
)
def test_invalid_runner_values_raise_config_error_with_key_path(
    tmp_path, missing_user, yaml_text, key_path
):
    project = write(tmp_path / "project.yaml", yaml_text)
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project, user_path=missing_user, env={})
    assert exc_info.value.key_path == key_path


# REQ: R-CFG-05
def test_unknown_top_level_key_raises_config_error(tmp_path, missing_user):
    project = write(tmp_path / "project.yaml", "bogus_key: 1\n")
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project, user_path=missing_user, env={})
    assert exc_info.value.key_path


# ---------------------------------------------------------------- R-CFG-06


# REQ: R-CFG-06
def test_malformed_yaml_raises_config_error_naming_the_file(tmp_path, missing_user):
    project = write(tmp_path / "broken.yaml", "runner: [unclosed\n")
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project, user_path=missing_user, env={})
    assert str(project) in str(exc_info.value)


# REQ: R-CFG-06
def test_non_mapping_top_level_raises_config_error_naming_the_file(tmp_path, missing_user):
    project = write(tmp_path / "list.yaml", "- one\n- two\n")
    with pytest.raises(ConfigError) as exc_info:
        load_config(project_path=project, user_path=missing_user, env={})
    assert str(project) in str(exc_info.value)


# ---------------------------------------------------------------- R-CFG-07


# REQ: R-CFG-07
def test_overriding_one_nested_key_keeps_sibling_keys_from_lower_layer(tmp_path):
    user = write(tmp_path / "user.yaml", "runner:\n  concurrency: 2\n  timeout_s: 30.0\n")
    project = write(tmp_path / "project.yaml", "runner:\n  concurrency: 5\n")
    config = load_config(project_path=project, user_path=user, env={})
    assert config.runner.concurrency == 5
    assert config.runner.timeout_s == 30.0
    assert config.runner.retries == 2


# REQ: R-CFG-07
def test_nested_provider_maps_from_both_files_are_merged(tmp_path):
    user = write(
        tmp_path / "user.yaml",
        """\
        providers:
          alpha:
            type: ollama
        """,
    )
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          beta:
            type: openai_compat
        """,
    )
    config = load_config(project_path=project, user_path=user, env={})
    assert set(config.providers) == {"alpha", "beta"}


# ---------------------------------------------------------------- R-CFG-08


# REQ: R-CFG-08
def test_inputs_are_not_mutated_by_loading(tmp_path, missing_user):
    project = write(tmp_path / "project.yaml", "runner:\n  concurrency: 3\n")
    env = {"LES_RUNNER__CONCURRENCY": "8"}
    overrides = {"runner": {"retries": 5}, "providers": {"x": {"type": "fake"}}}
    env_before = copy.deepcopy(env)
    overrides_before = copy.deepcopy(overrides)

    load_config(project_path=project, user_path=missing_user, env=env, overrides=overrides)

    assert env == env_before
    assert overrides == overrides_before


# REQ: R-CFG-08
def test_loading_twice_with_same_inputs_gives_equal_results(tmp_path):
    user = write(tmp_path / "user.yaml", "runner:\n  timeout_s: 12\n")
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          srv:
            type: openai_compat
            api_key: "${SRV_KEY:-d}"
        """,
    )
    kwargs = {
        "project_path": project,
        "user_path": user,
        "env": {"SRV_KEY": "k", "LES_RUNNER__RETRIES": "3"},
        "overrides": {"runner": {"concurrency": 7}},
    }
    first = load_config(**kwargs)
    second = load_config(**kwargs)
    assert first.model_dump() == second.model_dump()


# ---------------------------------------------------------------- R-CFG-09


# REQ: R-CFG-09
def test_missing_env_var_error_does_not_leak_other_env_values(tmp_path, missing_user):
    secret = "hunter2-very-secret-value"
    project = write(
        tmp_path / "project.yaml",
        """\
        providers:
          srv:
            type: openai_compat
            token: "${SECRET_ONE}"
            api_key: "${MISSING_VAR}"
        """,
    )
    with pytest.raises(ConfigError) as exc_info:
        load_config(
            project_path=project,
            user_path=missing_user,
            env={"SECRET_ONE": secret},
        )
    message = str(exc_info.value)
    assert "MISSING_VAR" in message
    assert secret not in message
