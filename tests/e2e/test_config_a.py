from pathlib import Path

from llm_eval_suite.core.loader import load_config

BASE = """
providers:
  local:
    type: ollama
    base_url: http://localhost:11434
models:
  qwen:
    provider: local
    model: qwen3-coder:30b
    params:
      temperature: 0.1
defaults:
  target: qwen
runner:
  concurrency: 4
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


# REQ: R-CFG-01
def test_project_overrides_user(tmp_path):
    user = _write(tmp_path, "user.yaml", BASE.replace("concurrency: 4", "concurrency: 2"))
    project = _write(tmp_path, "project.yaml", BASE.replace("concurrency: 4", "concurrency: 3"))
    assert load_config(project_path=project, user_path=user, env={}).runner.concurrency == 3


# REQ: R-CFG-01
def test_env_overrides_project_and_is_typed(tmp_path):
    project = _write(tmp_path, "project.yaml", BASE)
    config = load_config(project_path=project, user_path=None, env={"LES_RUNNER__CONCURRENCY": "8"})
    assert config.runner.concurrency == 8
    assert isinstance(config.runner.concurrency, int)


# REQ: R-CFG-01
def test_overrides_beat_env(tmp_path):
    project = _write(tmp_path, "project.yaml", BASE)
    config = load_config(
        project_path=project,
        user_path=None,
        env={"LES_RUNNER__CONCURRENCY": "8"},
        overrides={"runner": {"concurrency": 9}},
    )
    assert config.runner.concurrency == 9


# REQ: R-CFG-01
def test_user_layer_used_when_project_absent_key(tmp_path):
    user = _write(tmp_path, "user.yaml", BASE.replace("concurrency: 4", "concurrency: 2"))
    project = _write(tmp_path, "project.yaml", BASE.replace("concurrency: 4\n", "retries: 5\n"))
    config = load_config(project_path=project, user_path=user, env={})
    assert config.runner.concurrency == 2
    assert config.runner.retries == 5


# REQ: R-CFG-07
def test_nested_override_keeps_sibling_keys(tmp_path):
    project = _write(tmp_path, "project.yaml", BASE)
    config = load_config(
        project_path=project,
        user_path=None,
        env={},
        overrides={"models": {"qwen": {"params": {"top_p": 0.5}}}},
    )
    params = config.models["qwen"].params
    assert params["top_p"] == 0.5
    assert params["temperature"] == 0.1
    assert config.models["qwen"].model == "qwen3-coder:30b"


# REQ: R-CFG-07
def test_env_override_keeps_other_runner_keys(tmp_path):
    project = _write(tmp_path, "project.yaml", BASE + "  retries: 7\n")
    config = load_config(project_path=project, user_path=None, env={"LES_RUNNER__CONCURRENCY": "6"})
    assert config.runner.concurrency == 6
    assert config.runner.retries == 7


# REQ: R-CFG-08
def test_overrides_dict_not_mutated(tmp_path):
    project = _write(tmp_path, "project.yaml", BASE)
    overrides = {"runner": {"concurrency": 9}}
    env = {"LES_RUNNER__RETRIES": "1"}
    load_config(project_path=project, user_path=None, env=env, overrides=overrides)
    assert overrides == {"runner": {"concurrency": 9}}
    assert env == {"LES_RUNNER__RETRIES": "1"}


# REQ: R-CFG-08
def test_loading_twice_is_deterministic(tmp_path):
    project = _write(tmp_path, "project.yaml", BASE)
    kwargs = {"project_path": project, "user_path": None, "env": {"LES_RUNNER__CONCURRENCY": "5"}}
    assert load_config(**kwargs) == load_config(**kwargs)
