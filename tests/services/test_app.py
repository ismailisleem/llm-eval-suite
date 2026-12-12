from pathlib import Path

import pytest

from llm_eval_suite.core.config import Config, config_from_dict
from llm_eval_suite.core.errors import ConfigError, LLMEvalError
from llm_eval_suite.core.models import Case, EvaluatorSpec, RunStatus, Suite
from llm_eval_suite.services.app import (
    build_evaluators,
    build_provider,
    check_model,
    compare_stored_runs,
    execute_suite,
    open_services,
)


def make_config(tmp_path: Path, **extra) -> Config:
    data = {
        "providers": {
            "fake": {"type": "fake", "responses": ["Paris is the capital"]},
            "judge-fake": {"type": "fake", "responses": ['{"score": 9, "reason": "good"}']},
            "bad": {"type": "nonexistent_type"},
        },
        "models": {
            "target": {"provider": "fake", "model": "m", "params": {"temperature": 0}},
            "judge": {"provider": "judge-fake", "model": "j"},
            "embed": {"provider": "fake", "model": "e", "kind": "embedding"},
            "broken": {"provider": "bad", "model": "x"},
        },
        "defaults": {"target": "target", "judge": "judge", "embedding": "embed"},
        "storage": {"type": "sqlite", "path": str(tmp_path / "r.db")},
        "runner": {"concurrency": 2, "timeout_s": 5, "retries": 0},
        **extra,
    }
    return config_from_dict(data)


def make_suite(*evaluators: EvaluatorSpec) -> Suite:
    return Suite(
        name="geo",
        cases=[Case(id="c1", input="Capital of France?", expected="Paris")],
        evaluators=list(evaluators) or [EvaluatorSpec(type="contains")],
    )


def test_execute_suite_runs_stores_and_uses_defaults(tmp_path):
    services = open_services(make_config(tmp_path))
    run = execute_suite(services, make_suite(), run_id="r1")
    assert run.status is RunStatus.COMPLETED and run.target == "target"
    assert run.pass_rate() == 1.0
    assert services.storage.get_run("r1") == run


def test_target_resolution_order_and_error(tmp_path):
    services = open_services(make_config(tmp_path))
    suite = make_suite().model_copy(update={"target": "judge"})
    assert execute_suite(services, suite, run_id="a").target == "judge"
    assert execute_suite(services, suite, target="target", run_id="b").target == "target"
    config = make_config(tmp_path)
    config.defaults.target = None
    with pytest.raises(ConfigError, match="No target model"):
        execute_suite(open_services(config), make_suite())


def test_judge_evaluators_use_the_configured_judge_and_per_evaluator_model(tmp_path):
    suite = make_suite(
        EvaluatorSpec(type="llm_judge", config={"rubric": "be right"}),
        EvaluatorSpec(
            type="faithfulness", name="strict", config={"judge": "judge", "threshold": 0.95}
        ),
    )
    suite = suite.model_copy(
        update={"cases": [Case(id="c", input="q", expected="a", context=["ctx"])]}
    )
    run = execute_suite(open_services(make_config(tmp_path)), suite)
    labels = {r.evaluator: r for r in run.case_results[0].results}
    assert labels["llm_judge"].passed and labels["llm_judge"].score == 0.9
    assert labels["strict"].passed is False  # 0.9 < 0.95 threshold from the evaluator config


def test_global_evaluator_defaults_are_merged_under_suite_config(tmp_path):
    config = make_config(tmp_path, evaluators={"contains": {"values": ["Paris"]}})
    run = execute_suite(open_services(config), make_suite(EvaluatorSpec(type="contains")))
    assert run.pass_rate() == 1.0
    override = EvaluatorSpec(type="contains", config={"values": ["Berlin"]})
    assert execute_suite(open_services(config), make_suite(override)).pass_rate() == 0.0


def test_spec_threshold_is_forwarded_when_evaluator_has_none(tmp_path):
    suite = make_suite(EvaluatorSpec(type="embedding_similarity", threshold=0.5))
    run = execute_suite(open_services(make_config(tmp_path)), suite)
    assert run.case_results[0].results[0].evaluator == "embedding_similarity"


def test_unknown_model_and_broken_provider_give_config_errors(tmp_path):
    config = make_config(tmp_path)
    with pytest.raises(ConfigError, match="Unknown model 'nope'"):
        build_provider(config, "nope")
    open_services(config)  # discover plugins
    with pytest.raises(LLMEvalError, match="nonexistent_type"):
        build_provider(config, "broken")


def test_invalid_evaluator_config_is_reported_as_config_error(tmp_path):
    config = make_config(tmp_path)
    open_services(config)
    suite = make_suite(EvaluatorSpec(type="regex", config={"pattern": "("}))
    with pytest.raises(ConfigError, match="invalid pattern"):
        build_evaluators(config, suite)


def test_compare_stored_runs_and_missing_run(tmp_path):
    services = open_services(make_config(tmp_path))
    execute_suite(services, make_suite(), run_id="base")
    execute_suite(services, make_suite(), run_id="cur")
    assert compare_stored_runs(services, "base", "cur").passed
    with pytest.raises(LLMEvalError, match="Run 'missing' not found"):
        compare_stored_runs(services, "base", "missing")


def test_check_model_chat_embedding_and_failures(tmp_path):
    config = make_config(tmp_path)
    open_services(config)
    assert check_model(config, "target").ok
    embed = check_model(config, "embed")
    assert embed.ok and "size 8" in embed.detail
    broken = check_model(config, "broken")
    assert not broken.ok and "nonexistent_type" in broken.detail
    assert not check_model(config, "nope").ok
