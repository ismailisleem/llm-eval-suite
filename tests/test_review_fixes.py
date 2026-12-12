"""Regression tests for problems found in the code review of the v0.1 release candidate."""

import threading
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_eval_suite.cli.main import app
from llm_eval_suite.core.config_utils import env_overrides
from llm_eval_suite.core.errors import PluginError
from llm_eval_suite.core.loader import load_config
from llm_eval_suite.core.models import (
    Case,
    CaseResult,
    EvalResult,
    EvaluatorSpec,
    Run,
    RunStatus,
    Suite,
    TargetOutput,
)
from llm_eval_suite.core.registry import Registry
from llm_eval_suite.core.suite_loader import import_cases
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.providers.http_endpoint import _fill
from llm_eval_suite.runner import EvaluatorBinding, RunnerOptions, run_suite
from llm_eval_suite.services.compare import compare_runs
from llm_eval_suite.storage.sqlite import SqliteStorage


def make_run(run_id: str, status: RunStatus, cases: int) -> Run:
    results = [
        CaseResult(
            case_id=f"c{i}",
            output=TargetOutput(text="ok"),
            results=[EvalResult(evaluator="e", score=1.0, passed=True)],
        )
        for i in range(cases)
    ]
    return Run(id=run_id, suite_name="s", target="t", status=status, case_results=results)


def test_compare_fails_when_current_run_did_not_complete() -> None:
    baseline = make_run("base", RunStatus.COMPLETED, 10)
    crashed = make_run("cur", RunStatus.FAILED, 3)
    result = compare_runs(baseline, crashed)
    assert result.passed is False
    assert "not completed" in result.notes[0]
    assert compare_runs(baseline, make_run("ok", RunStatus.COMPLETED, 10)).passed is True


def test_env_overrides_keep_secret_like_values_as_text() -> None:
    env = {"LES_PROVIDERS__X__API_KEY": "0123", "LES_RUNNER__CONCURRENCY": "8", "LES_FLAG": "yes"}
    result = env_overrides(env)
    assert result["providers"]["x"]["api_key"] == "0123"
    assert result["runner"]["concurrency"] == 8
    assert result["flag"] == "yes"


def test_env_overrides_conflicting_names_do_not_crash() -> None:
    result = env_overrides({"LES_A": "1", "LES_A__B": "2"})
    assert "a" in result


def test_unrelated_les_variables_do_not_break_config(tmp_path: Path) -> None:
    config = load_config(
        user_path=tmp_path / "none.yaml",
        env={"LES_LOG_LEVEL": "debug", "LES_RUNNER__RETRIES": "1"},
    )
    assert config.runner.retries == 1


def test_hung_provider_times_out_and_does_not_block() -> None:
    release = threading.Event()

    class Hung:
        name = "hung"

        def generate(self, prompt, *, system=None, **params):
            release.wait(30)
            return TargetOutput(text="late")

    suite = Suite(
        name="s", cases=[Case(id="a", input="q")], evaluators=[EvaluatorSpec(type="contains")]
    )
    run = run_suite(
        suite,
        Hung(),
        [],
        SqliteStorage(":memory:"),
        options=RunnerOptions(timeout_s=0.2, retries=0),
    )
    release.set()
    assert "Timed out" in run.case_results[0].output.error


def test_hung_evaluator_is_reported_not_awaited() -> None:
    release = threading.Event()

    class HungEvaluator:
        name = "hung"

        def evaluate(self, case, output, ctx):
            release.wait(30)
            return EvalResult(evaluator="hung", score=1.0, passed=True)

    suite = Suite(
        name="s", cases=[Case(id="a", input="q")], evaluators=[EvaluatorSpec(type="hung")]
    )
    bindings = [EvaluatorBinding(EvaluatorSpec(type="hung"), HungEvaluator())]
    run = run_suite(
        suite,
        FakeProvider(),
        bindings,
        SqliteStorage(":memory:"),
        options=RunnerOptions(timeout_s=0.2, retries=0),
    )
    release.set()
    assert run.case_results[0].passed is False
    assert "Timed out" in run.case_results[0].results[0].reason


def test_csv_with_bom_and_multiline_cells(tmp_path: Path) -> None:
    path = tmp_path / "cases.csv"
    path.write_bytes('﻿id,input,expected\nq1,"line one\nline two",yes\nq2,plain,no\n'.encode())
    cases = import_cases(path)
    assert [c.id for c in cases] == ["q1", "q2"]
    assert cases[0].input == "line one\nline two"


def test_jsonl_line_separator_inside_string(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id": "a", "input": "x y"}\n{"id": "b", "input": "z"}\n', encoding="utf-8")
    assert [c.id for c in import_cases(path)] == ["a", "b"]


def test_plugin_load_failure_is_mentioned_in_unknown_plugin_error() -> None:
    reg = Registry()
    reg.load_errors.append("evaluators:shouting: No module named 'missing_dep'")
    with pytest.raises(PluginError, match="failed to load.*missing_dep"):
        reg.get("evaluators", "shouting")


def test_http_template_substitution_is_single_pass() -> None:
    body = _fill({"q": "{prompt}", "s": "{system}"}, "what is {system}?", "SECRET")
    assert body == {"q": "what is {system}?", "s": "SECRET"}


def test_serve_warns_on_public_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn
    import yaml

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    cfg = tmp_path / "llm-eval.yaml"
    cfg.write_text(yaml.safe_dump({"storage": {"type": "sqlite", "path": str(tmp_path / "r.db")}}))
    result = CliRunner().invoke(app, ["serve", "--host", "0.0.0.0", "--config", str(cfg)])
    assert "no authentication" in result.output
