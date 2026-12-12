import threading
import time

import pytest

from llm_eval_suite.core.models import (
    Case,
    EvalResult,
    EvaluatorSpec,
    RunStatus,
    Suite,
    TargetOutput,
)
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.runner import EvaluatorBinding, RunnerOptions, run_suite
from llm_eval_suite.storage.sqlite import SqliteStorage


class ContainsEvaluator:
    name = "contains"

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        ok = (case.expected or "") in output.text
        return EvalResult(evaluator="x", score=1.0 if ok else 0.0, passed=ok, reason="r")


class BoomEvaluator:
    name = "boom"

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        raise RuntimeError("broken")


def make_suite(n: int = 3, expected: str = "fake") -> Suite:
    return Suite(
        name="s",
        cases=[Case(id=f"c{i}", input=f"q{i}", expected=expected) for i in range(n)],
        evaluators=[EvaluatorSpec(type="contains")],
    )


def bind(evaluator=None, **spec) -> list[EvaluatorBinding]:
    return [
        EvaluatorBinding(EvaluatorSpec(type="contains", **spec), evaluator or ContainsEvaluator())
    ]


def test_runs_all_cases_in_suite_order_and_saves():
    storage = SqliteStorage(":memory:")
    run = run_suite(
        make_suite(5),
        FakeProvider(),
        bind(),
        storage,
        run_id="r1",
        options=RunnerOptions(concurrency=3),
    )
    assert run.status is RunStatus.COMPLETED
    assert [r.case_id for r in run.case_results] == [f"c{i}" for i in range(5)]
    assert run.pass_rate() == 1.0
    assert run.finished_at is not None and run.started_at is not None
    assert storage.get_run("r1") == run


def test_failed_evaluation_marks_case_failed():
    run = run_suite(
        make_suite(2, expected="zzz"), FakeProvider(), bind(), SqliteStorage(":memory:")
    )
    assert run.pass_rate() == 0.0


def test_threshold_overrides_pass_flag_and_name_labels_result():
    class Half:
        name = "half"

        def evaluate(self, case, output, ctx):
            return EvalResult(evaluator="x", score=0.5, passed=True)

    low = run_suite(
        make_suite(1),
        FakeProvider(),
        bind(Half(), threshold=0.8, name="strict"),
        SqliteStorage(":memory:"),
    )
    assert low.case_results[0].results[0].passed is False
    assert low.case_results[0].results[0].evaluator == "strict"
    ok = run_suite(
        make_suite(1), FakeProvider(), bind(Half(), threshold=0.4), SqliteStorage(":memory:")
    )
    assert ok.case_results[0].results[0].passed is True


def test_evaluator_exception_becomes_failed_result_not_crash():
    run = run_suite(make_suite(1), FakeProvider(), bind(BoomEvaluator()), SqliteStorage(":memory:"))
    result = run.case_results[0].results[0]
    assert result.passed is False and "broken" in result.reason
    assert run.status is RunStatus.COMPLETED


class FlakyProvider:
    name = "flaky"

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def generate(self, prompt, *, system=None, **params):
        self.calls += 1
        if self.calls <= self.failures:
            return TargetOutput(text="", error="temporary")
        return TargetOutput(text="fake ok")


def test_retries_until_success_and_gives_up_after_limit():
    provider = FlakyProvider(failures=2)
    run = run_suite(
        make_suite(1), provider, bind(), SqliteStorage(":memory:"), options=RunnerOptions(retries=2)
    )
    assert provider.calls == 3 and run.pass_rate() == 1.0

    provider = FlakyProvider(failures=99)
    run = run_suite(
        make_suite(1), provider, bind(), SqliteStorage(":memory:"), options=RunnerOptions(retries=1)
    )
    assert provider.calls == 2
    assert run.case_results[0].output.error == "temporary"
    assert run.case_results[0].passed is False and run.case_results[0].results == []


def test_provider_exception_is_captured_as_error():
    class Raises:
        name = "r"

        def generate(self, prompt, *, system=None, **params):
            raise ValueError("bad")

    run = run_suite(
        make_suite(1), Raises(), bind(), SqliteStorage(":memory:"), options=RunnerOptions(retries=0)
    )
    assert run.case_results[0].output.error == "ValueError: bad"


def test_timeout_reports_error_without_hanging():
    class Slow:
        name = "slow"

        def generate(self, prompt, *, system=None, **params):
            time.sleep(1.0)
            return TargetOutput(text="late")

    start = time.perf_counter()
    run = run_suite(
        make_suite(1),
        Slow(),
        bind(),
        SqliteStorage(":memory:"),
        options=RunnerOptions(timeout_s=0.1, retries=0),
    )
    assert time.perf_counter() - start < 0.9
    assert "Timed out" in (run.case_results[0].output.error or "")


def test_concurrency_limit_is_respected():
    state = {"now": 0, "max": 0}
    lock = threading.Lock()

    class Tracking:
        name = "t"

        def generate(self, prompt, *, system=None, **params):
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.05)
            with lock:
                state["now"] -= 1
            return TargetOutput(text="fake")

    run_suite(
        make_suite(8),
        Tracking(),
        bind(),
        SqliteStorage(":memory:"),
        options=RunnerOptions(concurrency=3),
    )
    assert 2 <= state["max"] <= 3


def test_events_are_emitted_in_order():
    events = []
    run_suite(
        make_suite(2),
        FakeProvider(),
        bind(),
        SqliteStorage(":memory:"),
        run_id="r",
        on_event=events.append,
    )
    assert events[0]["type"] == "run_started" and events[0]["total"] == 2
    assert [e["type"] for e in events[1:-1]] == ["case_finished"] * 2
    assert events[-1] == {"type": "run_finished", "run_id": "r", "status": "completed"}


def test_resume_skips_finished_cases():
    storage = SqliteStorage(":memory:")
    first = FakeProvider()
    run_suite(make_suite(2), first, bind(), storage, run_id="r")
    suite = make_suite(4)
    second = FakeProvider()
    run = run_suite(suite, second, bind(), storage, run_id="r", options=RunnerOptions(resume=True))
    assert sorted(second.calls) == ["q2", "q3"]
    assert [r.case_id for r in run.case_results] == ["c0", "c1", "c2", "c3"]


def test_without_resume_same_id_starts_over():
    storage = SqliteStorage(":memory:")
    run_suite(make_suite(2), FakeProvider(), bind(), storage, run_id="r")
    provider = FakeProvider()
    run_suite(make_suite(2), provider, bind(), storage, run_id="r")
    assert sorted(provider.calls) == ["q0", "q1"]


def test_interrupted_run_keeps_finished_cases_and_is_marked_failed():
    class Crash:
        name = "c"

        def evaluate(self, case, output, ctx):
            raise KeyboardInterrupt

    storage = SqliteStorage(":memory:")
    with pytest.raises(KeyboardInterrupt):
        run_suite(make_suite(1), FakeProvider(), bind(Crash()), storage, run_id="r")
    saved = storage.get_run("r")
    assert saved is not None
    assert saved.status is RunStatus.FAILED and saved.finished_at is not None


def test_provider_without_name_attribute_is_accepted():
    class Nameless:
        def generate(self, prompt, *, system=None, **params):
            return TargetOutput(text="fake")

    run = run_suite(make_suite(1), Nameless(), bind(), SqliteStorage(":memory:"))
    assert run.target == "Nameless"
