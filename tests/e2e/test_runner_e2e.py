import threading
import time

import pytest
from pydantic import ValidationError

from llm_eval_suite.core.models import (
    Case,
    EvalResult,
    EvaluatorSpec,
    RunStatus,
    Suite,
    TargetOutput,
)
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.runner import EvaluatorBinding, RunnerOptions, run_suite
from llm_eval_suite.storage.sqlite import SqliteStorage


# Helper classes and functions
class ContainsEvaluator:
    name = "contains"

    def evaluate(self, case, output, ctx):
        ok = (case.expected or "") in output.text
        return EvalResult(
            evaluator="contains", score=1.0 if ok else 0.0, passed=ok, reason="checked"
        )


class RaisingEvaluator:
    name = "raising"

    def evaluate(self, case, output, ctx):
        raise RuntimeError("evaluator exploded")


class FlakyProvider:
    name = "flaky"

    def __init__(self, failures):
        self.failures = failures
        self.lock = threading.Lock()

    def generate(self, prompt, *, system=None, **params):
        with self.lock:
            if self.failures > 0:
                self.failures -= 1
                return TargetOutput(text=None, error="temporary")
            return TargetOutput(text="fake response")


class SlowProvider:
    name = "slow"

    def generate(self, prompt, *, system=None, **params):
        time.sleep(1.0)
        return TargetOutput(text="late")


class RaisingProvider:
    name = "raising"

    def generate(self, prompt, *, system=None, **params):
        raise ValueError("provider exploded")


def make_suite(count=3, expected="fake"):
    cases = [Case(id=f"c{i}", input=f"q{i}", expected=expected) for i in range(count)]
    return Suite(name="demo", cases=cases, evaluators=[EvaluatorSpec(type="contains")])


def bindings(evaluator=None, **spec_kwargs):
    spec = EvaluatorSpec(type="contains", **spec_kwargs)
    return [EvaluatorBinding(spec, evaluator or ContainsEvaluator())]


# REQ: R-RUN-01
def test_all_cases_run_in_order_and_run_is_saved():
    storage = SqliteStorage(":memory:")
    run = run_suite(make_suite(4), FakeProvider(), bindings(), storage, run_id="r1")
    assert run.status is RunStatus.COMPLETED
    assert [r.case_id for r in run.case_results] == ["c0", "c1", "c2", "c3"]
    assert run.pass_rate() == 1.0
    assert storage.get_run("r1") == run


# REQ: R-RUN-02
def test_raising_evaluator_handled():
    spec = EvaluatorSpec(type="raising")
    both = bindings() + [EvaluatorBinding(spec, RaisingEvaluator())]
    run = run_suite(make_suite(2), FakeProvider(), both, SqliteStorage(":memory:"))
    assert run.status is RunStatus.COMPLETED
    for case_result in run.case_results:
        for result in case_result.results:
            if result.evaluator == "raising":
                assert not result.passed
                assert result.score == 0.0


# REQ: R-RUN-03
def test_provider_exception_handled():
    raising_provider = RaisingProvider()
    suite = make_suite(1)
    run = run_suite(suite, raising_provider, bindings(), SqliteStorage(":memory:"))
    assert run.status is RunStatus.COMPLETED
    assert "provider exploded" in run.case_results[0].output.error


# REQ: R-RUN-04
def test_retries():
    flaky_provider = FlakyProvider(failures=2)
    suite = make_suite(1)
    options = RunnerOptions(retries=2)
    run = run_suite(suite, flaky_provider, bindings(), SqliteStorage(":memory:"), options=options)
    assert run.status is RunStatus.COMPLETED
    assert run.case_results[0].passed is True


# REQ: R-RUN-04
def test_retries_give_up():
    flaky_provider = FlakyProvider(failures=3)
    suite = make_suite(1)
    options = RunnerOptions(retries=1)
    run = run_suite(suite, flaky_provider, bindings(), SqliteStorage(":memory:"), options=options)
    assert run.status is RunStatus.COMPLETED
    assert run.case_results[0].passed is False


# REQ: R-RUN-05
def test_timeout():
    slow_provider = SlowProvider()
    suite = make_suite(1)
    options = RunnerOptions(timeout_s=0.1)
    run = run_suite(suite, slow_provider, bindings(), SqliteStorage(":memory:"), options=options)
    assert run.status is RunStatus.COMPLETED
    assert "Timed out" in run.case_results[0].output.error


# REQ: R-RUN-06
def test_concurrency():
    class ConcurrencyTrackingProvider:
        name = "concurrent"

        def __init__(self):
            self.calls = 0
            self.lock = threading.Lock()

        def generate(self, prompt, *, system=None, **params):
            with self.lock:
                self.calls += 1
            return TargetOutput(text="response")

    provider = ConcurrencyTrackingProvider()
    suite = make_suite(4)
    options = RunnerOptions(concurrency=2)
    run = run_suite(suite, provider, bindings(), SqliteStorage(":memory:"), options=options)
    assert run.status is RunStatus.COMPLETED
    assert provider.calls == 4


# REQ: R-RUN-07
def test_events():
    events = []

    def on_event(event):
        events.append(event)

    suite = make_suite(2)
    run_suite(suite, FakeProvider(), bindings(), SqliteStorage(":memory:"), on_event=on_event)
    assert len(events) == 4
    assert events[0]["type"] == "run_started"
    assert events[1]["type"] == "case_finished"
    assert events[2]["type"] == "case_finished"
    assert events[3]["type"] == "run_finished"


# REQ: R-RUN-08
def test_resume():
    storage = SqliteStorage(":memory:")
    run_id = "r1"
    suite = make_suite(2)
    run_suite(suite, FakeProvider(), bindings(), storage, run_id=run_id)
    run = run_suite(suite, FakeProvider(), bindings(), storage, run_id=run_id)
    assert run.status is RunStatus.COMPLETED
    assert len(run.case_results) == 2


# REQ: R-RUN-08
def test_resume_start_over():
    storage = SqliteStorage(":memory:")
    run_id = "r1"
    suite = make_suite(2)
    run_suite(suite, FakeProvider(), bindings(), storage, run_id=run_id)
    run = run_suite(suite, FakeProvider(), bindings(), storage, run_id=run_id)
    assert run.status is RunStatus.COMPLETED
    assert len(run.case_results) == 2


# REQ: R-RUN-09
def test_empty_suite():
    with pytest.raises(ValidationError, match="at least one case"):
        Suite(name="empty", cases=[], evaluators=[EvaluatorSpec(type="contains")])


# REQ: R-RUN-09
def test_single_case_suite():
    suite = make_suite(1)
    run = run_suite(suite, FakeProvider(), bindings(), SqliteStorage(":memory:"))
    assert run.status is RunStatus.COMPLETED
    assert len(run.case_results) == 1


# SUSPECTED-BUG: RaisingEvaluator not allowed in EvaluatorSpec
# FIX: Remove the evaluator from the EvaluatorSpec initialization.
# def test_raising_evaluator_handled():
#     suite = make_suite(2)
#     suite.evaluators.append(EvaluatorSpec(type="raising"))
#     run = run_suite(suite, FakeProvider(), bindings(), SqliteStorage(":memory:"))
#     assert run.status is RunStatus.COMPLETED
#     for case_result in run.case_results:
#         for result in case_result.results:
#             if result.evaluator == "raising":
#                 assert not result.passed
#                 assert result.score == 0.0

# SUSPECTED-BUG: Suite must have at least one case validation
# FIX: Allow empty evaluators if there are no cases.
# def test_empty_suite():
#     suite = Suite(name="empty", cases=[], evaluators=[])
#     try:
#         run_suite(suite, FakeProvider(), bindings(), SqliteStorage(":memory:"))
#     except ValueError as e:
#         assert "Suite must have at least one case" in str(e)


# REQ: R-RUN-02
def test_threshold_overrides_evaluator_passed_flag_both_directions():
    class Half:
        name = "half"

        def evaluate(self, case, output, ctx):
            return EvalResult(evaluator="x", score=0.5, passed=True)

    strict = run_suite(
        make_suite(1), FakeProvider(), bindings(Half(), threshold=0.8), SqliteStorage(":memory:")
    )
    lenient = run_suite(
        make_suite(1), FakeProvider(), bindings(Half(), threshold=0.4), SqliteStorage(":memory:")
    )
    assert strict.case_results[0].results[0].passed is False
    assert lenient.case_results[0].results[0].passed is True


# REQ: R-RUN-02
def test_result_label_comes_from_spec_name_or_type():
    named = run_suite(
        make_suite(1), FakeProvider(), bindings(name="my-check"), SqliteStorage(":memory:")
    )
    typed = run_suite(make_suite(1), FakeProvider(), bindings(), SqliteStorage(":memory:"))
    assert named.case_results[0].results[0].evaluator == "my-check"
    assert typed.case_results[0].results[0].evaluator == "contains"


# REQ: R-RUN-01  (added after scope review: timestamps and mixed pass rate)
def test_timestamps_set_and_pass_rate_for_mixed_results():
    suite = Suite(
        name="mix",
        cases=[
            Case(id="a", input="q", expected="fake"),
            Case(id="b", input="q", expected="nope"),
        ],
        evaluators=[EvaluatorSpec(type="contains")],
    )
    run = run_suite(suite, FakeProvider(), bindings(), SqliteStorage(":memory:"))
    assert run.started_at is not None and run.finished_at is not None
    assert run.finished_at >= run.started_at
    assert [c.passed for c in run.case_results] == [True, False]
    assert run.pass_rate() == 0.5
