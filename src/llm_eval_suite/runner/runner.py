"""Suite execution: concurrency, timeout, retries, progress events, resume-safe saving."""

import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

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
from llm_eval_suite.evaluators.base import EvalContext, Evaluator
from llm_eval_suite.providers.base import Provider
from llm_eval_suite.storage.base import StorageBackend

EventCallback = Callable[[dict[str, Any]], None]


@dataclass
class RunnerOptions:
    concurrency: int = 4
    timeout_s: float = 60.0
    retries: int = 2
    retry_delay_s: float = 0.0
    resume: bool = False
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluatorBinding:
    """An evaluator instance together with the spec that configured it."""

    spec: EvaluatorSpec
    evaluator: Evaluator

    @property
    def label(self) -> str:
        return self.spec.name or self.spec.type


def run_suite(
    suite: Suite,
    provider: Provider,
    evaluators: list[EvaluatorBinding],
    storage: StorageBackend,
    *,
    target: str | None = None,
    run_id: str | None = None,
    options: RunnerOptions | None = None,
    context: EvalContext | None = None,
    on_event: EventCallback | None = None,
) -> Run:
    """Run every case of ``suite`` against ``provider`` and score it with ``evaluators``.

    The run is saved when it starts, after every finished case, and when it ends, so an
    interrupted run keeps its finished cases. With ``options.resume`` an existing run with
    the same id is continued and its finished cases are not executed again.
    """
    opts = options or RunnerOptions()
    ctx = context or EvalContext()
    emit = on_event or (lambda event: None)
    rid = run_id or uuid.uuid4().hex[:12]

    run = _start_run(
        suite,
        target or suite.target or str(getattr(provider, "name", type(provider).__name__)),
        rid,
        storage,
        opts.resume,
    )
    done = {result.case_id: result for result in run.case_results}
    pending = [case for case in suite.cases if case.id not in done]
    emit({"type": "run_started", "run_id": rid, "total": len(suite.cases), "skipped": len(done)})

    lock = threading.Lock()
    results = dict(done)

    def work(case: Case) -> None:
        prompt = build_prompt(suite, case)
        result = _run_case(case, prompt, provider, evaluators, ctx, opts)
        with lock:
            results[case.id] = result
            run.case_results = [results[c.id] for c in suite.cases if c.id in results]
            storage.save_run(run)
            finished = len(results)
        emit(
            {
                "type": "case_finished",
                "run_id": rid,
                "case_id": case.id,
                "passed": result.passed,
                "finished": finished,
                "total": len(suite.cases),
            }
        )

    try:
        with ThreadPoolExecutor(max_workers=max(1, opts.concurrency)) as pool:
            for future in [pool.submit(work, case) for case in pending]:
                future.result()
        run.status = RunStatus.COMPLETED
    except BaseException:
        run.status = RunStatus.FAILED
        run.finished_at = datetime.now(UTC)
        storage.save_run(run)
        emit({"type": "run_finished", "run_id": rid, "status": run.status.value})
        raise
    run.finished_at = datetime.now(UTC)
    storage.save_run(run)
    emit({"type": "run_finished", "run_id": rid, "status": run.status.value})
    return run


def _start_run(suite: Suite, target: str, rid: str, storage: StorageBackend, resume: bool) -> Run:
    if resume:
        existing = storage.get_run(rid)
        if existing is not None:
            existing.status = RunStatus.RUNNING
            existing.finished_at = None
            storage.save_run(existing)
            return existing
    run = Run(
        id=rid,
        suite_name=suite.name,
        target=target,
        status=RunStatus.RUNNING,
        started_at=datetime.now(UTC),
    )
    storage.save_run(run)
    return run


def build_prompt(suite: Suite, case: Case) -> str:
    """Return the prompt sent to the target for ``case``.

    With ``suite.include_context`` and a case that has context, every passage is placed
    before the question, with an instruction to answer from them. Otherwise the input is
    returned unchanged. Evaluators always receive the original case.
    """
    if not suite.include_context or not case.context:
        return case.input
    passages = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(case.context, start=1))
    return f"{suite.context_instruction}\n\nContext:\n{passages}\n\nQuestion: {case.input}"


def _run_case(
    case: Case,
    prompt: str,
    provider: Provider,
    evaluators: list[EvaluatorBinding],
    ctx: EvalContext,
    opts: RunnerOptions,
) -> CaseResult:
    output = _generate_with_retries(case, prompt, provider, opts)
    results: list[EvalResult] = []
    if output.error is None:
        results = [
            _evaluate(binding, case, output, ctx, opts.timeout_s * 2)
            for binding in evaluators
            if _applies(binding.evaluator, case)
        ]
    return CaseResult(case_id=case.id, output=output, results=results)


def _applies(evaluator: Evaluator, case: Case) -> bool:
    """False only when the evaluator says it has nothing to check for ``case``."""
    check = getattr(evaluator, "applies", None)
    if check is None:
        return True
    try:
        return bool(check(case))
    except Exception:  # noqa: BLE001 - evaluate() then reports the problem
        return True


def _generate_with_retries(
    case: Case, prompt: str, provider: Provider, opts: RunnerOptions
) -> TargetOutput:
    system = case.metadata.get("system")
    output = TargetOutput(text="", error="not executed")
    for attempt in range(opts.retries + 1):
        if attempt:
            time.sleep(opts.retry_delay_s)
        output = _generate_once(prompt, provider, system, opts)
        if output.error is None:
            return output
    return output


class _CallTimeout(Exception):
    pass


def _call_with_timeout(func: Callable[[], Any], timeout_s: float) -> Any:
    """Run ``func`` in a daemon thread so a hung call cannot keep the process alive."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = func()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise _CallTimeout(f"Timed out after {timeout_s:g}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _generate_once(
    prompt: str, provider: Provider, system: str | None, opts: RunnerOptions
) -> TargetOutput:
    try:
        output: TargetOutput = _call_with_timeout(
            lambda: provider.generate(prompt, system=system, **opts.params), opts.timeout_s
        )
        return output
    except _CallTimeout as exc:
        return TargetOutput(text="", error=str(exc))
    except Exception as exc:  # noqa: BLE001 - a provider failure must not abort the run
        return TargetOutput(text="", error=f"{type(exc).__name__}: {exc}")


def _evaluate(
    binding: EvaluatorBinding,
    case: Case,
    output: TargetOutput,
    ctx: EvalContext,
    eval_timeout_s: float,
) -> EvalResult:
    try:
        result: EvalResult = _call_with_timeout(
            lambda: binding.evaluator.evaluate(case, output, ctx), eval_timeout_s
        )
    except Exception as exc:  # noqa: BLE001 - one broken evaluator must not abort the run
        return EvalResult(
            evaluator=binding.label,
            score=0.0,
            passed=False,
            reason=f"Evaluator error: {type(exc).__name__}: {exc}",
        )
    update: dict[str, Any] = {"evaluator": binding.label}
    if binding.spec.threshold is not None:
        update["passed"] = result.score >= binding.spec.threshold
    return result.model_copy(update=update)
