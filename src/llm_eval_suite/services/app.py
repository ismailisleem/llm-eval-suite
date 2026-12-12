"""Application layer used by the CLI and the API: wires config, plugins and storage together."""

import inspect
import time
from dataclasses import dataclass
from typing import Any

from llm_eval_suite.core.config import Config
from llm_eval_suite.core.errors import ConfigError, EvaluatorError, LLMEvalError
from llm_eval_suite.core.models import Run, Suite
from llm_eval_suite.core.registry import registry
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.factory import create_evaluator
from llm_eval_suite.runner import EvaluatorBinding, EventCallback, RunnerOptions, run_suite
from llm_eval_suite.services.compare import Comparison, compare_runs
from llm_eval_suite.storage.base import StorageBackend

# Evaluator config keys that name a configured model instead of being passed to the evaluator.
_MODEL_KEYS = {"judge": "judge", "embedding": "embedding"}


@dataclass
class Services:
    config: Config
    storage: StorageBackend


@dataclass
class ModelCheck:
    name: str
    ok: bool
    detail: str
    latency_ms: float | None = None


def open_services(config: Config) -> Services:
    """Discover plugins and open the configured storage backend."""
    registry.discover()
    storage_cls = registry.get("storage", config.storage.type)
    storage: StorageBackend = storage_cls(path=config.storage.path, **config.storage.options)
    return Services(config=config, storage=storage)


def build_provider(config: Config, model_name: str) -> Any:
    """Create the provider instance for a configured model name."""
    model = config.models.get(model_name)
    if model is None:
        known = ", ".join(sorted(config.models)) or "none"
        raise ConfigError(
            f"Unknown model '{model_name}'. Configured models: {known}", key_path="models"
        )
    provider_cfg = config.providers[model.provider]
    cls = registry.get("providers", provider_cfg.type)
    options = dict(provider_cfg.options)
    if "model" in inspect.signature(cls).parameters:
        options.setdefault("model", model.model)
    try:
        return cls(name=model_name, **options)
    except (TypeError, LLMEvalError) as exc:
        raise ConfigError(
            f"Cannot create provider for model '{model_name}': {exc}",
            key_path=f"providers.{model.provider}",
        ) from exc


def build_evaluators(config: Config, suite: Suite) -> tuple[list[EvaluatorBinding], EvalContext]:
    """Create the evaluators of a suite and the judge/embedding providers they need.

    Evaluator settings are the suite's ``config`` on top of the global ``evaluators.<type>``
    defaults. A ``judge`` or ``embedding`` key names a configured model for that evaluator.
    """
    ctx = EvalContext()
    for role in ("judge", "embedding"):
        model_name = getattr(config.defaults, role)
        if model_name:
            ctx.providers[role] = build_provider(config, model_name)
    bindings: list[EvaluatorBinding] = []
    for spec in suite.evaluators:
        merged = {**config.evaluators.get(spec.type, {}), **spec.config}
        for key in _MODEL_KEYS:
            if key in merged:
                model_name = str(merged.pop(key))
                role = f"model:{model_name}"
                if role not in ctx.providers:
                    ctx.providers[role] = build_provider(config, model_name)
                merged["provider"] = role
        if spec.threshold is not None:
            merged.setdefault("threshold", spec.threshold)
        resolved = spec.model_copy(update={"config": merged})
        try:
            evaluator = create_evaluator(resolved)
        except EvaluatorError as exc:
            raise ConfigError(f"Evaluator '{spec.name or spec.type}': {exc}") from exc
        bindings.append(EvaluatorBinding(spec, evaluator))
    return bindings, ctx


def execute_suite(
    services: Services,
    suite: Suite,
    *,
    target: str | None = None,
    run_id: str | None = None,
    resume: bool = False,
    on_event: EventCallback | None = None,
) -> Run:
    """Run a suite against a configured target model and store the run."""
    config = services.config
    target_name = target or suite.target or config.defaults.target
    if not target_name:
        raise ConfigError("No target model: pass --target, set suite.target or defaults.target")
    provider = build_provider(config, target_name)
    bindings, ctx = build_evaluators(config, suite)
    options = RunnerOptions(
        concurrency=config.runner.concurrency,
        timeout_s=config.runner.timeout_s,
        retries=config.runner.retries,
        resume=resume,
        params=dict(config.models[target_name].params),
    )
    return run_suite(
        suite,
        provider,
        bindings,
        services.storage,
        target=target_name,
        run_id=run_id,
        options=options,
        context=ctx,
        on_event=on_event,
    )


def get_run_or_fail(services: Services, run_id: str) -> Run:
    run = services.storage.get_run(run_id)
    if run is None:
        raise LLMEvalError(f"Run '{run_id}' not found")
    return run


def compare_stored_runs(
    services: Services,
    baseline_id: str,
    current_id: str,
    tolerance: float = 0.0,
    fail_on_case_regression: bool = False,
    tolerances: dict[str, float] | None = None,
    pass_rate_tolerance: float | None = None,
    min_pass_rate: float | None = None,
) -> Comparison:
    return compare_runs(
        get_run_or_fail(services, baseline_id),
        get_run_or_fail(services, current_id),
        tolerance=tolerance,
        fail_on_case_regression=fail_on_case_regression,
        tolerances=tolerances,
        pass_rate_tolerance=pass_rate_tolerance,
        min_pass_rate=min_pass_rate,
    )


def check_model(config: Config, name: str) -> ModelCheck:
    """Send one tiny request to a configured model to see that it answers."""
    start = time.perf_counter()
    try:
        provider = build_provider(config, name)
        if config.models[name].kind == "embedding":
            vectors = provider.embed(["ping"])
            detail = f"embedding of size {len(vectors[0])}"
        else:
            output = provider.generate(
                "Reply with the single word: ok", **config.models[name].params
            )
            if output.error:
                return ModelCheck(name, False, output.error)
            detail = f"replied: {output.text.strip()[:40]!r}"
    except (LLMEvalError, IndexError, KeyError) as exc:
        return ModelCheck(name, False, str(exc) or type(exc).__name__)
    return ModelCheck(name, True, detail, (time.perf_counter() - start) * 1000)
