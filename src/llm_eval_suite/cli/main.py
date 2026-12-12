"""Command line interface of LLM Eval Suite (``les``)."""

from pathlib import Path
from typing import Annotated, Any

import typer

from llm_eval_suite import __version__
from llm_eval_suite.core.config import Config
from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.loader import load_config
from llm_eval_suite.core.models import Run
from llm_eval_suite.core.registry import registry
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.packs import list_packs, pack_text
from llm_eval_suite.services.app import (
    Services,
    check_model,
    compare_stored_runs,
    execute_suite,
    get_run_or_fail,
    open_services,
)
from llm_eval_suite.services.compare import parse_tolerances

app = typer.Typer(help="Evaluate LLM products: RAG, hallucination, judge scoring and regressions.")
models_app = typer.Typer(help="Inspect and check the models defined in the config.")
app.add_typer(models_app, name="models")

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Project config file (default: ./llm-eval.yaml)."),
]

EXIT_FAILED = 1  # evaluation or comparison did not pass
EXIT_ERROR = 2  # bad input, config or environment


def _fail(exc: LLMEvalError) -> typer.Exit:
    typer.echo(f"Error: {exc}", err=True)
    return typer.Exit(EXIT_ERROR)


def _load(config_path: Path | None) -> Config:
    try:
        return load_config(project_path=config_path)
    except LLMEvalError as exc:
        raise _fail(exc) from exc


def _services(config_path: Path | None) -> Services:
    try:
        return open_services(_load(config_path))
    except LLMEvalError as exc:
        raise _fail(exc) from exc


def _summary(run: Run) -> str:
    summary = (
        f"{run.id}  {run.suite_name}  target={run.target}  status={run.status.value}  "
        f"pass_rate={run.pass_rate():.0%}  cases={len(run.case_results)}"
    )
    if run.unsure_count() > 0:
        summary += f"  unsure={run.unsure_count()}"
    return summary


@app.callback()
def root() -> None:
    """LLM Eval Suite command line interface."""


@app.command()
def version() -> None:
    """Print the version of the LLM Eval Suite."""
    typer.echo(__version__)


@app.command()
def run(
    suite_file: Annotated[Path, typer.Argument(help="Suite file (.yaml, .yml).")],
    target: Annotated[
        str | None, typer.Option("--target", "-t", help="Model name to test.")
    ] = None,
    config: ConfigOption = None,
    run_id: Annotated[str | None, typer.Option(help="Run id (default: generated).")] = None,
    resume: Annotated[bool, typer.Option(help="Continue the run with --run-id.")] = False,
    fail_under: Annotated[
        float | None, typer.Option(help="Exit with code 1 if the pass rate is below this (0-1).")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the run as JSON.")] = False,
) -> None:
    """Run a suite against a target model and store the result."""
    services = _services(config)
    try:
        suite = load_suite(suite_file)
        progress = None if as_json else _print_progress
        result = execute_suite(
            services, suite, target=target, run_id=run_id, resume=resume, on_event=progress
        )
    except LLMEvalError as exc:
        raise _fail(exc) from exc
    typer.echo(result.model_dump_json(indent=2) if as_json else _summary(result))
    if fail_under is not None and result.pass_rate() < fail_under:
        raise typer.Exit(EXIT_FAILED)


def _print_progress(event: dict[str, Any]) -> None:
    if event["type"] == "case_finished":
        mark = "pass" if event["passed"] else "FAIL"
        typer.echo(f"[{event['finished']}/{event['total']}] {event['case_id']}: {mark}", err=True)


@app.command()
def runs(
    config: ConfigOption = None,
    suite: Annotated[str | None, typer.Option(help="Only runs of this suite.")] = None,
    limit: Annotated[int, typer.Option(help="Maximum number of runs.")] = 20,
) -> None:
    """List stored runs, newest first."""
    services = _services(config)
    try:
        listed = services.storage.list_runs(suite_name=suite, limit=limit)
    except LLMEvalError as exc:
        raise _fail(exc) from exc
    if not listed:
        typer.echo("No runs found.")
    for item in listed:
        typer.echo(_summary(item))


@app.command()
def show(
    run_id: Annotated[str, typer.Argument(help="Run id.")],
    config: ConfigOption = None,
    all_cases: Annotated[bool, typer.Option("--all", help="Show passing cases too.")] = False,
) -> None:
    """Show one run and its failing cases."""
    services = _services(config)
    try:
        stored = get_run_or_fail(services, run_id)
    except LLMEvalError as exc:
        raise _fail(exc) from exc
    typer.echo(_summary(stored))
    for case in stored.case_results:
        if case.passed and not all_cases:
            continue
        typer.echo(f"- {case.case_id}: {'pass' if case.passed else 'FAIL'}")
        if case.output.error:
            typer.echo(f"    error: {case.output.error}")
        for result in case.results:
            typer.echo(
                f"    {result.evaluator}: {result.score:.2f} {'ok' if result.passed else 'FAIL'}"
                f" - {result.reason}"
            )


@app.command()
def compare(
    baseline: Annotated[str, typer.Argument(help="Baseline run id.")],
    current: Annotated[str, typer.Argument(help="Current run id.")],
    config: ConfigOption = None,
    tolerance: Annotated[float, typer.Option(help="Allowed score drop (0-1).")] = 0.0,
    strict_cases: Annotated[bool, typer.Option(help="Fail if any single case regressed.")] = False,
    evaluator_tolerance: Annotated[
        list[str] | None, typer.Option(help="Per-evaluator tolerance as NAME=VALUE (repeatable).")
    ] = None,
    pass_rate_tolerance: Annotated[
        float | None, typer.Option(help="Allowed pass rate drop (0-1). Default: --tolerance.")
    ] = None,
    min_pass_rate: Annotated[
        float | None, typer.Option(help="Minimum required pass rate (0-1). Default: not checked.")
    ] = None,
) -> None:
    """Compare two runs; exits with code 1 when the current run regressed."""
    services = _services(config)
    try:
        result = compare_stored_runs(
            services,
            baseline,
            current,
            tolerance,
            strict_cases,
            tolerances=parse_tolerances(evaluator_tolerance or []),
            pass_rate_tolerance=pass_rate_tolerance,
            min_pass_rate=min_pass_rate,
        )
    except LLMEvalError as exc:
        raise _fail(exc) from exc
    typer.echo(f"pass rate: {result.pass_rate_baseline:.0%} -> {result.pass_rate_current:.0%}")
    for item in result.evaluators:
        change = "missing" if item.delta is None else f"{item.delta:+.3f}"
        typer.echo(f"{item.evaluator}: {change}{'  REGRESSED' if item.regressed else ''}")
    for case_id, change_type in result.cases.items():
        if change_type.value in ("regressed", "fixed", "new", "removed"):
            typer.echo(f"case {case_id}: {change_type.value}")
    for note in result.notes:
        typer.echo(f"note: {note}")
    typer.echo("RESULT: " + ("pass" if result.passed else "REGRESSION"))
    if not result.passed:
        raise typer.Exit(EXIT_FAILED)


@models_app.command("list")
def models_list(config: ConfigOption = None) -> None:
    """List configured models and their providers."""
    loaded = _load(config)
    if not loaded.models:
        typer.echo("No models configured.")
    for name, model in sorted(loaded.models.items()):
        provider = loaded.providers[model.provider]
        typer.echo(f"{name}: {model.kind} {model.model} via {model.provider} ({provider.type})")


@models_app.command("check")
def models_check(
    name: Annotated[str | None, typer.Argument(help="Model name (default: all).")] = None,
    config: ConfigOption = None,
) -> None:
    """Send a tiny request to each model to see that it answers."""
    services = _services(config)
    names = [name] if name else sorted(services.config.models)
    failed = False
    for model_name in names:
        result = check_model(services.config, model_name)
        status = "ok" if result.ok else "FAILED"
        timing = f" ({result.latency_ms:.0f} ms)" if result.latency_ms is not None else ""
        typer.echo(f"{model_name}: {status}{timing} - {result.detail}")
        failed = failed or not result.ok
    if failed:
        raise typer.Exit(EXIT_FAILED)


_EXAMPLE_CONFIG = """\
providers:
  local-ollama: { type: ollama, base_url: http://localhost:11434 }
models:
  main:  { provider: local-ollama, model: llama3.1, params: { temperature: 0 } }
defaults:
  target: main
  judge: main
storage: { type: sqlite, path: ./.les/results.db }
runner: { concurrency: 2, timeout_s: 120, retries: 1 }
"""

_EXAMPLE_SUITE = """\
name: example
description: Starter suite - edit the cases and evaluators.
cases:
  - id: capital
    input: "What is the capital of France?"
    expected: "Paris"
evaluators:
  - type: contains
  - type: llm_judge
    config:
      rubric: "The answer must be correct and concise."
"""


@app.command()
def init(
    directory: Annotated[Path, typer.Argument(help="Where to create the files.")] = Path("."),
    force: Annotated[bool, typer.Option(help="Overwrite existing files.")] = False,
    pack: Annotated[str | None, typer.Option(help="Start from a bundled pack.")] = None,
) -> None:
    """Create a starter llm-eval.yaml and an example suite (or a pack)."""
    if pack is None:
        suite_file, suite_text = "example-suite.yaml", _EXAMPLE_SUITE
    else:
        try:
            suite_file, suite_text = f"{pack}-suite.yaml", pack_text(pack)
        except LLMEvalError as exc:
            raise _fail(exc) from exc
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in (("llm-eval.yaml", _EXAMPLE_CONFIG), (suite_file, suite_text)):
        path = directory / name
        if path.exists() and not force:
            typer.echo(f"Skipped {path} (exists, use --force)")
            continue
        path.write_text(content, encoding="utf-8")
        typer.echo(f"Created {path}")


@app.command()
def packs() -> None:
    """List the bundled suite packs."""
    for name in list_packs():
        typer.echo(name)


@app.command()
def export(
    run_id: Annotated[str, typer.Argument(help="Run to export.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="File or directory.")] = Path("."),
    fmt: Annotated[str, typer.Option("--format", "-f", help="Exporter name.")] = "html",
    config: ConfigOption = None,
) -> None:
    """Export a stored run as a standalone, shareable report."""
    try:
        services = _services(config)
        registry.discover()
        exporter = registry.get("exporters", fmt)()
        run = get_run_or_fail(services, run_id)
        path = exporter.export(run, output)
    except LLMEvalError as exc:
        raise _fail(exc) from exc
    typer.echo(f"Wrote {path}")


@app.command()
def serve(
    config: ConfigOption = None,
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
) -> None:
    """Start the web dashboard and HTTP API."""
    import uvicorn

    from llm_eval_suite.api import create_app

    api = create_app(_services(config))
    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.echo(
            "Warning: the dashboard has no authentication; anyone who can reach this host "
            "can read all stored runs.",
            err=True,
        )
    typer.echo(f"Dashboard at http://{host}:{port}/")
    uvicorn.run(api, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
