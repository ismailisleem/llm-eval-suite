# Architecture

## Layout (src layout, single distribution)
```
src/llm_eval_suite/
  core/        config loading/layering, registry, plugin discovery, base models, errors
  providers/   base.py (Provider, EmbeddingProvider) + ollama, openai_compat, http_endpoint, python_callable
  evaluators/  base.py (Evaluator) + prompt_checks/, semantic/, judge/, rag/, hallucination/, regression/
  runner/      suite execution: concurrency, retries, timeouts, result collection
  storage/     base.py (StorageBackend) + sqlite/
  reporting/   base.py (Exporter) + html_export/
  services/    application layer used by CLI and API (run_suite, compare_runs, list_runs...)
  api/         FastAPI app factory, routers (extensible by plugins)
  web/         Jinja templates + static assets (HTMX, Chart.js)
  cli/         Typer app (`les`)
  packs/       bundled pack templates (rag_qa, chatbot, extraction)
  ext/         extension-point interfaces for pro: AuthProvider, Notifier, Scheduler, WorkspaceBackend
tests/         mirrors src; fakes in tests/fakes
docs/          SPEC, ARCHITECTURE, configuration reference, plugin authoring guide
examples/      suites and configs
```

## Plugin registry
Entry-point groups: `llm_eval_suite.providers`, `.evaluators`, `.storage`, `.exporters`,
`.routers`, `.auth`, `.notifiers`, `.schedulers`. `core.registry.get(kind, name)` returns the
class; configuration instantiates by `type:` name. Built-ins are declared in this package's own
`pyproject.toml` entry points. Plugin load errors are reported, not fatal.

## Data flow
`config + suite` → `services.run_suite` → runner executes each case via the target provider →
each evaluator scores the case (may call judge/embedding providers) → results stored via
`StorageBackend` → API/CLI/exports read from storage through `services`.

## Evaluator contract
```python
class Evaluator(Protocol):
    name: str
    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult: ...
# EvalResult: score (0..1), passed (bool), reason (str), details (dict)
```
`EvalContext` gives access to configured providers (judge, embedding) and evaluator config.

## Open-core extension points
`ext/` defines interfaces only. The OSS default implementations are no-ops (single local user,
no auth). The pro package registers replacements through the same entry points.
