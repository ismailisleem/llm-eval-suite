# Writing plugins

Plugins are discovered through Python entry points; no change to this repository is needed. Groups:
`llm_eval_suite.providers`, `.evaluators`, `.storage`, `.exporters`, `.routers` (plus `.auth`,
`.notifiers`, `.schedulers` reserved for extensions).

```toml
# your package's pyproject.toml
[project.entry-points."llm_eval_suite.evaluators"]
shouting = "my_pkg.evaluators:Shouting"
```

Once installed, `type: shouting` works in any suite.

## Evaluator

The class is created with the evaluator's `config` keys as keyword arguments.

```python
from llm_eval_suite.core.models import Case, EvalResult, TargetOutput
from llm_eval_suite.evaluators.base import EvalContext


class Shouting:
    name = "shouting"

    def __init__(self, max_caps_ratio: float = 0.5) -> None:
        self.max_caps_ratio = max_caps_ratio

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        letters = [c for c in output.text if c.isalpha()]
        ratio = sum(c.isupper() for c in letters) / len(letters) if letters else 0.0
        return EvalResult(evaluator=self.name, score=1 - ratio, passed=ratio <= self.max_caps_ratio,
                          reason=f"{ratio:.0%} capitals")
```

Scores are 0..1. `ctx.providers` holds the judge and embedding providers by role
(`"judge"`, `"embedding"`, `"model:<name>"`).

## Provider

`name: str` and `generate(prompt, *, system=None, **params) -> TargetOutput`. Embedding providers
also implement `embed(texts) -> list[list[float]]`. Constructor arguments come from the provider
entry in the config. Return `TargetOutput(text="", error="...")` for failures the runner may retry.

## Exporter

`name: str` and `export(run, dest: Path) -> Path`; used by `les export RUN_ID --format NAME`.

## Dashboard router

Register a factory `(services) -> fastapi.APIRouter` in `llm_eval_suite.routers`; it is mounted by
`les serve` next to the built-in dashboard and API.

## Storage

Implement the `StorageBackend` protocol (`save_run`, `get_run`, `list_runs`) and select it with
`storage: { type: NAME }`.
