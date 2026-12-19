# LLM Eval Suite

Run repeatable tests against LLMs and RAG applications, compare results between releases, and
share case-level HTML reports. Use local Ollama models, OpenAI-compatible APIs, or your own
application's HTTP endpoint. Models, judges, evaluators and thresholds are configured by name.

## Quick start

Install Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).
Start Ollama and run `ollama pull llama3.1`, or set the model in the generated `llm-eval.yaml` to
one listed by `ollama list`. Run these commands from the cloned repository:

```bash
uv sync --locked
uv run les init my-eval --pack rag_qa
cd my-eval
uv run les models check
uv run les run rag_qa-suite.yaml --run-id baseline
uv run les show baseline --all
uv run les export baseline -o .les/report.html
```

`les init` creates `llm-eval.yaml` and `rag_qa-suite.yaml`. Results are stored in
`.les/results.db`. To browse them in a local dashboard, run `uv run les serve` and open
`http://127.0.0.1:8000/`.

## Test your application

1. Configure a [target provider](docs/configuration.md#configuration-reference) in
   `llm-eval.yaml`. For an HTTP API, set the request body template and the JSON path to the answer.
2. Build a [suite](docs/configuration.md#suites) with questions, expected answers or reference
   passages, and the evaluators you want to run. Suites can also load cases from CSV or JSONL.
3. Set `defaults.judge` to a separate model when you use judge-based evaluators. The starter config
   uses the same model for both roles, which can bias the scores.

The [RAG demo](examples/rag_demo/README.md) shows an end-to-end run against a small application.

## Commands

| Command | What it does |
|---|---|
| `les init [DIR] [--pack NAME] [--force]` | Create a starter config and example suite or pack |
| `les packs` | List bundled packs: `rag_qa`, `arabic_rag`, `chatbot`, `extraction`, `redteam` |
| `les run SUITE [--target M] [--fail-under X] [--json]` | Run a suite; exit 1 if the pass rate is below X |
| `les runs [--suite S] [--limit N]` / `les show RUN_ID [--all]` | Browse stored runs; failing cases first |
| `les compare BASE CUR [--tolerance X] [--strict-cases] [--evaluator-tolerance NAME=X] [--pass-rate-tolerance X] [--min-pass-rate X]` | Regression check between two runs (exit 1 on regression) |
| `les models list` / `les models check [NAME]` | Inspect and test configured models |
| `les export RUN_ID -o report.html` | Standalone, shareable HTML report |
| `les serve [--host H] [--port P]` | Web dashboard and JSON API |

Exit codes are `0` for success, `1` for a failed gate and `2` for a usage or configuration error.

## Using it in CI

Run the same suite against the candidate version of your application. The baseline and candidate
must be available in the same results database. In CI, restore the SQLite file containing the
approved baseline before comparing.

```bash
uv run les run rag_qa-suite.yaml --run-id "$GITHUB_SHA"
uv run les compare baseline "$GITHUB_SHA" --tolerance 0.02 --min-pass-rate 0.90
```

Use `uv run les run rag_qa-suite.yaml --fail-under 0.90` to gate a single run by pass rate.

## Evaluators

Prompt checks (`contains`, `not_contains`, `equals`, `regex`, `length`, `json_schema`,
`injection_basic`), semantic (`embedding_similarity`), judge (`llm_judge` with your own rubric), and
RAG metrics (`faithfulness`, `answer_relevance`, `context_relevance`, `context_recall`,
`groundedness`, `consistency`). Judge scores are 0-10 with high meaning good, normalised to 0..1.

## Arabic document Q&A

`les init --pack arabic_rag` creates 20 Arabic questions over three fictional documents. Rule-based
checks cover numbers, dates, permission and prohibition, article citations and whether an answer
should be given. See the [Arabic checks](docs/configuration.md#arabic-checks) and the
[judge evaluation on 50 labelled answers](examples/arabic_judge/README.md).

## Red-team example

`les init --pack redteam` creates 26 fictional cases for evaluating instruction handling and
refusal behaviour. See the [measurement example](examples/redteam/README.md) for results and
documented limitations.

## Documentation

- [Configuration and suite reference](docs/configuration.md)
- [Writing custom evaluators and providers](docs/plugins.md)

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
