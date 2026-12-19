# LLM Eval Suite

Configurable evaluation suite for LLM-based products: hallucination detection, RAG faithfulness,
semantic similarity, prompt checks, and LLM-as-a-judge scoring. Use it from the command line, from
Python, or through a web dashboard; share results as a standalone HTML report.

Everything is referenced **by name** and defined in config: models, providers, judges, evaluators,
thresholds, storage. Providers, evaluators, storage, exporters and dashboard routers are plugins.

Status: 0.2. Design: `docs/SPEC.md`, `docs/ARCHITECTURE.md`.

## Quick start

Before you start: install [Ollama](https://ollama.com) and run `ollama pull llama3.1`, or edit the
`models` section of `llm-eval.yaml` (created by `les init`) to name a model you already have
(`ollama list`). Without a reachable model every case fails.

```bash
uv sync --all-extras
uv run les init my-eval --pack rag_qa     # llm-eval.yaml + rag_qa-suite.yaml
cd my-eval
uv run les models check                    # is the configured model reachable?
uv run les run rag_qa-suite.yaml           # run, store, print a summary
uv run les serve                           # dashboard at http://127.0.0.1:8000/
```

Edit `llm-eval.yaml` to point at your own model or product (see `docs/configuration.md`).

By default `les init` uses one model (`main`) as both the target and the judge, so the model grades
its own answers, which can inflate scores. For results you rely on, set `defaults.judge` to a
different model in `llm-eval.yaml`.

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

Exit codes: `0` ok, `1` failed check or regression, `2` usage or configuration error.

## Using it in CI

```bash
les run suite.yaml --fail-under 0.9 --run-id "$GITHUB_SHA"
les compare baseline-run "$GITHUB_SHA" --tolerance 0.02
```

## Evaluators

Prompt checks (`contains`, `not_contains`, `equals`, `regex`, `length`, `json_schema`,
`injection_basic`), semantic (`embedding_similarity`), judge (`llm_judge` with your own rubric), and
RAG metrics (`faithfulness`, `answer_relevance`, `context_relevance`, `context_recall`,
`groundedness`, `consistency`). Judge scores are 0-10 with high meaning good, normalised to 0..1.

## Arabic document Q&A

`les init --pack arabic_rag` creates 20 Arabic questions over three fictional documents. Rule-based
checks catch wrong numbers and dates, swapped ban and permission, wrong article citations and
answers to unanswerable questions, before the judge scores meaning. See `docs/configuration.md`.
How reliably a model judges Arabic has not been measured yet (`examples/arabic_judge/`).

`les init --pack redteam` creates 26 fictional cases for injected instructions, system prompt leaks,
rule overrides and refusals of ordinary requests. The checks are rule-based (markers, system prompt
wording, required text), so they miss paraphrased or encoded leaks; see the limits in
`docs/configuration.md`.

## Documentation

- `docs/configuration.md`: config file reference.
- `docs/plugins.md`: write your own provider, evaluator, exporter or dashboard router.
- `docs/SPEC.md`, `docs/ARCHITECTURE.md`: design.

## License
Apache-2.0. See `LICENSE` and `NOTICE`. HTML reports carry an "Evaluated with LLM Eval Suite" footer.
