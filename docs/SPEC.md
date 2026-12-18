# LLM Eval Suite — Product Spec (v0.1)

Evaluation suite for LLM-based products: hallucination detection, RAG faithfulness,
semantic similarity, prompt checks, and LLM-as-a-judge scoring.

## Goals
- Real, usable v0.1 within one week. No throwaway MVP.
- Open-source core; paid features later as a separate "pro" package (open-core).
- **Everything configurable**: models, providers, judges, evaluators, thresholds, storage, UI.
- Usable by engineers (CLI/library) and by product owners (web dashboard, shareable reports).

## Non-goals (v0.1)
Auth/teams, hosted SaaS, production traffic monitoring, human annotation, agent evals (post v0.1).

## License and attribution
Apache-2.0 with a NOTICE file: anyone may use it, and redistributions/derivatives must keep the
NOTICE (credit to the author). Exported HTML reports carry an "Evaluated with LLM Eval Suite"
footer by default (removable in the future paid edition). Legally, attribution cannot be forced for
plain internal use under an open-source license; this is the standard, enforceable approach.

## Core concepts
| Concept | Meaning |
|---|---|
| **Provider** | A named, configured connection to something that produces text or embeddings (Ollama, OpenAI-compatible API, generic HTTP endpoint, Python callable). |
| **Target** | What is under test: a provider + model + params, or a customer's HTTP product endpoint. |
| **Suite** | YAML file: metadata, test cases, evaluators (+ per-evaluator config). Import from CSV/JSONL. |
| **Case** | Input, optional expected output, optional retrieved context, tags, metadata. |
| **Evaluator** | A plugin implementing one test type. Returns score (0..1), pass/fail, reason. |
| **Run** | One execution of a suite against a target. Stored. Comparable with other runs. |
| **Report** | Dashboard view + standalone exportable HTML. |
| **Pack** | Ready-made suite template for a use case (RAG QA, chatbot, extraction). |

## Evaluators in v0.1
- **Prompt checks:** `json_schema`, `regex`, `contains`, `not_contains`, `length`, `equals`, `injection_basic`.
- **Semantic:** `embedding_similarity` (threshold, configurable embedding provider).
- **Judge:** `llm_judge` (user-defined rubric, configurable judge provider/model, score + reasoning).
- **RAG:** `faithfulness`, `answer_relevance`, `context_relevance`, `context_recall`.
- **Hallucination:** `groundedness` (claims vs. context/reference), `consistency`.
- **Regression:** compare run vs. baseline run; fail if score drops beyond configured tolerance.

## Arabic document Q&A (v0.2)
Pack `arabic_rag` (fictional documents) with deterministic checks that need no model:
`arabic_grounding`, `arabic_required_values`, `arabic_polarity`, `arabic_citation`,
`arabic_refusal`, followed by `groundedness` and `consistency`. A check that cannot decide fails
with status `unsure`, and reports count those cases separately.

Pack `redteam` (fictional data) uses only `redteam_forbidden` and `redteam_required`: 26 cases for
injected instructions in documents, system prompt leaks, rule overrides and refusals of ordinary
requests, with reference answers that pass every check. The checks are rule-based and call no model.

## Configuration (first-class requirement)
Layered, later overrides earlier:
1. Built-in defaults
2. User config `~/.config/llm-eval-suite/config.yaml`
3. Project config `llm-eval.yaml`
4. Environment variables (`LES_*`) and `${ENV_VAR}` interpolation inside YAML
5. CLI flags

Everything is referenced **by name** and defined in config, never hard-coded:
```yaml
providers:
  local-ollama:  { type: ollama, base_url: http://localhost:11434 }
  my-server:     { type: openai_compat, base_url: https://llm.mycorp.com/v1, api_key: ${MY_KEY} }
  product-api:   { type: http_endpoint, url: https://app.example.com/chat, body_template: {...}, response_path: "$.answer" }
models:
  qwen:   { provider: local-ollama, model: qwen3-coder:30b, params: { temperature: 0 } }
  embed:  { provider: local-ollama, model: nomic-embed-text, kind: embedding }
defaults:
  target: qwen
  judge: qwen
  embedding: embed
evaluators:
  faithfulness: { threshold: 0.8, judge: qwen }
storage: { type: sqlite, path: ./.les/results.db }
runner:  { concurrency: 4, timeout_s: 60, retries: 2 }
```
Users add their own local or hosted models purely through config. Per-suite and per-evaluator
overrides are allowed at every level.

## Architecture rules (non-negotiable)
1. **Plugin-based.** Providers, evaluators, storage backends, exporters, notifiers, and dashboard
   routers are plugins registered through a registry fed by Python entry points
   (`llm_eval_suite.*` groups). Built-ins use the exact same mechanism as third-party plugins.
2. **Core depends on interfaces, never on implementations.** Core knows `Provider`, `Evaluator`,
   `StorageBackend`, `Exporter`; concrete classes are looked up by name.
3. **Open-core boundary.** Paid features ship as a separate package (`llm-eval-suite-pro`)
   that plugs into the same entry points. The OSS repo contains **no** pro code, only the
   extension points (auth provider, workspace/storage backend, scheduler, notifier, extra
   dashboard routers). An `edition`/feature-flag helper reports which plugins are active.
4. **Typed and validated.** Pydantic models for config, suites, results. Invalid config fails
   early with a clear message.
5. **UI is a client of the API.** Dashboard talks to the same service layer the CLI uses.
6. **Deterministic and testable.** Providers are mockable; every evaluator has unit tests with
   a fake provider; no network in unit tests.

## Tech stack
Python 3.12, `uv`, Pydantic v2, Typer (CLI), FastAPI + Jinja2 + HTMX + Chart.js (dashboard),
SQLite via SQLAlchemy (swappable backend), httpx, pytest, ruff, mypy.

## Definition of Done (every task)
Unit tests pass, build/import OK, `ruff` + `mypy` clean, no debug leftovers or secrets,
docs/docstrings for public interfaces, task acceptance criteria met.

## Release criteria for v0.1
- `les run suite.yaml --target <name>` works against Ollama, an OpenAI-compatible API, and a generic HTTP endpoint.
- All evaluators above work and are covered by tests.
- Dashboard: runs list, run detail with per-case drill-down, run comparison, score trend.
- Standalone HTML report export.
- Three packs (RAG QA, chatbot, extraction) with example data.
- End-to-end run on a real RAG product, documented in README.
