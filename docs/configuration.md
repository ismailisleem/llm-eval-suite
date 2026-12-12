# Configuration reference

Config is layered; later layers win: user (`~/.config/llm-eval-suite/config.yaml`) < project
(`llm-eval.yaml`, or `--config PATH`) < environment (`LES_*`, nested with `__`, e.g.
`LES_RUNNER__CONCURRENCY=8`) < overrides. `${VAR}` inside values is replaced from the environment,
so secrets never need to be written in the file. Unknown keys and bad references fail early with
the key path.

```yaml
providers:                 # how to talk to something
  local-ollama: { type: ollama, base_url: http://localhost:11434 }
  my-server:    { type: openai_compat, base_url: https://llm.example.com/v1, api_key: ${MY_KEY} }
  product-api:  { type: http_endpoint, url: https://app.example.com/chat,
                  body_template: { question: "{prompt}" }, response_path: "$.answer" }
models:                    # named model = provider + model id
  main:  { provider: local-ollama, model: llama3.1, params: { temperature: 0 } }
  embed: { provider: local-ollama, model: nomic-embed-text, kind: embedding }
  product: { provider: product-api, model: product }
defaults: { target: product, judge: main, embedding: embed }
evaluators:                # optional defaults merged under each suite evaluator's config
  llm_judge: { retries: 1 }
storage: { type: sqlite, path: ./.les/results.db }
runner: { concurrency: 4, timeout_s: 60, retries: 2 }
```

**Providers**: `ollama`, `openai_compat`, `http_endpoint` (any JSON endpoint: `{prompt}` and
`{system}` are substituted in `body_template`, `response_path` is a JSONPath subset such as
`$.data[0].text`), `python_callable` (your own function), `fake` (tests). Extra keys are passed to the
provider as options.

**Models** may be `kind: chat` (default) or `embedding`. `defaults` names the model used as the
evaluated `target`, as the `judge` and for `embedding` metrics; `--target` overrides it per run.

## Suites

```yaml
name: my-suite
cases:
  - { id: q1, input: "question", expected: "reference", context: ["retrieved passage"], tags: [x] }
evaluators:
  - { type: contains }
  - { type: llm_judge, name: polite, threshold: 0.7, config: { rubric: "Be polite.", judge: strong } }
```

Set `include_context: true` on a suite to send each case's `context` passages to the target with the
question (default: only `input` is sent). `threshold` (0..1) decides pass/fail from the score. In an evaluator's `config`, `judge` and
`embedding` select a different named model for that evaluator. Suites can also be CSV or JSONL
files (`id,input,expected,...`) with evaluators supplied by the caller.
