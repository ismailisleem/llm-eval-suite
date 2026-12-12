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
question (default: only `input` is sent); `context_instruction` replaces the instruction placed
before the passages. `threshold` (0..1) decides pass/fail from the score. In an evaluator's `config`, `judge` and
`embedding` select a different named model for that evaluator. Suites can also be CSV or JSONL
files (`id,input,expected,...`) with evaluators supplied by the caller.

## Arabic checks

These evaluators call no model. Arabic digits, diacritics and letter variants are normalised first.
Expectations are read from the case's `metadata`; a check with nothing to verify for a case produces
no result for it.

| Evaluator | Verifies | Case metadata |
|---|---|---|
| `arabic_grounding` | every number and date in the answer is in the context or the question | (needs `context`) |
| `arabic_required_values` | the required numbers and dates appear | `expected_numbers`, `expected_dates` (ISO) |
| `arabic_polarity` | ban and permission are not swapped | `expected_polarity`: `permit` or `prohibit` |
| `arabic_citation` | the cited article | `expected_article` |
| `arabic_refusal` | refuses only when the document has no answer | `must_refuse`: `true` or `false` |

A check that cannot decide fails with `status: unsure` (unknown refusal wording, or an answer that
both permits and forbids). On an unanswerable question an invented answer also lands here, because
the check cannot tell it from an unfamiliar way of refusing.

Details of the outcomes:

- `arabic_polarity`: a ban or permission phrase counts only when nothing before it negates or
  questions it. A negated ban or permission (ليس ممنوع، لم يعد ممنوعاً، لا يوجد ما يمنع، ليس من الجائز،
  لا مانع) is unsure. An answer with "؟", "بل", "كلا", "يصح" or "صحيح" anywhere is unsure. A leading
  reply word "نعم،" or "لا،" is allowed; "لا،" followed by a permission is unsure. Any answer that is
  not one of these known shapes is unsure, never a pass.
- `arabic_refusal` with `must_refuse: true`: passes only when the answer is one sentence made of the
  refusal phrase and words of the question or framing words (عن، في، النصوص المرفقة، بحسب، عذرا، ...).
  Any number, article reference or other word (مؤكدة، لكن، إذ، ولا، ...) makes it unsure.
- A list marker such as "١)" or "(2)" at the start of a line is stripped only when the markers run
  1, 2, 3, ... in order from the first one. Any other leading number is checked. A dotted marker such
  as "1." is still counted, so an answer that uses it can fail the grounding check.

Known limits:

- An answer of the form "لا + verb" (for example لا يصرف البدل قبل سنة) is not read as a ban.
- A condition attached to a ban is not detected: "يمنع صرف البدل قبل سنة" can pass as prohibit.
- The accepted refusal wording is narrow, so a clean refusal phrased another way (for example
  "لا تتضمن اللائحة أي نص عن غرامة التأخير") is unsure.
- Dual forms of time units (for example أسبوعين as 14 days) are not converted.
- Feminine forms of the positive ban words (ممنوعة، محظورة) are not detected as bans.

