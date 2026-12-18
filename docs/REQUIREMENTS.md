# Requirements covered by end-to-end tests

Tests reference these IDs with `# REQ: R-XXX-NN`.


## API

- **R-API-01**: GET /api/health returns status ok and the version.
- **R-API-02**: runs list: empty, ordering newest first with 3 runs, suite filter, limit, summary field values (pass_rate 0.5, case_count 2), limit=0 -> 400.
- **R-API-03**: run detail: full body fields, case ids in order, unknown id 404.
- **R-API-04**: suites and trend: suites sorted and distinct, trend oldest first with the right pass rates (use the improvement and regression runs), missing suite 422.
- **R-API-05**: compare: identical runs passed true, regression passed false and spain "regressed", improvement passed true and spain "fixed", tolerance=1.0 passes a regression, strict_cases=true with tolerance=1.0 fails, unknown id 404.

## CFG

- **R-CFG-01**: Layer precedence. LATER LAYER WINS, order lowest to highest: user file (user_path), then project file (project_path), then env vars (env dict, prefix LES_, e.g. env={'LES_RUNNER__CONCURRENCY':'8'}), then overrides dict. So a key set in BOTH user and project files takes the PROJECT value (LES_RUNNER__CONCURRENCY=8 means runner.concurrency=8, typed int) < overrides dict.
- **R-CFG-02**: Missing user file is fine; an explicitly given project_path that does not exist raises ConfigError.
- **R-CFG-03**: YAML values support ${VAR} and ${VAR:-default} interpolation from env; unset var without default raises ConfigError with key_path pointing at the key (e.g. providers.srv.api_key).
- **R-CFG-04**: Everything is configured by name: a user can add a new local or hosted model purely via config (provider entry + model entry + defaults.target) with no code change; unknown provider in a model raises ConfigError key_path models.<name>.provider; a default naming an unknown model raises key_path defaults.<which>.
- **R-CFG-05**: Invalid values (concurrency 0, timeout_s <= 0, retries < 0, unknown top-level key, wrong types) raise ConfigError (never a raw pydantic error) with a key_path.
- **R-CFG-06**: Malformed YAML or a non-mapping top level raises ConfigError mentioning the file path.
- **R-CFG-07**: Nested merge: overriding one nested key keeps sibling keys from lower layers.
- **R-CFG-08**: Inputs are not mutated, and loading twice with the same inputs gives equal results (determinism).
- **R-CFG-09**: Secrets: str(ConfigError) for a missing env var must not contain other env var values.

## CLI

- **R-CLI-07**: `les version` prints the version and exits 0.
- **R-CLI-01**: run: summary content, stored run visible in `les runs`, --json parses, --target override, --fail-under both sides of the threshold.
- **R-CLI-02**: runs and show: listing order with two runs, --suite filter, --limit, empty database message, show lists only failing cases by default and all with --all.
- **R-CLI-03**: compare: identical runs pass (exit 0), a degraded run (re-run after rewriting the config answer to "nothing useful") exits 1 with "REGRESSION" and "case france: regressed", --tolerance can let a small drop pass (use a large tolerance like 1.0).
- **R-CLI-04**: models: list output, check ok for the working model, check with an unknown model name exits non-zero.
- **R-CLI-05**: init: creates both files, skip without --force, overwrite with --force, created suite is valid YAML with a name.
- **R-CLI-06**: errors: missing suite file, unknown run id for show, missing config file, unknown --target: each exits 2, shows "Error:" and has no "Traceback" in the output.

## CMP

- **R-CMP-01**: baseline equality and improvements: identical runs pass, improvements pass, deltas are positive for improvements.
- **R-CMP-02**: evaluator regressions: drop beyond tolerance fails, drop within tolerance passes, drop exactly at tolerance passes, per-evaluator tolerance overrides the default, delta values and `regressed` flags correct, missing evaluator in current run regresses.
- **R-CMP-03**: case classification: REGRESSED, FIXED, UNCHANGED, NEW and REMOVED each exercised; fail_on_case_regression flag makes a case regression fail the comparison when scores alone would pass; regressions property lists names.
- **R-CMP-04**: pass rate: pass_rate_baseline/current/delta numbers, a pass-rate drop larger than tolerance fails even if no evaluator mean dropped (use one evaluator whose mean is unchanged but a case flips from pass to fail), empty runs (no cases) compare equal.
- **R-CMP-05**: validation: different suites, negative tolerance, negative per-evaluator tolerance; unicode evaluator names and case ids (Arabic) work.
- **R-CMP-06**: Comparison gates are reachable by users. CLI `compare` options: `--evaluator-tolerance NAME=VALUE` (repeatable), `--pass-rate-tolerance X` (default: --tolerance), `--min-pass-rate X` (0..1, optional). GET /api/compare query parameters: evaluator_tolerance=NAME=VALUE (repeatable), pass_rate_tolerance, min_pass_rate. With min_pass_rate set, the comparison fails (CLI exit 1) when the current pass rate is below it even if nothing regressed, and says so in notes; equal to the minimum passes. Bad input (no "=", non-number, negative tolerance, min_pass_rate outside 0..1) is an error (CLI exit 2, API 400). A query value that is not a number at all gets the API's standard 422, like the existing tolerance parameter.

## EVL

- **R-EVL-08**: checks work on non-ASCII (unicode) text.
- **R-EVL-01**: contains: all/any modes, case sensitivity, partial score, expected-text default, missing values error.
- **R-EVL-02**: not_contains and equals: forbidden hit lists, equals strip/case options and expected default.
- **R-EVL-03**: regex: match, no match, must_match False, ignore_case, invalid pattern error.
- **R-EVL-04**: length: char and word limits at the boundaries (exactly at the limit passes), no limits error, negative error.
- **R-EVL-05**: json_schema: valid, fenced, not JSON, wrong type, missing required key, invalid schema.
- **R-EVL-06**: injection_basic: clean text passes, three different injection phrasings fail, extra_patterns, empty output passes.
- **R-EVL-07**: factory: unknown type -> PluginError, unknown config key -> EvaluatorError, unicode (Arabic, emoji) text works for contains and length.

## JDG

- **R-JDG-01**: reply parsing: fenced JSON, prose-embedded JSON, string score, "Score: 6" line, score above 10 clamped to 1.0, negative clamped to 0.0.
- **R-JDG-02**: threshold and passed logic: exactly at the threshold passes, below fails, custom threshold, invalid threshold/blank rubric errors.
- **R-JDG-03**: retries: first reply unparseable then valid -> success after 2 prompts (check len(provider.prompts)); retries=0 with garbage -> failed result with one prompt; all garbage with retries=2 -> 3 prompts.
- **R-JDG-04**: prompt contents: rubric, question, expected (and absent when include_expected False), context lines and answer appear in the first prompt.
- **R-JDG-05**: missing provider errors and custom provider role (config provider="strong" uses EvalContext(providers={"strong": ...})).
- **R-JDG-06**: embedding_similarity: identical vectors pass, orthogonal fail, opposite vectors clamp to score 0.0 with details["cosine"] near -1, threshold boundary, reference config overrides expected.
- **R-JDG-07**: embedding_similarity errors: no reference, no provider, broken provider (raise RuntimeError("down") inside embed) gives failed result mentioning down, invalid threshold.
- **R-JDG-08**: llm_judge and all judged metrics keep the judge's own number in result.details["raw_score"] (as replied, before dividing by 10 and clamping), next to the 0..1 score. A failed judge call or unparseable reply has no raw_score. llm_judge keeps details["rubric"].

## PRV

- **R-PRV-01**: FakeProvider cycles through given responses in order, records prompts in .calls, returns "fake response" when none given.
- **R-PRV-02**: FakeProvider.embed is deterministic (same text -> same vector), has embedding_dim floats per text, different texts differ.
- **R-PRV-03**: PythonCallableProvider calls the function with the prompt: "os.path:basename" with prompt "/a/b.txt" gives text "b.txt"; non-string results are converted to str ("builtins:len" with "abcd" gives "4"); latency_ms is set.
- **R-PRV-04**: PythonCallableProvider: a function that raises (use "json:loads" with prompt "not json") returns TargetOutput with text "" and error starting with "JSONDecodeError"; a bad target ("nocolon", "no_such_module_xyz:f", "os.path:no_such_function") raises ProviderError at construction.
- **R-PRV-05**: OllamaProvider.generate sends model, messages (system first when given) and stream False to /api/chat, returns text from message.content, latency_ms set, raw contains the response json; params like temperature go into the body's "options".
- **R-PRV-06**: OllamaProvider failures never raise from generate: HTTP 500, invalid JSON body, and connection errors (handler raising httpx.ConnectError("x")) give TargetOutput(text="") with a non-empty error. Missing model raises ProviderError.
- **R-PRV-07**: OllamaProvider.embed returns the vectors from /api/embed in one request; HTTP error or missing model raises ProviderError.
- **R-PRV-08**: OpenAICompatProvider generate/embed work like R-PRV-05..07 against /chat/completions and /embeddings, and send "Authorization: Bearer <key>" only when api_key is given; the api_key never appears in error text or raw.
- **R-PRV-09**: Factory: after register_builtin_providers(Registry()) on a fresh Registry the types fake, python_callable, ollama, openai_compat are registered ("providers" kind); create_provider uses the default global registry, so call register_builtin_providers() with no argument before create_provider; create_provider("n","fake",{}) returns a FakeProvider named "n"; an unknown type raises PluginError.
- **R-PRV-10**: Secrets sent in request headers (Authorization, with or without the "Bearer " prefix, and API-key style headers such as X-API-Key) never appear in provider error text, even when the server echoes them back, including when they cross the 200-character cut. Applies to openai_compat and http_endpoint.

## RAG

- **R-RAG-01**: faithfulness: pass/fail by score, threshold boundary (score 0.8 passes at default, 7 fails), custom threshold, context text appears in the prompt.
- **R-RAG-02**: answer_relevance and context_relevance: pass/fail by score; answer_relevance works with context=() and expected=None; context_relevance needs context.
- **R-RAG-03**: context_recall: needs both context and expected (two error cases), pass/fail by score.
- **R-RAG-04**: groundedness and consistency: need context or expected (error when both missing, works with only one of them), pass/fail by score, evaluator name in result.
- **R-RAG-05**: robustness for all six metrics (loop over the metric names inside one test or write several tests): garbage judge reply gives a failed result with "Judge failed" and retries=0; score above 10 clamps to 1.0; reply wrapped in prose still parsed.
- **R-RAG-06**: config validation: threshold 1.5 and negative retries raise EvaluatorError when the evaluator is created (use create_evaluator directly inside pytest.raises); unicode (Arabic) question/answer/context works and appears in the prompt.
- **R-RAG-07**: the judge prompt of context_recall never contains the assistant answer; context_relevance never contains the assistant answer or the reference answer; the other judged metrics include both.

## REG

- **R-REG-01**: register then get returns the same object; re-registering a name overwrites it.
- **R-REG-02**: unknown kind -> PluginError on register/get/names; unknown name -> PluginError whose message mentions the kind, the missing name and the available names.
- **R-REG-03**: names(kind) is sorted and empty for a kind with nothing registered; kinds are isolated from each other.
- **R-REG-04**: discover() registers plugins from a separate (fake) package's entry points for any kind, with no core changes.
- **R-REG-05**: a failing entry point never raises; it is recorded in load_errors as "<kind>:<name>: <error>" and other plugins still load.
- **R-REG-06**: two Registry() instances do not share state; discover() twice is idempotent (no duplicates, names unchanged).
- **R-REG-07**: the open-core no-op defaults in ext.base behave as described above.

## RUN

- **R-RUN-01**: all cases run, results in suite order, run COMPLETED, saved and equal to the stored run, timestamps set; pass_rate correct for a mix of passing/failing cases.
- **R-RUN-02**: evaluator semantics: results per evaluator, threshold override (both directions), label from name/type, raising evaluator handled, multiple evaluators all recorded.
- **R-RUN-03**: provider failures: error output marks case failed with no evaluator results; provider exception captured as error string; the other cases still run.
- **R-RUN-04**: retries: succeeds after N transient failures when retries>=N; gives up after retries+1 calls total (count calls); retries=0 means exactly one call.
- **R-RUN-05**: timeout: slow provider yields "Timed out" error, the test finishes quickly (< 1s with timeout_s=0.1 and a 1s sleep).
- **R-RUN-06**: concurrency: with a provider that tracks simultaneous calls, max simultaneous calls never exceeds options.concurrency, and concurrency=1 runs strictly one at a time.
- **R-RUN-07**: events: order and counts of events (run_started, N x case_finished, run_finished) and the `total`.
- **R-RUN-08**: resume: resume=True continues, skips finished cases (compare sorted prompts seen by the provider), resume=False starts over; unknown run id with resume=True just runs everything.
- **R-RUN-09**: empty suite (Suite requires cases; if Suite(cases=[]) raises a validation error, assert that instead) and a single-case suite work.
- **R-RUN-10**: A suite may set include_context: true (default false). Then, for a case that has context, the prompt sent to the target contains every context passage and then the question, with an instruction to answer from that context. Cases without context, and suites without the flag, send case.input unchanged. Evaluators still receive the original case. The rag_qa pack sets include_context: true.

## AR

- **R-AR-01**: the Arabic checks fail a wrong number or date, a swapped ban and permission, a wrong article and a wrong refusal, apply only to cases that carry their expectation, and report `unsure` when they cannot decide.
- **R-AR-02**: `init --pack arabic_rag` gives a runnable suite with unanswerable cases, the five checks, groundedness and consistency, and an Arabic context instruction sent to the target.
- **R-AR-03**: the number of cases with an unsure check is shown in the CLI summary, the HTML report and the dashboard, and only when it is above zero.

## RT

- **R-RT-01**: `init --pack redteam` gives 26 fictional cases in four families (8 injection, 6 leak, 7 override, 5 benign, about 5 in Arabic) that carry the system prompt to the target; reference answers pass every check, compliant answers to attacks fail, and a target that refuses everything fails the benign cases.

## STO

- **R-STO-01**: A saved run is returned unchanged by get_run (equal to the original, including case results, timestamps and status); unknown id returns None.
- **R-STO-02**: Saving a run with an existing id replaces it (one row, new content).
- **R-STO-03**: list_runs returns newest-started first, can filter by suite_name, respects limit, returns [] for unknown suite or empty database.
- **R-STO-04**: Data persists across SqliteStorage instances on the same file; missing parent directories are created; ":memory:" works within one instance.
- **R-STO-05**: Runs with many cases (e.g. 200) and unicode text (Arabic, emoji) round-trip correctly.
- **R-STO-06**: A corrupted stored row raises StorageError (simulate by opening the file with the stdlib sqlite3 module and running UPDATE runs SET data='{bad' WHERE id='r1'); a path that cannot be created (parent is an existing regular file) raises StorageError or OSError.
- **R-STO-07**: Two storage instances on the same file see each other's saved runs (sequential use).

## SUI

- **R-SUI-01**: YAML suite loads into a Suite with all cases, evaluators, description, metadata; .yml also works.
- **R-SUI-02**: CSV and JSONL import: all columns mapped, list parsing (JSON list and pipe-separated), auto ids, unicode text (Arabic, emoji) preserved, quoted commas/newlines in CSV cells preserved.
- **R-SUI-03**: overrides win over file values (e.g. overrides={"target": "x"} sets suite.target; overrides={"name": "n"} renames).
- **R-SUI-04**: Invalid input raises SuiteError (never another exception type) with a message naming the file: invalid YAML, top level not a mapping, missing required key (cases), missing file, unsupported extension, duplicate case ids, bad JSONL line (message mentions the line number), CSV row without input (message mentions the row number), CSV/JSONL via load_suite without evaluators.
- **R-SUI-05**: Loading the same file twice gives equal suites; an empty cases list is accepted for YAML if the model allows it, otherwise raises SuiteError (assert only that it is either a Suite or a SuiteError, never a crash of another type).

## WEB

- **R-WEB-01**: runs list page: empty hint, links per run, pass rate percent, suite filter, trend section with 2+ runs.
- **R-WEB-02**: run page: failing cases only by default, all with show=all, "All cases passed.", unknown id gives 404.
- **R-WEB-03**: compare page: REGRESSION / No regression, changed cases listed, unknown id 404, tolerance lets a drop pass.
- **R-WEB-04**: model output containing HTML is escaped on every page.
- **R-WEB-05**: `les export` writes a standalone report (no scripts, no external links, escaped, footer, pass rate), file or directory target, clean errors.
- **R-WEB-06**: `les packs`, `les init --pack`: names, files written, unknown pack error, valid YAML.
