# Judge reliability on Arabic

**Not measured yet.** No claim is made about how reliably any model judges Arabic answers.

`labelled.yaml` holds 40 answers to the `arabic_rag` questions, half marked correct and half
incorrect. `measure.py` runs `groundedness` and `consistency` on them with one or more Ollama models
and counts right decisions, false passes, false fails, unreadable replies and errors. An error is a
failed provider call (for example a timeout or an HTTP error); it is counted in its own column, not
as an unreadable reply. The first error message per model is printed to stderr:

```bash
uv run python examples/arabic_judge/measure.py --base-url http://localhost:11434 \
  --model qwen3:14b --output results.md
```

A first attempt with two `qwen3` models returned mostly unreadable replies. Those may have been
provider call errors rather than unreadable text; this has not been verified, and errors are now
counted separately. Check a judge on your own data before relying on its verdicts.
