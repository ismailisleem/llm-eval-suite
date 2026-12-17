# Judge reliability on Arabic

`labelled.yaml` holds 50 answers to the `arabic_rag` questions, half marked correct and half
incorrect. `measure.py` runs `groundedness` and `consistency` on them with one or more Ollama models
and counts right decisions, false passes, false fails, unreadable replies and errors. A decision is
right when it matches the label. An error is a failed provider call (for example a timeout or an
HTTP error); it is counted in its own column, not as an unreadable reply. The first error message
per model is printed to stderr:

```bash
uv run python examples/arabic_judge/measure.py --base-url http://localhost:11434 \
  --model qwen3:14b --output results.md
```

## Results

Measured in December 2026, one run per model:

| Model | Right | False passes | False fails | Unreadable | Errors |
|-------|-------|--------------|-------------|------------|--------|
| qwen3:14b | 49 | 1 | 0 | 0 | 0 |
| gpt-oss:20b | 48 | 1 | 1 | 0 | 0 |
| phi4:14b | 47 | 3 | 0 | 0 | 0 |

This is a small set and a single run per model, so treat the differences between models as weak
evidence. Check a judge on your own data before relying on its verdicts.

One answer, `leave-carry-over`, was accepted by all three models. It says carrying leave over is
allowed but leaves out the 10-day limit the question asked for. It is labelled incorrect because it
is incomplete, not false. Whether an incomplete answer should pass is a decision for the product
owner; the label here is a choice, not a fact.
