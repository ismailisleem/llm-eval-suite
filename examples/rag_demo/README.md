# RAG demo

A tiny RAG product (`product.py`: keyword retrieval plus a local Ollama model) evaluated end to end.

```bash
uv sync --locked
cd examples/rag_demo
PYTHONPATH=. uv run les models check
PYTHONPATH=. uv run les run suite.yaml --run-id demo1
uv run les show demo1 --all
uv run les export demo1 -o .les/report.html
```

Requires Ollama with `qwen2.5-coder:14b` (change the model in `llm-eval.yaml` and `product.py`).

## Result of the first real run

3 of 4 cases pass (75%). The product answers the three factual questions correctly and says it
does not know about gift wrapping, which is the right behaviour. The `faithfulness` and
`answer_relevance` judges (same 14B model) nevertheless scored that correct refusal 0, because
a small judge treats "I don't know" as unsupported. Lessons:

- Use a stronger judge model for refusal cases, or add an evaluator that accepts refusals
  for cases tagged `unanswerable`.
- Judge reasons are stored per case, so a wrong verdict like this one is easy to spot in `les show`.
