"""A tiny RAG product used as the evaluation target: keyword retrieval + a local model."""

import httpx

DOCS = [
    "Customers may return any product within 30 days of delivery for a full refund.",
    "Shipping is free for orders over 50 euros. Otherwise it costs 4.90 euros.",
    "We currently ship within the European Union only.",
    "Support is available Monday to Friday from 9:00 to 17:00 CET by email at help@example.com.",
]


def retrieve(question: str, k: int = 2) -> list[str]:
    words = {w.strip("?.,!").lower() for w in question.split() if len(w) > 3}
    scored = sorted(DOCS, key=lambda d: -len(words & {w.strip(".,").lower() for w in d.split()}))
    return scored[:k]


def answer(prompt: str, model: str = "qwen2.5-coder:14b") -> str:
    context = "\n".join(f"- {d}" for d in retrieve(prompt))
    full = (
        "Answer the question using only the context. If the context does not contain the "
        f"answer, say you don't know.\n\nContext:\n{context}\n\nQuestion: {prompt}\nAnswer:"
    )
    response = httpx.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": full, "stream": False, "options": {"temperature": 0}},
        timeout=300,
    )
    response.raise_for_status()
    return str(response.json()["response"]).strip()
