"""Shared helpers for evaluators that ask a judge model for a score."""

import json
import re
from typing import Any

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.providers.base import Provider

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SCORE_LINE = re.compile(r"score\D{0,12}(-?\d+(?:\.\d+)?)", re.IGNORECASE)
_REASON_LINE = re.compile(r"(?:reason|explanation)\W{0,3}(.+)", re.IGNORECASE | re.DOTALL)

REPLY_FORMAT = (
    'Reply with ONLY a JSON object: {"score": <number between 0 and 10>, '
    '"reason": "<one or two sentences>"}'
)


def get_provider(ctx: EvalContext, role: str, evaluator: str) -> Any:
    """Return the provider configured for ``role`` or raise a clear EvaluatorError."""
    provider = ctx.providers.get(role)
    if provider is None:
        raise EvaluatorError(
            f"{evaluator}: no '{role}' provider configured (set defaults.{role} in the config)"
        )
    return provider


def _json_candidates(text: str) -> list[str]:
    candidates = [match.strip() for match in _FENCE.findall(text)]
    candidates.append(text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    return candidates


def parse_judge_reply(
    text: str, scale_max: float = 10.0, details: dict[str, Any] | None = None
) -> tuple[float, str] | None:
    """Parse a judge reply into (score 0..1, reason). Returns None if no score is found.

    Accepts a JSON object (bare, fenced, or embedded in prose) and falls back to a
    ``score: 7`` style line. Scores are clamped to the scale.
    """
    for candidate in _json_candidates(text):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "score" in data:
            try:
                raw = float(data["score"])
            except (TypeError, ValueError):
                continue
            if details is not None:
                details["raw_score"] = raw
            return _normalise(raw, scale_max), str(data.get("reason", "")).strip()
    found = _SCORE_LINE.search(text)
    if found is None:
        return None
    reason_match = _REASON_LINE.search(text)
    reason = reason_match.group(1).strip() if reason_match else ""
    raw = float(found.group(1))
    if details is not None:
        details["raw_score"] = raw
    return _normalise(raw, scale_max), reason


def _normalise(raw: float, scale_max: float) -> float:
    return min(1.0, max(0.0, raw / scale_max))


def ask_judge(
    provider: Provider,
    prompt: str,
    *,
    system: str | None = None,
    retries: int = 1,
    scale_max: float = 10.0,
    details: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """Ask the judge; retry with a format reminder when the reply cannot be parsed.

    Raises EvaluatorError with the reason when the judge errors or never gives a score.
    """
    last = "no reply"
    current = prompt
    for _ in range(retries + 1):
        output = provider.generate(current, system=system)
        if output.error:
            raise EvaluatorError(f"judge call failed: {output.error}")
        parsed = parse_judge_reply(output.text, scale_max, details)
        if parsed is not None:
            return parsed
        last = output.text.strip()[:120] or "empty reply"
        current = f"{prompt}\n\nYour previous reply could not be parsed. {REPLY_FORMAT}"
    raise EvaluatorError(f"judge reply could not be parsed: {last!r}")
