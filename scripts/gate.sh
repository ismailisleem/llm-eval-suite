#!/usr/bin/env bash
# Definition-of-Done gate. Exit non-zero on the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== pytest";        uv run pytest -q --cov=src/llm_eval_suite --cov-fail-under="${COV_MIN:-0}"
echo "== ruff check";    uv run ruff check .
echo "== ruff format";   uv run ruff format --check .
echo "== mypy";          uv run mypy src
echo "All checks passed"
