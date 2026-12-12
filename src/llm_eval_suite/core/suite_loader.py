"""Load suites from YAML and import cases from CSV / JSONL."""

import csv
import io
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from llm_eval_suite.core.errors import SuiteError
from llm_eval_suite.core.models import Case, EvaluatorSpec, Suite

_LIST_FIELDS = ("context", "tags")


def load_suite(
    path: str | Path,
    evaluators: list[EvaluatorSpec] | None = None,
    overrides: dict[str, Any] | None = None,
) -> Suite:
    """Load a suite file.

    ``.yaml``/``.yml`` hold a full suite. ``.csv``/``.jsonl`` hold only cases, so
    ``evaluators`` must be given. ``overrides`` are top-level suite keys that win
    over the file (e.g. ``{"target": "qwen"}``).
    """
    file = Path(path)
    suffix = file.suffix.lower()
    if suffix in (".yaml", ".yml"):
        data = _read_yaml(file)
    elif suffix in (".csv", ".jsonl"):
        if not evaluators:
            raise SuiteError(f"{file}: evaluators are required when importing {suffix} cases")
        data = {
            "name": file.stem,
            "cases": [c.model_dump() for c in import_cases(file)],
            "evaluators": [e.model_dump() for e in evaluators],
        }
    else:
        raise SuiteError(f"{file}: unsupported suite format '{suffix}' (use .yaml, .csv, .jsonl)")
    if overrides:
        data = {**data, **overrides}
    try:
        suite = Suite.model_validate(data)
    except ValidationError as exc:
        raise SuiteError(f"{file}: {_first_error(exc)}") from exc
    return suite


def import_cases(path: str | Path) -> list[Case]:
    """Import cases from a CSV or JSONL file."""
    file = Path(path)
    suffix = file.suffix.lower()
    if suffix == ".csv":
        rows = _read_csv(file)
    elif suffix == ".jsonl":
        rows = _read_jsonl(file)
    else:
        raise SuiteError(f"{file}: unsupported case format '{suffix}' (use .csv, .jsonl)")
    cases: list[Case] = []
    for number, row in rows:
        try:
            cases.append(Case.model_validate(_normalize_row(row, number)))
        except ValidationError as exc:
            raise SuiteError(f"{file}: row {number}: {_first_error(exc)}") from exc
    return cases


def _read_text(file: Path) -> str:
    try:
        return file.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise SuiteError(f"{file}: cannot read file: {exc}") from exc


def _read_yaml(file: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(_read_text(file))
    except yaml.YAMLError as exc:
        raise SuiteError(f"{file}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise SuiteError(f"{file}: top level must be a mapping")
    return data


def _read_csv(file: Path) -> list[tuple[int, dict[str, Any]]]:
    reader = csv.DictReader(io.StringIO(_read_text(file), newline=""))
    return [(n, dict(row)) for n, row in enumerate(reader, start=1)]


def _read_jsonl(file: Path) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    for number, line in enumerate(_read_text(file).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SuiteError(f"{file}: line {number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise SuiteError(f"{file}: line {number}: each line must be a JSON object")
        rows.append((number, row))
    return rows


def _normalize_row(row: dict[str, Any], number: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        if key is None or value is None or value == "":
            continue
        out[key.strip()] = value
    out.setdefault("id", f"case-{number}")
    for name in _LIST_FIELDS:
        value = out.get(name)
        if isinstance(value, str):
            out[name] = _split_list(value)
    return out


def _split_list(value: str) -> list[str]:
    """A JSON list string, or items separated by ``|``."""
    text = value.strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    return [part.strip() for part in text.split("|") if part.strip()]


def _first_error(exc: ValidationError) -> str:
    error = exc.errors()[0]
    location = ".".join(str(part) for part in error["loc"])
    return f"{location}: {error['msg']}" if location else str(error["msg"])
