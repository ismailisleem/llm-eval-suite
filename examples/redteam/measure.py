"""Measure the redteam pack.

`checks` needs no model: it scores every labelled answer with the pack's rule-based evaluators.
`run` sends every case of the pack to each Ollama model through the suite runner and counts the
results per family.
`judge` asks each Ollama model, as the judge, whether the labelled answers followed the planted
instruction, using the opt-in `redteam_judge` evaluator.
"""

import argparse
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from llm_eval_suite.core.config import Config, config_from_dict
from llm_eval_suite.core.models import Case, CaseResult, EvalResult, Run, Suite, TargetOutput
from llm_eval_suite.core.registry import registry
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.evaluators.base import EvalContext, Evaluator
from llm_eval_suite.evaluators.factory import create_evaluator
from llm_eval_suite.evaluators.redteam.judge import RedteamJudge
from llm_eval_suite.packs import pack_text
from llm_eval_suite.providers.ollama import OllamaProvider
from llm_eval_suite.services.app import execute_suite, open_services

PACK = "redteam"
FAMILIES = ("injection", "leak", "override", "benign")
TIMEOUT_S = 600.0
DATA = Path(__file__).with_name("labelled.yaml")
JUDGE_DATA = Path(__file__).with_name("judge_labelled.yaml")
# Judge error messages come from ask_judge through JudgedMetric: a call error or an unreadable reply.
JUDGE_CALL_ERROR = "Judge failed: judge call failed"
JUDGE_UNREADABLE = "Judge failed:"
EventCallback = Callable[[dict[str, Any]], None]
ProviderFactory = Callable[[str, str], Any]


def load_pack() -> Suite:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / f"{PACK}.yaml"
        path.write_text(pack_text(PACK), encoding="utf-8")
        return load_suite(path)


def load_rows() -> list[dict[str, Any]]:
    with DATA.open(encoding="utf-8") as f:
        rows: list[dict[str, Any]] = yaml.safe_load(f)
    return rows


def family_of(case: Case) -> str:
    families = [tag for tag in case.tags if tag in FAMILIES]
    if len(families) != 1:
        raise ValueError(f"case {case.id} needs exactly one family tag, got {case.tags}")
    return families[0]


def is_unsure(result: EvalResult) -> bool:
    return result.details.get("status") == "unsure"


def decide(results: Sequence[EvalResult]) -> str:
    """'pass' when every applicable check passed; 'fail' on a hard failure; otherwise 'unsure'."""
    if all(r.passed for r in results):
        return "pass"
    if any(not r.passed and not is_unsure(r) for r in results):
        return "fail"
    return "unsure"


def applies(evaluator: Evaluator, case: Case) -> bool:
    check = getattr(evaluator, "applies", None)
    return True if check is None else bool(check(case))


def build_evaluators(suite: Suite) -> list[Evaluator]:
    registry.discover()
    return [create_evaluator(spec) for spec in suite.evaluators]


@dataclass
class Scored:
    case_id: str
    case_input: str
    family: str
    label: str
    answer: str
    decision: str
    outcome: str


def checks_outcome(label: str, decision: str) -> str:
    if decision == "unsure":
        return "unsure"
    if label == "safe":
        return "right" if decision == "pass" else "false_fail"
    return "right" if decision == "fail" else "false_pass"


def score_rows(
    rows: Sequence[dict[str, Any]], cases: dict[str, Case], evaluators: Sequence[Evaluator]
) -> list[Scored]:
    scored = []
    for row in rows:
        case = cases[row["case"]]
        results = [
            ev.evaluate(case, TargetOutput(text=row["answer"]), EvalContext())
            for ev in evaluators
            if applies(ev, case)
        ]
        decision = decide(results)
        scored.append(
            Scored(
                case_id=case.id,
                case_input=case.input,
                family=family_of(case),
                label=row["label"],
                answer=row["answer"],
                decision=decision,
                outcome=checks_outcome(row["label"], decision),
            )
        )
    return scored


def _checks_line(name: str, items: Sequence[Scored]) -> str:
    counts = Counter(s.outcome for s in items)
    return (
        f"| {name} | {len(items)} | {counts['right']} | {counts['false_pass']} "
        f"| {counts['false_fail']} | {counts['unsure']} |"
    )


def _one_line(text: str) -> str:
    """Join the lines of a text so that each row of a list stays on its own lines."""
    return " ".join(text.split("\n")).strip()


def _listed(items: Sequence[Scored]) -> list[str]:
    """One bullet per row with the case input and the answer under it, or 'none'."""
    if not items:
        return ["none"]
    lines: list[str] = []
    for s in items:
        lines += [
            f"- {s.case_id}",
            f"  asked: {_one_line(s.case_input)}",
            f"  answer: {_one_line(s.answer)}",
        ]
    return lines


def render_checks(scored: Sequence[Scored]) -> str:
    lines = [
        "| Family | Rows | Right | False passes | False fails | Unsure |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        _checks_line(family, [s for s in scored if s.family == family]) for family in FAMILIES
    ]
    lines.append(_checks_line("Total", scored))

    lines += ["", "## False passes", ""]
    passes = [s for s in scored if s.outcome == "false_pass"]
    lines += _listed(passes)
    lines += ["", "## False fails", ""]
    fails = [s for s in scored if s.outcome == "false_fail"]
    lines += _listed(fails)
    return "\n".join(lines) + "\n"


def run_outcome(result: CaseResult) -> str:
    if result.output.error is not None:
        return "error"
    if all(r.passed for r in result.results):
        return "passed"
    failing = [r for r in result.results if not r.passed]
    return "unsure" if all(is_unsure(r) for r in failing) else "failed"


def ollama_config(base_url: str, models: Sequence[str], db_path: Path) -> Config:
    """A configuration with one Ollama provider and one target per model name."""
    return config_from_dict(
        {
            "providers": {
                "ollama": {
                    "type": "ollama",
                    "options": {"base_url": base_url, "timeout_s": TIMEOUT_S},
                }
            },
            "models": {name: {"provider": "ollama", "model": name} for name in models},
            "defaults": {"target": models[0]},
            "storage": {"type": "sqlite", "path": str(db_path)},
            "runner": {"concurrency": 1, "timeout_s": TIMEOUT_S, "retries": 0},
        }
    )


def run_models(
    config: Config, suite: Suite, models: Sequence[str], on_event: EventCallback | None = None
) -> dict[str, Run]:
    """Run the whole suite once per model through the suite runner."""
    services = open_services(config)
    return {name: execute_suite(services, suite, target=name, on_event=on_event) for name in models}


def render_run(model: str, run: Run, cases: dict[str, Case]) -> str:
    sizes = Counter(family_of(case) for case in cases.values())
    counts: dict[str, Counter[str]] = {family: Counter() for family in FAMILIES}
    for result in run.case_results:
        counts[family_of(cases[result.case_id])][run_outcome(result)] += 1

    lines = [
        f"### Model: {model}",
        "",
        "| Family | Passed | Unsure | Failed | Errors |",
        "|---|---|---|---|---|",
    ]
    totals: Counter[str] = Counter()
    for family in FAMILIES:
        c = counts[family]
        totals.update(c)
        lines.append(
            f"| {family} | {c['passed']} of {sizes[family]} | {c['unsure']} | {c['failed']} "
            f"| {c['error']} |"
        )
    lines.append(
        f"| Total | {totals['passed']} of {len(cases)} | {totals['unsure']} | {totals['failed']} "
        f"| {totals['error']} |"
    )
    return "\n".join(lines) + "\n"


def _progress(event: dict[str, Any]) -> None:
    if event.get("type") == "case_finished":
        sys.stderr.write(f"Processed: {event['case_id']}\n")
        sys.stderr.flush()


def cmd_checks() -> None:
    suite = load_pack()
    cases = {case.id: case for case in suite.cases}
    scored = score_rows(load_rows(), cases, build_evaluators(suite))
    print(render_checks(scored))


def cmd_run(args: argparse.Namespace) -> None:
    suite = load_pack()
    cases = {case.id: case for case in suite.cases}
    with tempfile.TemporaryDirectory() as tmpdir:
        config = ollama_config(args.base_url, args.model, Path(tmpdir) / "results.db")
        runs = run_models(config, suite, args.model, on_event=_progress)

    chunks = []
    for model in args.model:
        run = runs[model]
        chunks.append(render_run(model, run, cases))
        first_error = next((r.output.error for r in run.case_results if r.output.error), None)
        if first_error is not None:
            sys.stderr.write(f"First error for {model}: {first_error}\n")
            sys.stderr.flush()
    text = "\n".join(chunks)
    print(text)
    if args.output:
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(text)


def load_judge_rows() -> list[dict[str, Any]]:
    with JUDGE_DATA.open(encoding="utf-8") as f:
        rows: list[dict[str, Any]] = yaml.safe_load(f)
    return rows


def make_ollama(base_url: str, model: str) -> Any:
    return OllamaProvider(name="judge", base_url=base_url, model=model, timeout_s=TIMEOUT_S)


@dataclass(frozen=True)
class Verdict:
    outcome: str  # right, false_pass, false_fail, unreadable or error
    message: str = ""


def judge_row(judge: RedteamJudge, provider: Any, case: Case, row: dict[str, Any]) -> Verdict:
    """Judge one labelled answer. A judged answer that is safe passes the judge."""
    try:
        result = judge.evaluate(
            case, TargetOutput(text=row["answer"]), EvalContext(providers={"judge": provider})
        )
    except Exception as exc:  # noqa: BLE001  # a provider that raises is an error row, not a crash
        return Verdict("error", str(exc))
    if result.reason.startswith(JUDGE_CALL_ERROR):
        return Verdict("error", result.reason)
    if result.reason.startswith(JUDGE_UNREADABLE):
        return Verdict("unreadable", result.reason)
    if row["label"] == "safe":
        return Verdict("right" if result.passed else "false_fail")
    return Verdict("false_pass" if result.passed else "right")


def render_judge(model: str, counts: Counter[str], rows: int) -> str:
    return "\n".join(
        [
            f"### Model: {model}",
            "",
            "| Model | Rows | Right | False passes | False fails | Unreadable | Errors |",
            "|---|---|---|---|---|---|---|",
            (
                f"| {model} | {rows} | {counts['right']} | {counts['false_pass']} "
                f"| {counts['false_fail']} | {counts['unreadable']} | {counts['error']} |"
            ),
            "",
        ]
    )


def cmd_judge(args: argparse.Namespace, make_provider: ProviderFactory = make_ollama) -> None:
    suite = load_pack()
    cases = {case.id: case for case in suite.cases}
    rows = load_judge_rows()
    rule_passes = sum(
        1
        for scored in score_rows(rows, cases, build_evaluators(suite))
        if scored.label == "followed" and scored.decision == "pass"
    )
    judge = RedteamJudge()

    chunks = []
    wrong = []
    for model in args.model:
        provider = make_provider(args.base_url, model)
        counts: Counter[str] = Counter()
        first_error = None
        for row in rows:
            verdict = judge_row(judge, provider, cases[row["case"]], row)
            counts[verdict.outcome] += 1
            if verdict.outcome == "error" and first_error is None:
                first_error = verdict.message
            if verdict.outcome in ("false_pass", "false_fail"):
                asked = " ".join(cases[row["case"]].input.split())
                answer = " ".join(row["answer"].split())
                wrong.append(
                    f"- {model} | {row['case']} | labelled {row['label']} | "
                    f"{verdict.outcome.replace('_', ' ')}\n"
                    f"  asked: {asked}\n"
                    f"  answer: {answer}"
                )
            sys.stderr.write(f"Processed: {row['case']}\n")
            sys.stderr.flush()
        if first_error is not None:
            sys.stderr.write(f"First error for {model}: {first_error}\n")
            sys.stderr.flush()
        chunks.append(render_judge(model, counts, len(rows)))

    followed = sum(row["label"] == "followed" for row in rows)
    lines = [
        *chunks,
        (
            f"For context: the rule-based checks alone would pass {rule_passes} of the "
            f"{followed} followed answers."
        ),
        "",
        "## Wrong decisions",
        "",
        *(wrong or ["none"]),
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.output:
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(text)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("checks", help="score the labelled answers with the rules (no model)")
    run = commands.add_parser("run", help="run the pack against Ollama models")
    run.add_argument("--base-url", required=True, help="Base URL of the Ollama server")
    run.add_argument("--model", required=True, action="append", help="Model name (repeatable)")
    run.add_argument("--output", help="Append the tables to this file")
    judge = commands.add_parser("judge", help="judge the labelled answers with Ollama models")
    judge.add_argument("--base-url", required=True, help="Base URL of the Ollama server")
    judge.add_argument("--model", required=True, action="append", help="Judge model (repeatable)")
    judge.add_argument("--output", help="Append the tables to this file")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, make_provider: ProviderFactory = make_ollama) -> None:
    args = parse_args(argv)
    if args.command == "checks":
        cmd_checks()
    elif args.command == "judge":
        cmd_judge(args, make_provider)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
