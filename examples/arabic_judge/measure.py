import argparse
import sys
import tempfile
from pathlib import Path

import yaml

from llm_eval_suite.core.models import TargetOutput
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.judged_metrics import Consistency, Groundedness
from llm_eval_suite.packs import pack_text
from llm_eval_suite.providers.ollama import OllamaProvider


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True, help="Base URL for the Ollama provider")
    parser.add_argument("--model", required=True, action="append", help="Model name")
    parser.add_argument("--output", help="Output file")
    return parser.parse_args()


def load_data():
    data_path = Path(__file__).with_name("labelled.yaml")
    with open(data_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_cases():
    with tempfile.TemporaryDirectory() as tmpdir:
        pack_path = Path(tmpdir) / "arabic_rag.yaml"
        with open(pack_path, "w", encoding="utf-8") as f:
            f.write(pack_text("arabic_rag"))
        suite = load_suite(pack_path)
        return {c.id: c for c in suite.cases}


CALL_ERROR = "Judge failed: judge call failed"


def evaluate_item(provider, case, label, answer):
    """Return (outcome, message). A provider error is reported apart from an unreadable reply."""
    metrics = [Groundedness(threshold=0.7), Consistency(threshold=0.7)]
    results = [
        m.evaluate(case, TargetOutput(text=answer), EvalContext(providers={"judge": provider}))
        for m in metrics
    ]
    for r in results:
        if r.reason.startswith(CALL_ERROR):
            return "error", r.reason
    for r in results:
        if r.reason.startswith("Judge failed"):
            return "unreadable", r.reason
    judged_correct = all(r.passed for r in results)
    outcome = (
        "right"
        if judged_correct == (label == "correct")
        else ("false_pass" if judged_correct else "false_fail")
    )
    return outcome, ""


def main():
    args = parse_args()
    data = load_data()
    cases = load_cases()
    wrong_decisions = []

    for model in args.model:
        provider = OllamaProvider(name="judge", base_url=args.base_url, model=model, timeout_s=600)
        items = len(data)
        right = 0
        false_passes = 0
        false_fails = 0
        unreadable = 0
        errors = 0
        first_error = None

        for item in data:
            case_id = item["case"]
            label = item["label"]
            answer = item["answer"]
            case = cases[case_id]

            result, message = evaluate_item(provider, case, label, answer)
            if result == "right":
                right += 1
            elif result == "false_pass":
                false_passes += 1
                wrong_decisions.append((model, case_id, label, answer))
            elif result == "false_fail":
                false_fails += 1
                wrong_decisions.append((model, case_id, label, answer))
            elif result == "unreadable":
                unreadable += 1
            elif result == "error":
                errors += 1
                if first_error is None:
                    first_error = message

            sys.stderr.write(f"Processed: {case_id}\n")
            sys.stderr.flush()

        if first_error is not None:
            sys.stderr.write(f"First error for {model}: {first_error}\n")
            sys.stderr.flush()

        output = (
            f"### Model: {model}\n\n"
            f"| Model | Items | Right | False passes | False fails | Unreadable | Errors |\n"
            f"|-------|-------|-------|--------------|-------------|------------|--------|\n"
            f"| {model} | {items} | {right} | {false_passes} | {false_fails} | {unreadable} "
            f"| {errors} |\n\n"
        )

        if args.output:
            with open(args.output, "a", encoding="utf-8") as f:
                f.write(output)

        print(output)

    lines = ["## Wrong decisions", ""] + [
        f"- {model} | {case_id} | labelled {label} | {answer}"
        for model, case_id, label, answer in wrong_decisions
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    if args.output:
        with open(args.output, "a", encoding="utf-8") as f:
            f.write(report)


if __name__ == "__main__":
    main()
