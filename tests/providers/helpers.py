from llm_eval_suite.core.models import TargetOutput


def echo(prompt: str) -> str:
    return prompt


def return_target_output(prompt: str) -> TargetOutput:
    return TargetOutput(text="x")


def raises(prompt: str) -> None:
    raise ValueError("boom")
