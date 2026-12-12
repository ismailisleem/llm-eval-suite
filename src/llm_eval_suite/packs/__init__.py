"""Ready-made suite templates (packs) bundled with the package."""

from importlib import resources

from llm_eval_suite.core.errors import LLMEvalError


def list_packs() -> list[str]:
    """Names of the bundled packs, sorted."""
    root = resources.files(__package__)
    return sorted(p.name[: -len(".yaml")] for p in root.iterdir() if p.name.endswith(".yaml"))


def pack_text(name: str) -> str:
    """YAML source of the pack ``name``; raises LLMEvalError if it does not exist."""
    available = list_packs()
    if name not in available:
        raise LLMEvalError(f"Unknown pack '{name}'. Available: {', '.join(available)}")
    return resources.files(__package__).joinpath(f"{name}.yaml").read_text(encoding="utf-8")
