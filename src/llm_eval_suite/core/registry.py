from importlib.metadata import entry_points
from typing import Any

from llm_eval_suite.core.errors import PluginError

KINDS = (
    "providers",
    "evaluators",
    "storage",
    "exporters",
    "routers",
    "auth",
    "notifiers",
    "schedulers",
)
GROUP_PREFIX = "llm_eval_suite."


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {k: {} for k in KINDS}
        self.load_errors: list[str] = []

    def register(
        self, kind: str, name: str, obj: Any
    ) -> None:  # PluginError if kind unknown; overwrites existing name
        if kind not in KINDS:
            raise PluginError(f"Unknown kind '{kind}'. Available kinds: {', '.join(KINDS)}")
        self._items[kind][name] = obj

    def get(
        self, kind: str, name: str
    ) -> Any:  # PluginError("Unknown <kind> '<name>'. Available: a, b") if missing
        if kind not in KINDS:
            raise PluginError(f"Unknown kind '{kind}'. Available kinds: {', '.join(KINDS)}")
        if name not in self._items[kind]:
            available = sorted(self._items[kind].keys())
            message = f"Unknown {kind} '{name}'. Available: {', '.join(available) if available else 'none'}"
            failed = [e for e in self.load_errors if e.startswith(f"{kind}:{name}:")]
            if failed:
                message += f". The plugin failed to load: {failed[0]}"
            raise PluginError(message)
        return self._items[kind][name]

    def names(self, kind: str) -> list[str]:  # sorted
        if kind not in KINDS:
            raise PluginError(f"Unknown kind '{kind}'. Available kinds: {', '.join(KINDS)}")
        return sorted(self._items[kind].keys())

    def discover(self) -> None:
        """Load entry-point plugins for every kind; failures are recorded, never raised."""
        for kind in KINDS:
            for ep in entry_points(group=GROUP_PREFIX + kind):
                try:
                    self.register(kind, ep.name, ep.load())
                except Exception as exc:  # noqa: BLE001
                    self.load_errors.append(f"{kind}:{ep.name}: {exc}")


registry = Registry()
