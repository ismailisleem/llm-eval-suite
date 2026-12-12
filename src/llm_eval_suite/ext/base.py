from typing import Any, Protocol


class AuthProvider(Protocol):
    def authenticate(self, token: str | None) -> str | None: ...


class Notifier(Protocol):
    def notify(self, event: str, payload: dict[str, Any]) -> None: ...


class Scheduler(Protocol):
    def schedule(self, suite_name: str, cron: str) -> None: ...


class NoAuth:
    def authenticate(self, token: str | None) -> str | None:
        return "local"


class NoNotifier:
    def notify(self, event: str, payload: dict[str, Any]) -> None:
        pass


class NoScheduler:
    def schedule(self, suite_name: str, cron: str) -> None:
        pass
