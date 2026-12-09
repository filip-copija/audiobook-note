"""Name-to-factory registry behind the engine factories (``engine_for``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Maps engine names to factories, so callers pick an engine by config name.

    Engines register themselves at import time; a missing optional dependency
    simply means the engine never registers.
    """

    def __init__(self, kind: str) -> None:
        """Creates an empty registry.

        Args:
            kind: Label used in error messages, e.g. ``"TTS"``.
        """
        self._kind = kind
        self._factories: dict[str, Callable[[], T]] = {}

    def register(self, name: str, factory: Callable[[], T]) -> None:
        """Adds or replaces the factory for ``name``."""
        self._factories[name] = factory

    def names(self) -> list[str]:
        """Returns the registered names, sorted."""
        return sorted(self._factories)

    def create(self, name: str) -> T:
        """Builds the engine registered as ``name``.

        Raises:
            KeyError: If no engine has that name; the message lists the known ones.
        """
        try:
            factory = self._factories[name]
        except KeyError:
            known = ", ".join(self.names()) or "none"
            raise KeyError(f"unknown {self._kind} engine {name!r}; available: {known}") from None
        return factory()
