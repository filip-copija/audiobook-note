"""STT engine interface (Strategy pattern), its factory and the result types.

Whisper and Azure implement ``STTEngine`` and register under their config
name; callers use ``engine_for(name)`` so the cloud engine stays optional.
"""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Literal

from notecast.jobs import JobContext
from notecast.registry import Registry


@dataclasses.dataclass(frozen=True)
class Segment:
    """A timed piece of recognized speech."""

    start_s: float
    end_s: float
    text: str


@dataclasses.dataclass(frozen=True)
class Transcript:
    """Recognized speech of one audio file.

    Attributes:
        segments: Timed segments in order.
        language: Language code, e.g. ``pl``.
        engine: Engine that produced it.
        model: Model name, e.g. ``large-v3-turbo``.
    """

    segments: tuple[Segment, ...]
    language: str
    engine: str
    model: str


@dataclasses.dataclass(frozen=True)
class WordDiff:
    """One difference between the script and what was heard.

    Attributes:
        op: ``missing`` (in script, not heard), ``extra`` (heard, not in
            script) or ``changed``.
        script_words: Words on the script side.
        heard_words: Words on the transcript side.
        approx_time_s: Approximate position in the audio, if known.
    """

    op: Literal["missing", "extra", "changed"]
    script_words: tuple[str, ...]
    heard_words: tuple[str, ...]
    approx_time_s: float | None


@dataclasses.dataclass(frozen=True)
class VerifyReport:
    """Word-level comparison of a script with a transcript of its audio."""

    match_pct: float
    diffs: tuple[WordDiff, ...]


class STTEngine(abc.ABC):
    """One speech recognition backend."""

    name: ClassVar[str]

    @abc.abstractmethod
    def transcribe(self, path: Path, language: str, ctx: JobContext) -> Transcript:
        """Transcribes an audio file.

        Args:
            path: Audio file.
            language: Language code, e.g. ``pl``.
            ctx: Job context for progress reports and cancellation checks.

        Returns:
            The transcript.
        """

    @abc.abstractmethod
    def available(self) -> bool:
        """Returns whether the engine can run now (package, model, key)."""


_ENGINES: Registry[STTEngine] = Registry("STT")


def register_engine(name: str, factory: Callable[[], STTEngine]) -> None:
    """Registers an STT engine factory under its config name."""
    _ENGINES.register(name, factory)


def engine_names() -> list[str]:
    """Returns the names of registered STT engines."""
    return _ENGINES.names()


def engine_for(name: str) -> STTEngine:
    """Creates the STT engine registered as ``name``.

    Raises:
        KeyError: If the name is unknown; the message lists the registered engines.
    """
    return _ENGINES.create(name)
