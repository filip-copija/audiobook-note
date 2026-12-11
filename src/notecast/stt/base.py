"""STT engine interface (Strategy pattern), its factory and the result types.

Each engine (local Whisper today) implements ``STTEngine`` and registers under
its config name; callers use ``engine_for(name)`` and never import a concrete
engine, so an optional engine stays optional.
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
class Word:
    """One recognized word with its timing (from Whisper word timestamps)."""

    start_s: float
    end_s: float
    word: str


@dataclasses.dataclass(frozen=True)
class Segment:
    """A timed piece of recognized speech.

    Attributes:
        start_s: Start time in seconds.
        end_s: End time in seconds.
        text: Recognized text.
        words: Timed words, if the engine produced them (verify needs them).
    """

    start_s: float
    end_s: float
    text: str
    words: tuple[Word, ...] = ()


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


DiffOp = Literal["missing", "extra", "changed", "spelling"]


@dataclasses.dataclass(frozen=True)
class WordDiff:
    """One difference between the script and what was heard.

    Attributes:
        op: ``missing`` (in script, not heard), ``extra`` (heard, not in
            script), ``changed``, or ``spelling`` (same words once
            normalized, e.g. "er-es-a" and "RSA"; not counted as an error).
        line_no: Script line the difference belongs to, if known.
        script_words: Words on the script side.
        heard_words: Words on the transcript side.
        approx_time_s: Approximate position in the audio, if known.
    """

    op: DiffOp
    line_no: int | None
    script_words: tuple[str, ...]
    heard_words: tuple[str, ...]
    approx_time_s: float | None


@dataclasses.dataclass(frozen=True)
class VerifyReport:
    """Word-level comparison of a script with a transcript of its audio.

    Attributes:
        match_pct: Share of script words heard as written (``spelling`` diffs
            count as matches), 0–100.
        diffs: Differences in script order.
    """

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
