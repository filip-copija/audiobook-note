"""TTS engine interface (Strategy pattern) and its factory.

Each engine (edge-tts, Piper) implements ``TTSEngine`` and registers a factory
under its config name; the pipeline asks ``engine_for(name)`` and never
imports a concrete engine. This keeps optional engines optional and lets a
fallback engine be swapped in without touching the pipeline.
"""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

from notecast.registry import Registry


@dataclasses.dataclass(frozen=True)
class RenderSettings:
    """How a script is rendered to audio.

    Attributes:
        engine: ``edge``, ``piper`` or ``auto`` (pick per job by connectivity).
        voice: Engine voice id.
        rate_pct: Speed change in percent; 0 is the engine's normal rate.
        paragraph_pause_s: Silence between utterances.
        chapter_pause_s: Silence before a chapter.
        m4b: Whether to also write an M4B with MP4 chapters.
    """

    engine: str = "auto"
    voice: str = ""
    rate_pct: int = 0
    paragraph_pause_s: float = 0.6
    chapter_pause_s: float = 1.5
    m4b: bool = False


@dataclasses.dataclass(frozen=True)
class RenderResult:
    """Outcome of a render.

    Attributes:
        mp3_path: Final MP3 with ID3 chapters.
        m4b_path: Optional M4B, or None.
        peaks_path: ``peaks.json`` with waveform peaks, next to the MP3.
        duration_s: Audio length.
        chapters: ``(title, start_s)`` pairs.
        line_starts: ``(line_no, start_s)`` per utterance, keyed by script line.
        engine: Engine actually used.
        voice: Voice actually used.
        cached_lines: Lines served from the line cache.
        synthesized_lines: Lines synthesized in this render.
    """

    mp3_path: Path
    m4b_path: Path | None
    peaks_path: Path
    duration_s: float
    chapters: tuple[tuple[str, float], ...]
    line_starts: tuple[tuple[int, float], ...]
    engine: str
    voice: str
    cached_lines: int
    synthesized_lines: int


class TTSEngine(abc.ABC):
    """One speech synthesis backend."""

    name: ClassVar[str]

    @abc.abstractmethod
    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        """Speaks ``text`` exactly as given and writes one audio file.

        Args:
            text: Words to speak; engines must not alter them.
            voice: Engine voice id.
            rate_pct: Speed change in percent.
            out_dir: Folder for the output file.

        Returns:
            Path of the audio file written in ``out_dir``.
        """

    @abc.abstractmethod
    def available(self) -> bool:
        """Returns whether the engine can run now (package, voice, network)."""


_ENGINES: Registry[TTSEngine] = Registry("TTS")


def register_engine(name: str, factory: Callable[[], TTSEngine]) -> None:
    """Registers a TTS engine factory under its config name."""
    _ENGINES.register(name, factory)


def engine_names() -> list[str]:
    """Returns the names of registered TTS engines."""
    return _ENGINES.names()


def engine_for(name: str) -> TTSEngine:
    """Creates the TTS engine registered as ``name``.

    Raises:
        KeyError: If the name is unknown; the message lists the registered engines.
    """
    return _ENGINES.create(name)
