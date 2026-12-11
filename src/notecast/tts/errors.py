"""Errors raised by TTS engines and the render pipeline."""

from __future__ import annotations


class TTSError(RuntimeError):
    """Base class for speech synthesis failures."""


class SynthesisError(TTSError):
    """An engine failed to synthesize a line after its retries.

    The render can be resumed: lines finished before the failure stay cached.
    """


class EngineUnavailable(TTSError):
    """The chosen engine cannot run (package, voice model or network missing)."""
