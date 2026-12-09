"""Library of rendered and transcribed audio (interface only for now)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Literal

from notecast.stt.base import Transcript
from notecast.tts.base import RenderResult

EntryKind = Literal["tts", "transcript"]
SyncStatus = Literal["off", "pending", "synced", "error"]


@dataclasses.dataclass(frozen=True)
class Entry:
    """One library item; stored in SQLite and mirrored in the entry's ``meta.json``.

    Attributes:
        id: Unique id (also names the entry folder).
        kind: ``tts`` (rendered from a script) or ``transcript``.
        title: Display title.
        created_at: ISO 8601 timestamp in UTC.
        duration_s: Audio length.
        engine: Engine that produced the audio or transcript.
        voice: TTS voice, or an empty string for transcripts.
        dir: Entry folder.
        audio_file: Audio file name inside ``dir``.
        script_file: Script file name inside ``dir``, if any.
        source_path: Where the input came from, if any.
        transcript_files: Transcript file names inside ``dir``.
        verify_match_pct: Last verification score, if verified.
        position_s: Saved playback position.
        sync_status: ``off``, ``pending``, ``synced`` or ``error``.
        sync_error: Last sync error message, if any.
    """

    id: str
    kind: EntryKind
    title: str
    created_at: str
    duration_s: float
    engine: str
    voice: str
    dir: Path
    audio_file: str
    script_file: str | None = None
    source_path: str | None = None
    transcript_files: tuple[str, ...] = ()
    verify_match_pct: float | None = None
    position_s: float = 0.0
    sync_status: SyncStatus = "off"
    sync_error: str | None = None


def add_entry(
    kind: EntryKind,
    title: str,
    audio_path: Path,
    *,
    script_path: Path | None = None,
    source_path: Path | None = None,
    render: RenderResult | None = None,
    transcript: Transcript | None = None,
) -> Entry:
    """Copies the files into a new entry folder and records the entry.

    Args:
        kind: Entry kind.
        title: Display title.
        audio_path: Audio file to store.
        script_path: Script the audio was rendered from, if any.
        source_path: Original input location, if any.
        render: Render outcome for ``tts`` entries.
        transcript: Transcript for ``transcript`` entries.

    Returns:
        The stored entry.

    Raises:
        NotImplementedError: Always, until library storage is implemented.
    """
    raise NotImplementedError("library storage is not implemented yet")
