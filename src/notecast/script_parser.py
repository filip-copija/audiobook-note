"""Parser for audio scripts in format v1.

The parser never changes the words of an utterance: the text is kept byte for
byte after the ``X:`` prefix and one separating space. Long lines are split
for synthesis by ``split_long``, which only cuts at whitespace.
"""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path
from typing import Any, Literal, cast

Mode = Literal["lektor", "podcast"]
VoiceRole = Literal["meski", "zenski"]

DEFAULT_WPM = 140
MAX_LINE_CHARS = 400
MAX_PAUSE_S = 60.0
SUPPORTED_VERSION = 1
SPEAKERS = ("L", "A", "B")
_MODES: tuple[Mode, ...] = ("lektor", "podcast")
_ROLES: tuple[VoiceRole, ...] = ("meski", "zenski")
# Missing optional header keys fall back to the skill's own defaults.
_DEFAULT_VOICES: dict[str, dict[str, VoiceRole]] = {
    "lektor": {"L": "zenski"},
    "podcast": {"A": "zenski", "B": "meski"},
}

_HEADER_RE = re.compile(r"#\s*([A-Za-z]+)\s*:(.*)")
_UTTERANCE_RE = re.compile(r"([LAB]):")
_TAG_RE = re.compile(r"\[\s*([A-Za-z]+)\s*:(.*)\]")
_VOICE_RE = re.compile(r"([A-Za-z])=(\S+)")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])\s+")
_WHITESPACE_RE = re.compile(r"\s+")


class ScriptError(ValueError):
    """A script that does not follow format v1.

    Attributes:
        line_no: 1-based line number of the problem.
        message: Description in Polish, shown to the user.
    """

    def __init__(self, line_no: int, message: str) -> None:
        """Initializes the error with its line number and message."""
        super().__init__(line_no, message)
        self.line_no = line_no
        self.message = message

    def __str__(self) -> str:
        """Returns ``"linia {n}: {message}"``."""
        return f"linia {self.line_no}: {self.message}"


@dataclasses.dataclass(frozen=True)
class Utterance:
    """One spoken line.

    Attributes:
        speaker: ``L``, ``A`` or ``B``.
        text: The words exactly as written in the script.
        line_no: 1-based source line.
    """

    speaker: str
    text: str
    line_no: int


@dataclasses.dataclass(frozen=True)
class Chapter:
    """Start of a chapter (an MP3 chapter mark)."""

    title: str
    line_no: int


@dataclasses.dataclass(frozen=True)
class Pause:
    """Explicit silence, in seconds."""

    seconds: float
    line_no: int


Item = Utterance | Chapter | Pause


@dataclasses.dataclass(frozen=True)
class Script:
    """A parsed script.

    Attributes:
        title: Value of ``TYTUL``.
        mode: ``lektor`` or ``podcast``.
        voices: Speaker to voice role, e.g. ``{"L": "zenski"}``.
        version: Format version (always 1).
        items: Body items in source order.
    """

    title: str
    mode: Mode
    voices: dict[str, VoiceRole]
    version: int
    items: tuple[Item, ...]

    @property
    def utterances(self) -> list[Utterance]:
        """All utterances, in order."""
        return [item for item in self.items if isinstance(item, Utterance)]

    @property
    def chapters(self) -> list[Chapter]:
        """All chapter marks, in order."""
        return [item for item in self.items if isinstance(item, Chapter)]

    @property
    def word_count(self) -> int:
        """Number of spoken words."""
        return sum(len(utterance.text.split()) for utterance in self.utterances)

    def eta_seconds(self, wpm: int = DEFAULT_WPM) -> float:
        """Estimates the audio length: speech at ``wpm`` plus explicit pauses."""
        pauses = sum(item.seconds for item in self.items if isinstance(item, Pause))
        return self.word_count / wpm * 60 + pauses

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view for the UI bridge."""
        return {
            "title": self.title,
            "mode": self.mode,
            "voices": dict(self.voices),
            "version": self.version,
            "items": [
                {"type": type(item).__name__.lower(), **dataclasses.asdict(item)}
                for item in self.items
            ],
            "word_count": self.word_count,
            "eta_seconds": self.eta_seconds(),
        }


def parse_file(path: Path) -> Script:
    """Reads and parses a script file (UTF-8, optional BOM).

    Args:
        path: Script file.

    Returns:
        The parsed script.

    Raises:
        ScriptError: If the file is not valid UTF-8 or not valid format v1.
    """
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ScriptError(data.count(b"\n", 0, exc.start) + 1, "plik nie jest w UTF-8") from exc
    return parse(text)


def parse(text: str) -> Script:
    """Parses a script in format v1.

    Args:
        text: Whole script; CRLF, CR and a leading BOM are accepted.

    Returns:
        The parsed script.

    Raises:
        ScriptError: On the first line that breaks the format.
    """
    lines = text.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header: dict[str, tuple[int, str]] = {}
    body: list[tuple[int, str]] = []
    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if stripped.startswith("#"):
            if body:
                raise ScriptError(line_no, "nagłówek po początku treści")
            key, value = _parse_header_line(line_no, stripped)
            if key in header:
                raise ScriptError(line_no, f"powtórzony klucz nagłówka {key}")
            header[key] = (line_no, value)
        else:
            body.append((line_no, line))

    title, mode, voices, version = _parse_header(header)
    items = tuple(_parse_body_line(line_no, line, voices) for line_no, line in body)
    return Script(title=title, mode=mode, voices=voices, version=version, items=items)


def _parse_header_line(line_no: int, stripped: str) -> tuple[str, str]:
    match = _HEADER_RE.fullmatch(stripped)
    if match is None:
        raise ScriptError(line_no, "nagłówek musi mieć postać '# KLUCZ: wartość'")
    key = match.group(1).upper()
    if key not in ("TYTUL", "TRYB", "GLOSY", "WERSJA"):
        raise ScriptError(line_no, f"nieznany klucz nagłówka {key}")
    return key, match.group(2).strip()


def _parse_header(
    header: dict[str, tuple[int, str]],
) -> tuple[str, Mode, dict[str, VoiceRole], int]:
    if "TYTUL" not in header or not header["TYTUL"][1]:
        line_no = header["TYTUL"][0] if "TYTUL" in header else 1
        raise ScriptError(line_no, "brak tytułu (TYTUL)")
    title = header["TYTUL"][1]

    mode: Mode = "lektor"
    if "TRYB" in header:
        line_no, value = header["TRYB"]
        if value not in _MODES:
            raise ScriptError(line_no, f"TRYB musi być 'lektor' lub 'podcast', jest {value!r}")
        mode = value

    version = SUPPORTED_VERSION
    if "WERSJA" in header:
        line_no, value = header["WERSJA"]
        if value != str(SUPPORTED_VERSION):
            raise ScriptError(line_no, f"nieobsługiwana WERSJA {value!r} (obsługiwana: 1)")

    voices = dict(_DEFAULT_VOICES[mode])
    if "GLOSY" in header:
        voices = _parse_voices(*header["GLOSY"])
    return title, mode, voices, version


def _parse_voices(line_no: int, value: str) -> dict[str, VoiceRole]:
    voices: dict[str, VoiceRole] = {}
    for token in filter(None, re.split(r"[,\s]+", value)):
        match = _VOICE_RE.fullmatch(token)
        if match is None or match.group(1) not in SPEAKERS or match.group(2) not in _ROLES:
            raise ScriptError(
                line_no, f"GLOSY: oczekiwano X=meski|zenski (X: L, A, B), jest {token!r}"
            )
        speaker = match.group(1)
        if speaker in voices:
            raise ScriptError(line_no, f"GLOSY: mówca {speaker} podany dwa razy")
        voices[speaker] = cast(VoiceRole, match.group(2))
    if not voices:
        raise ScriptError(line_no, "GLOSY: brak mówców")
    return voices


def _parse_body_line(line_no: int, line: str, voices: dict[str, VoiceRole]) -> Item:
    content = line.lstrip()
    if match := _UTTERANCE_RE.match(content):
        speaker = match.group(1)
        if speaker not in voices:
            raise ScriptError(line_no, f"mówca {speaker} nie jest zadeklarowany w GLOSY")
        text = content[match.end() :].removeprefix(" ")
        if not text.strip():
            raise ScriptError(line_no, f"pusta wypowiedź {speaker}:")
        return Utterance(speaker=speaker, text=text, line_no=line_no)

    stripped = content.rstrip()
    if stripped.startswith("[") and stripped.endswith("]"):
        match = _TAG_RE.fullmatch(stripped)
        tag = match.group(1).upper() if match else ""
        value = match.group(2).strip() if match else ""
        if tag == "ROZDZIAL":
            if not value:
                raise ScriptError(line_no, "pusta nazwa rozdziału")
            return Chapter(title=value, line_no=line_no)
        if tag == "PAUZA":
            return Pause(seconds=_parse_pause(line_no, value), line_no=line_no)
        raise ScriptError(line_no, f"nieznany znacznik {stripped}")
    raise ScriptError(line_no, "nierozpoznana linia")


def _parse_pause(line_no: int, value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise ScriptError(line_no, f"PAUZA: {value!r} nie jest liczbą (np. 1.5)") from None
    if not (math.isfinite(seconds) and 0 < seconds <= MAX_PAUSE_S):
        raise ScriptError(line_no, f"PAUZA musi być w zakresie (0, {MAX_PAUSE_S:g}] s")
    return seconds


def split_long(text: str, limit: int = MAX_LINE_CHARS) -> list[str]:
    """Splits text for synthesis without touching any word.

    Cuts only at whitespace after ``.``, ``!``, ``?`` or ``…``, packing as many
    sentences into each chunk as fit. A sentence longer than ``limit`` is cut
    at the last whitespace before the limit. A single word longer than
    ``limit`` stays whole, so that chunk is longer than ``limit``.

    Invariant: ``" ".join(chunks).split() == text.split()``.

    Args:
        text: Utterance text.
        limit: Maximum chunk length in characters.

    Returns:
        ``[text]`` unchanged if it fits, else the chunks with edge whitespace removed.

    Raises:
        ValueError: If ``limit`` is not positive.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        # +1 so a break sitting exactly at the limit still counts.
        window = rest[: limit + 1]
        cut = _last_match(_SENTENCE_BREAK_RE, window) or _last_match(_WHITESPACE_RE, window)
        if cut is None:
            cut = _WHITESPACE_RE.search(rest, limit)
            if cut is None:
                break
        chunks.append(rest[: cut.start()])
        rest = rest[cut.end() :].lstrip()
    if rest:
        chunks.append(rest)
    return chunks


def _last_match(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None
