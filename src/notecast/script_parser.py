"""Parser for audio scripts in format v1.

The parser never changes the words of an utterance: the text is kept byte for
byte after the ``X:`` prefix and one separating space. Long lines are split
for synthesis by ``split_long``, which only cuts at whitespace.

The parser does not stop at the first problem. It collects every
``ScriptIssue`` and raises one ``ScriptError`` carrying all of them, so the
user can fix the whole file at once. It only reports problems; it never
repairs the script.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

Mode = Literal["lektor", "podcast"]
VoiceRole = Literal["meski", "zenski"]

DEFAULT_WPM = 140
MAX_LINE_CHARS = 400
MAX_PAUSE_S = 60.0
SUPPORTED_VERSION = 1
SPEAKERS = ("L", "A", "B")
HEADER_KEYS = ("TYTUL", "TRYB", "GLOSY", "WERSJA")
TAGS = ("ROZDZIAL", "PAUZA")
_MODES: tuple[Mode, ...] = ("lektor", "podcast")
_ROLES: tuple[VoiceRole, ...] = ("meski", "zenski")
# Missing optional header keys fall back to the skill's own defaults.
_DEFAULT_VOICES: dict[str, dict[str, VoiceRole]] = {
    "lektor": {"L": "zenski"},
    "podcast": {"A": "zenski", "B": "meski"},
}

# Polish message per issue code, shown by the CLI as "linia N: <message>".
# The UI keeps its own strings (``err.<code>`` in i18n.js) keyed by the same codes.
MESSAGES: Mapping[str, str] = {
    "encoding": "plik nie jest w UTF-8",
    "title_missing": "brak tytułu (dopisz nagłówek '# TYTUL: …')",
    "header_late": "nagłówek po początku treści (przenieś go na górę pliku)",
    "header_format": "nagłówek musi mieć postać '# KLUCZ: wartość'",
    "header_key": "nieznany klucz nagłówka {key} (dozwolone: TYTUL, TRYB, GLOSY, WERSJA)",
    "header_duplicate": "powtórzony klucz nagłówka {key}",
    "mode": "TRYB musi być 'lektor' lub 'podcast', jest '{value}'",
    "version": "nieobsługiwana WERSJA '{value}' (obsługiwana: 1)",
    "voices_format": "GLOSY: oczekiwano X=meski|zenski (X: L, A, B), jest '{token}'",
    "voices_duplicate": "GLOSY: mówca {speaker} podany dwa razy",
    "voices_empty": "GLOSY: brak mówców (na przykład L=zenski)",
    "speaker_unknown": "mówca {speaker} nie ma przypisanego głosu (dopisz go w GLOSY)",
    "utterance_empty": "pusta wypowiedź {speaker}:",
    "chapter_empty": "pusta nazwa rozdziału",
    "tag_diacritics": "znacznik [{tag}] ma polskie litery (pisz bez nich: [{expected}: …])",
    "tag_unknown": "nieznany znacznik {tag} (dozwolone: [ROZDZIAL: …], [PAUZA: …])",
    "pause_comma": "pauza '{value}' ma przecinek (użyj kropki: [PAUZA: {fixed}])",
    "pause_nan": "PAUZA: '{value}' nie jest liczbą (na przykład 1.5)",
    "pause_range": "PAUZA '{value}' poza zakresem (0, {max}] s",
    "line_unknown": "nierozpoznana linia (wypowiedź zaczyna się od L:, A: lub B:)",
}

_HEADER_RE = re.compile(r"#\s*(\w+)\s*:(.*)")
_UTTERANCE_RE = re.compile(r"([LAB]):")
_TAG_RE = re.compile(r"\[\s*(\w+)\s*:(.*)\]")
_VOICE_RE = re.compile(r"([A-Za-z])=(\S+)")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
_POLISH_TO_ASCII = str.maketrans("ĄĆĘŁŃÓŚŹŻąćęłńóśźż", "ACELNOSZZacelnoszz")


@dataclasses.dataclass(frozen=True)
class ScriptIssue:
    """One problem found in a script.

    Attributes:
        line_no: 1-based line number of the problem.
        code: Stable identifier, a key of ``MESSAGES``.
        params: Values for the message, e.g. ``{"speaker": "B"}``.
    """

    line_no: int
    code: str
    params: dict[str, str] = dataclasses.field(default_factory=dict)

    @property
    def message(self) -> str:
        """The Polish description of the issue."""
        return MESSAGES[self.code].format(**self.params)

    def __str__(self) -> str:
        """Returns ``"linia {n}: {message}"``."""
        return f"linia {self.line_no}: {self.message}"


class ScriptError(ValueError):
    """A script that does not follow format v1.

    Attributes:
        issues: Every problem found, ordered by line.
        line_no: Line of the first issue.
        message: Polish description of the first issue.
    """

    def __init__(self, issues: Sequence[ScriptIssue]) -> None:
        """Initializes the error.

        Args:
            issues: At least one issue.

        Raises:
            ValueError: If ``issues`` is empty.
        """
        if not issues:
            raise ValueError("ScriptError needs at least one issue")
        self.issues = tuple(sorted(issues, key=lambda issue: issue.line_no))
        self.line_no = self.issues[0].line_no
        self.message = self.issues[0].message
        super().__init__(self.issues)

    def __str__(self) -> str:
        """Returns every issue as ``"linia {n}: {message}"``, one per line."""
        return "\n".join(str(issue) for issue in self.issues)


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
        line_no = data.count(b"\n", 0, exc.start) + 1
        raise ScriptError([ScriptIssue(line_no, "encoding")]) from exc
    return parse(text)


def parse(text: str) -> Script:
    """Parses a script in format v1.

    Args:
        text: Whole script; CRLF, CR and a leading BOM are accepted.

    Returns:
        The parsed script.

    Raises:
        ScriptError: With every issue found, if the script breaks the format.
    """
    issues: list[ScriptIssue] = []
    lines = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header: dict[str, tuple[int, str]] = {}
    body: list[tuple[int, str]] = []
    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if stripped.startswith("#"):
            if body:
                issues.append(ScriptIssue(line_no, "header_late"))
                continue
            key = _parse_header_line(line_no, stripped, issues)
            if key is None:
                continue
            if key[0] in header:
                issues.append(ScriptIssue(line_no, "header_duplicate", {"key": key[0]}))
                continue
            header[key[0]] = (line_no, key[1])
        else:
            body.append((line_no, line))

    title, mode, voices, version, voices_ok = _parse_header(header, issues)
    # A broken GLOSY would make every utterance look undeclared; report GLOSY only.
    known_speakers = voices.keys() if voices_ok else frozenset(SPEAKERS)
    parsed = (_parse_body_line(line_no, line, known_speakers, issues) for line_no, line in body)
    items = tuple(item for item in parsed if item is not None)
    if issues:
        raise ScriptError(issues)
    return Script(title=title, mode=mode, voices=voices, version=version, items=items)


def _parse_header_line(
    line_no: int, stripped: str, issues: list[ScriptIssue]
) -> tuple[str, str] | None:
    match = _HEADER_RE.fullmatch(stripped)
    if match is None:
        issues.append(ScriptIssue(line_no, "header_format"))
        return None
    key = match.group(1).upper()
    if key not in HEADER_KEYS:
        issues.append(ScriptIssue(line_no, "header_key", {"key": key}))
        return None
    return key, match.group(2).strip()


def _parse_header(
    header: dict[str, tuple[int, str]], issues: list[ScriptIssue]
) -> tuple[str, Mode, dict[str, VoiceRole], int, bool]:
    title = header.get("TYTUL", (1, ""))[1]
    if not title:
        issues.append(ScriptIssue(header.get("TYTUL", (1, ""))[0], "title_missing"))

    mode: Mode = "lektor"
    if "TRYB" in header:
        line_no, value = header["TRYB"]
        if value in _MODES:
            mode = value
        else:
            issues.append(ScriptIssue(line_no, "mode", {"value": value}))

    if "WERSJA" in header:
        line_no, value = header["WERSJA"]
        if value != str(SUPPORTED_VERSION):
            issues.append(ScriptIssue(line_no, "version", {"value": value}))

    if "GLOSY" not in header:
        # With a broken TRYB the default voices are a guess; do not judge speakers by it.
        mode_ok = "TRYB" not in header or header["TRYB"][1] in _MODES
        return title, mode, dict(_DEFAULT_VOICES[mode]), SUPPORTED_VERSION, mode_ok
    count = len(issues)
    voices = _parse_voices(*header["GLOSY"], issues)
    return title, mode, voices, SUPPORTED_VERSION, len(issues) == count


def _parse_voices(line_no: int, value: str, issues: list[ScriptIssue]) -> dict[str, VoiceRole]:
    voices: dict[str, VoiceRole] = {}
    tokens = [token for token in re.split(r"[,\s]+", value) if token]
    for token in tokens:
        match = _VOICE_RE.fullmatch(token)
        if match is None or match.group(1) not in SPEAKERS or match.group(2) not in _ROLES:
            issues.append(ScriptIssue(line_no, "voices_format", {"token": token}))
            continue
        speaker = match.group(1)
        if speaker in voices:
            issues.append(ScriptIssue(line_no, "voices_duplicate", {"speaker": speaker}))
            continue
        voices[speaker] = cast(VoiceRole, match.group(2))
    if not tokens:
        issues.append(ScriptIssue(line_no, "voices_empty"))
    return voices


def _parse_body_line(
    line_no: int, line: str, known_speakers: Collection[str], issues: list[ScriptIssue]
) -> Item | None:
    content = line.lstrip()
    if match := _UTTERANCE_RE.match(content):
        speaker = match.group(1)
        text = content[match.end() :].removeprefix(" ")
        if speaker not in known_speakers:
            issues.append(ScriptIssue(line_no, "speaker_unknown", {"speaker": speaker}))
        elif not text.strip():
            issues.append(ScriptIssue(line_no, "utterance_empty", {"speaker": speaker}))
        else:
            return Utterance(speaker=speaker, text=text, line_no=line_no)
        return None

    stripped = content.rstrip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        issues.append(ScriptIssue(line_no, "line_unknown"))
        return None
    match = _TAG_RE.fullmatch(stripped)
    tag = match.group(1).upper() if match else ""
    value = match.group(2).strip() if match else ""
    if tag == "ROZDZIAL":
        if value:
            return Chapter(title=value, line_no=line_no)
        issues.append(ScriptIssue(line_no, "chapter_empty"))
    elif tag == "PAUZA":
        seconds = _parse_pause(line_no, value, issues)
        if seconds is not None:
            return Pause(seconds=seconds, line_no=line_no)
    elif (ascii_tag := tag.translate(_POLISH_TO_ASCII)) in TAGS:
        issues.append(ScriptIssue(line_no, "tag_diacritics", {"tag": tag, "expected": ascii_tag}))
    else:
        issues.append(ScriptIssue(line_no, "tag_unknown", {"tag": stripped}))
    return None


def _parse_pause(line_no: int, value: str, issues: list[ScriptIssue]) -> float | None:
    try:
        seconds = float(value)
    except ValueError:
        fixed = value.replace(",", ".")
        if "," in value and _is_float(fixed):
            issues.append(ScriptIssue(line_no, "pause_comma", {"value": value, "fixed": fixed}))
        else:
            issues.append(ScriptIssue(line_no, "pause_nan", {"value": value}))
        return None
    if not (math.isfinite(seconds) and 0 < seconds <= MAX_PAUSE_S):
        issues.append(
            ScriptIssue(line_no, "pause_range", {"value": value, "max": f"{MAX_PAUSE_S:g}"})
        )
        return None
    return seconds


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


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
