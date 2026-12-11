"""Transcript exports: plain text, SubRip subtitles and Markdown."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from notecast.stt.base import Transcript

FORMATS = ("txt", "srt", "md")


def to_txt(transcript: Transcript, title: str = "") -> str:
    """Returns the text only, one segment per line."""
    return "".join(f"{segment.text}\n" for segment in transcript.segments if segment.text)


def to_srt(transcript: Transcript, title: str = "") -> str:
    """Returns SubRip subtitles: one numbered cue per segment."""
    cues = [segment for segment in transcript.segments if segment.text]
    return "\n".join(
        f"{number}\n{_srt_time(cue.start_s)} --> {_srt_time(max(cue.end_s, cue.start_s))}\n"
        f"{cue.text}\n"
        for number, cue in enumerate(cues, start=1)
    )


def to_md(transcript: Transcript, title: str = "") -> str:
    """Returns Markdown: a title, a source line and one timed paragraph per segment."""
    lines = [f"# {title or 'Transkrypcja'}", ""]
    lines += [
        f"*{transcript.engine}, model {transcript.model}, język {transcript.language}*",
        "",
    ]
    for segment in transcript.segments:
        if segment.text:
            lines += [f"**[{_clock(segment.start_s)}]** {segment.text}", ""]
    return "\n".join(lines)


_RENDERERS: dict[str, Callable[[Transcript, str], str]] = {
    "txt": to_txt,
    "srt": to_srt,
    "md": to_md,
}


def render(transcript: Transcript, fmt: str, title: str = "") -> str:
    """Renders one export format.

    Raises:
        ValueError: If ``fmt`` is not one of ``FORMATS``.
    """
    try:
        renderer = _RENDERERS[fmt]
    except KeyError:
        raise ValueError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}") from None
    return renderer(transcript, title)


def write(
    transcript: Transcript, base: Path, formats: Iterable[str] = FORMATS, title: str = ""
) -> list[Path]:
    """Writes ``<base>.<fmt>`` for every format (UTF-8).

    Args:
        transcript: Transcript to export.
        base: Output path without extension.
        formats: Formats to write, from ``FORMATS``.
        title: Heading for the Markdown export.

    Returns:
        The written files, in ``formats`` order.

    Raises:
        ValueError: If a format is unknown.
    """
    contents = {fmt: render(transcript, fmt, title) for fmt in dict.fromkeys(formats)}
    base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt, text in contents.items():
        path = base.with_name(f"{base.name}.{fmt}")
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def _srt_time(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
