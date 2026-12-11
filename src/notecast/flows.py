"""User-level flows shared by the CLI and the GUI (Service Layer / Facade).

Each flow joins the parser, the render pipeline, the library, verification
and sync into one synchronous call that takes a ``JobContext``, so the CLI
and the GUI run it as one background job and get the same behaviour. Callers
never wire the parts themselves.

Text handling: the script text goes to the TTS engine unchanged; verification
normalizes words for comparison only.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import logging
import tempfile
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any

from notecast import sync
from notecast.config import Settings, STTSettings
from notecast.jobs import JobContext
from notecast.library import Entry, Library
from notecast.paths import AppPaths
from notecast.script_parser import Script, parse_file
from notecast.stt import base as stt_base
from notecast.stt import verify as verifier
from notecast.stt.base import STTEngine, VerifyReport
from notecast.tts import pipeline
from notecast.tts.base import RenderResult, RenderSettings, TTSEngine
from notecast.tts.cache import LineCache

AUDIO_NAME = "audio.mp3"
PEAKS_NAME = "peaks.json"
# Share of the progress bar for the render when a verification follows it.
_RENDER_SHARE = 0.7

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ReadOutcome:
    """Result of ``read_to_library``.

    Attributes:
        entry: The new library entry (after verification and upload).
        render: The render; its paths point to the entry's files.
        report: The verification report, if verification ran.
        upload: The automatic upload, or None when automatic upload is off.
    """

    entry: Entry
    render: RenderResult
    report: VerifyReport | None
    upload: sync.SyncResult | None


@dataclasses.dataclass(frozen=True)
class RegenerateOutcome:
    """Result of ``regenerate``.

    Attributes:
        entry: The entry after the flow (unchanged unless ``replaced``).
        render: The candidate render; when replaced its paths point to the
            entry's files, otherwise to the removed candidate.
        report: Verification of the candidate.
        replaced: Whether the candidate replaced the entry's audio.
        upload: The automatic upload after a replace, or None.
    """

    entry: Entry
    render: RenderResult
    report: VerifyReport
    replaced: bool
    upload: sync.SyncResult | None


class _Phase(JobContext):
    """One step of a multi-step job: maps its 0–1 progress onto a slice (Decorator).

    Cancellation and the job id come from the wrapped context unchanged.
    """

    def __init__(self, parent: JobContext, start: float, end: float) -> None:
        # No super().__init__: this wraps an existing context instead of binding a job.
        self._parent = parent
        self._start = start
        self._end = end
        # Contexts written before structured progress take (progress, message) only.
        self._forward_data = _accepts_data(parent.report)

    @property
    def job_id(self) -> str:
        """Id of the wrapped job."""
        return self._parent.job_id

    @property
    def cancelled(self) -> bool:
        """Whether the wrapped job was asked to cancel."""
        return self._parent.cancelled

    def check(self) -> None:
        """Raises ``JobCancelled`` if the wrapped job was asked to cancel."""
        self._parent.check()

    def report(
        self, progress: float, message: str | None = None, *, data: dict[str, Any] | None = None
    ) -> None:
        """Reports ``progress`` of this step as progress of the whole job (``data`` as is)."""
        overall = self._start + (self._end - self._start) * min(max(progress, 0.0), 1.0)
        if self._forward_data:
            self._parent.report(overall, message, data=data)
        else:
            self._parent.report(overall, message)


def _accepts_data(report: Callable[..., None]) -> bool:
    try:
        params = inspect.signature(report).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "data" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def default_stt(settings: STTSettings, paths: AppPaths | None = None) -> STTEngine:
    """Returns the configured STT engine (Whisper gets the settings passed in)."""
    from notecast.stt import whisper  # Imported here: it registers the engine.

    if settings.engine == whisper.ENGINE_NAME:
        return whisper.WhisperEngine(settings, paths)
    return stt_base.engine_for(settings.engine)


def read_to_library(
    script_path: Path,
    render_settings: RenderSettings,
    settings: Settings,
    ctx: JobContext,
    *,
    verify: bool = False,
    stt: STTEngine | None = None,
    tts_engine: TTSEngine | None = None,
    paths: AppPaths | None = None,
) -> ReadOutcome:
    """Reads a script aloud into a new library entry, then verifies and uploads it.

    The render goes into a temp folder under the cache dir, which is removed
    afterwards; a cancel or failure during the render leaves no entry. A
    cancel during verification keeps the new entry, unverified.

    Args:
        script_path: Script in format v1.
        render_settings: Engine, voice, rate, pauses and M4B flag.
        settings: User settings (voices, STT, library, sync).
        ctx: Job context for progress and cancellation.
        verify: Transcribe the new recording and store the report.
        stt: STT engine for verification; None uses the configured one.
        tts_engine: TTS engine; None picks it from ``render_settings.engine``.
        paths: App directories; None builds them from the environment.

    Returns:
        The entry, the render, the report and the upload result.

    Raises:
        ScriptError: If the script is invalid.
        OSError: If the script cannot be read.
        JobCancelled: If cancelled.
        TTSError: If synthesis fails (finished lines stay cached).
        AudioError: If ffmpeg fails.
    """
    paths = paths or AppPaths.from_env()
    script = parse_file(script_path)
    render_end = _RENDER_SHARE if verify else 1.0
    with Library.open(settings, paths) as library:
        with _work_dir(paths, "read") as work:
            result = _render(
                script,
                render_settings,
                settings,
                _Phase(ctx, 0.0, render_end),
                work,
                paths=paths,
                engine=tts_engine,
            )
            ctx.check()
            used = _resolved(render_settings, result)
            entry = library.add_entry(
                "tts",
                script.title,
                result.mp3_path,
                duration_s=result.duration_s,
                engine=result.engine,
                voice=result.voice,
                script_path=script_path,
                source_path=script_path.resolve(),
                peaks_path=result.peaks_path,
                line_starts=result.line_starts,
                m4b_path=result.m4b_path,
                render_settings=dataclasses.asdict(used),
            )
        logger.info("read %s into library entry %s", script_path.name, entry.id)
        report = None
        if verify:
            report = verify_entry(
                library, entry.id, settings, _Phase(ctx, render_end, 1.0), stt=stt, paths=paths
            )
        # After verification, so verify.json is part of the upload.
        upload = sync.auto_upload(library, entry.id, settings.sync)
        entry = library.get(entry.id)
    return ReadOutcome(entry, _at_entry(result, entry), report, upload)


def verify_entry(
    library: Library,
    entry_id: str,
    settings: Settings,
    ctx: JobContext,
    *,
    stt: STTEngine | None = None,
    paths: AppPaths | None = None,
) -> VerifyReport:
    """Transcribes an entry's audio, diffs it against its script and stores the report.

    Args:
        library: The library holding the entry.
        entry_id: Entry to verify; it must have a script.
        settings: User settings (STT engine, language).
        ctx: Job context for progress and cancellation.
        stt: STT engine; None uses the configured one.
        paths: App directories for the default engine; None uses the environment.

    Returns:
        The report, also stored as the entry's ``verify.json``.

    Raises:
        EntryNotFound: If no entry has this id.
        ValueError: If the entry has no script.
        JobCancelled: If cancelled.
    """
    entry = library.get(entry_id)
    script = entry_script(entry)
    engine = stt or default_stt(settings.stt, paths)
    report = _verify_audio(script, entry.audio_path, engine, settings.stt.language, ctx)
    library.set_verify(entry_id, report.match_pct, dataclasses.asdict(report))
    return report


def regenerate(
    library: Library,
    entry_id: str,
    lines: Collection[int],
    settings: Settings,
    ctx: JobContext,
    *,
    replace: bool,
    stt: STTEngine | None = None,
    tts_engine: TTSEngine | None = None,
    paths: AppPaths | None = None,
) -> RegenerateOutcome:
    """Re-synthesizes chosen script lines of an entry and verifies the candidate.

    The candidate is rendered with the entry's stored render settings, so
    every other line comes from the line cache. With ``replace`` it becomes
    the entry's audio (old files to the trash, report stored, automatic
    upload); without it the candidate is deleted ("keep current").

    Args:
        library: The library holding the entry.
        entry_id: Entry to fix; it must have a script.
        lines: Script line numbers of utterances to re-synthesize.
        settings: User settings (voices, STT, sync).
        ctx: Job context for progress and cancellation.
        replace: Swap the candidate in, or only report on it.
        stt: STT engine for the verification; None uses the configured one.
        tts_engine: TTS engine; None uses the engine stored with the entry.
        paths: App directories; None builds them from the environment.

    Returns:
        The entry, the candidate render and its report, and what happened.

    Raises:
        EntryNotFound: If no entry has this id.
        ValueError: If the entry has no script, ``lines`` is empty, or a line
            is not an utterance (the message names those lines).
        JobCancelled: If cancelled; the entry is unchanged.
    """
    paths = paths or AppPaths.from_env()
    entry = library.get(entry_id)
    script = entry_script(entry)
    wanted = spoken_lines(script, lines)
    render_settings = _stored_render_settings(entry, settings)
    engine = stt or default_stt(settings.stt, paths)

    with _work_dir(paths, "regen") as work:
        result = _render(
            script,
            render_settings,
            settings,
            _Phase(ctx, 0.0, 0.3),
            work,
            paths=paths,
            engine=tts_engine,
            force_lines=wanted,
        )
        report = _verify_audio(
            script, result.mp3_path, engine, settings.stt.language, _Phase(ctx, 0.3, 1.0)
        )
        ctx.check()
        if not replace:
            logger.info("regenerate %s lines %s: kept current", entry_id, wanted)
            return RegenerateOutcome(entry, result, report, replaced=False, upload=None)
        library.replace_audio(
            entry_id,
            result.mp3_path,
            duration_s=result.duration_s,
            peaks_path=result.peaks_path,
            line_starts=result.line_starts,
            m4b_path=result.m4b_path,
        )
    library.set_verify(entry_id, report.match_pct, dataclasses.asdict(report))
    logger.info("regenerate %s lines %s: replaced", entry_id, wanted)
    upload = sync.auto_upload(library, entry_id, settings.sync)
    entry = library.get(entry_id)
    return RegenerateOutcome(entry, _at_entry(result, entry), report, replaced=True, upload=upload)


def _render(
    script: Script,
    render_settings: RenderSettings,
    settings: Settings,
    ctx: JobContext,
    work: Path,
    *,
    paths: AppPaths,
    engine: TTSEngine | None,
    force_lines: Collection[int] = (),
) -> RenderResult:
    return pipeline.render(
        script,
        render_settings,
        ctx,
        force_lines,
        out_path=work / AUDIO_NAME,
        tts=settings.tts,
        peaks_path=work / PEAKS_NAME,
        cache=LineCache.default(paths),
        engine=engine,
    )


def _verify_audio(
    script: Script, audio_path: Path, engine: STTEngine, language: str, ctx: JobContext
) -> VerifyReport:
    transcript = engine.transcribe(audio_path, language, ctx)
    ctx.check()
    return verifier.verify(script, transcript)


def entry_script(entry: Entry) -> Script:
    """Parses the script stored in an entry.

    Raises:
        ValueError: If the entry has no script (only read scripts can be verified).
        ScriptError: If the stored script is invalid.
    """
    if not entry.script_file:
        raise ValueError(f"entry {entry.id} has no script; only read scripts can be verified")
    return parse_file(entry.dir / entry.script_file)


def spoken_lines(script: Script, lines: Collection[int]) -> list[int]:
    """Returns ``lines`` sorted and distinct, checked to be utterance lines of ``script``.

    Callers check this before starting a job, so a typo is a plain error message.

    Raises:
        ValueError: If ``lines`` is empty or a line is not an utterance (the
            message names those lines).
    """
    wanted = sorted(set(lines))
    if not wanted:
        raise ValueError("no lines to regenerate")
    spoken = {utterance.line_no for utterance in script.utterances}
    if bad := [line for line in wanted if line not in spoken]:
        raise ValueError(f"not utterance lines in the script: {', '.join(map(str, bad))}")
    return wanted


def _resolved(render_settings: RenderSettings, result: RenderResult) -> RenderSettings:
    """Returns the settings to store: the engine and, for a one-voice render, the voice used.

    Then a later fix sounds the same even after the default voices change. A
    render with several voices (``A:``/``B:``) keeps the ``GLOSY`` mapping.
    """
    voice = render_settings.voice or ("" if ", " in result.voice else result.voice)
    return dataclasses.replace(render_settings, engine=result.engine, voice=voice)


def _stored_render_settings(entry: Entry, settings: Settings) -> RenderSettings:
    """Returns the settings the entry was rendered with, so unchanged lines hit the cache.

    Entries made before render settings were stored fall back to the current
    defaults with the entry's engine.
    """
    if entry.render_settings is None:
        return pipeline.render_settings(settings.tts, engine=entry.engine)
    known = {field.name for field in dataclasses.fields(RenderSettings)}
    stored: dict[str, Any] = {k: v for k, v in entry.render_settings.items() if k in known}
    return RenderSettings(**stored)


def _at_entry(result: RenderResult, entry: Entry) -> RenderResult:
    """Points the render's paths at the files stored in the entry."""
    return dataclasses.replace(
        result,
        mp3_path=entry.audio_path,
        m4b_path=entry.dir / entry.m4b_file if entry.m4b_file else None,
        peaks_path=entry.dir / (entry.peaks_file or PEAKS_NAME),
    )


@contextlib.contextmanager
def _work_dir(paths: AppPaths, label: str) -> Iterator[Path]:
    # Under the cache dir, not /tmp: renders can be large and the cache is ours to clean.
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{label}-", dir=paths.cache_dir) as tmp:
        yield Path(tmp)
