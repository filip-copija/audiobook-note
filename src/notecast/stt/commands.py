"""CLI subcommands ``transcribe`` and ``verify``.

``verify`` has three forms: ``verify AUDIO SCRIPT`` compares any recording
with a script; ``verify ENTRY`` checks a library entry and stores the report;
``verify ENTRY --regenerate LINES [--replace]`` re-synthesizes chosen lines
and keeps or swaps in the result.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from notecast import audio, config, sync
from notecast.audio import AudioError
from notecast.jobs import FINISHED, JobCancelled, JobContext, JobManager, JobStatus
from notecast.library import EntryNotFound, Library
from notecast.script_parser import ScriptError, parse_file
from notecast.stt import export
from notecast.stt.base import STTEngine, Transcript, VerifyReport, engine_for, engine_names
from notecast.stt.verify import verify
from notecast.stt.whisper import DEVICES, ENGINE_NAME, WhisperEngine

EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_CANCELLED = 130
_LINE_SPEC_RE = re.compile(r"(\d+)(?:-(\d+))?")
_POLL_S = 0.5
_OPS_PL = {"missing": "pominięte", "extra": "dodane", "changed": "inne słowo"}

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Adds ``transcribe`` and ``verify`` to the CLI."""
    transcribe = subparsers.add_parser(
        "transcribe", help="transcribe audio or video locally and add it to the library"
    )
    transcribe.add_argument("file", type=Path, help="audio or video file")
    _engine_arguments(transcribe)
    transcribe.add_argument(
        "--format",
        default=",".join(export.FORMATS),
        help=f"comma-separated export formats (default: {','.join(export.FORMATS)})",
    )
    transcribe.add_argument(
        "--output-dir", type=Path, help="where to write the exports (default: next to FILE)"
    )
    transcribe.set_defaults(handler=run_transcribe)

    verify_parser = subparsers.add_parser(
        "verify",
        help="compare a recording with its script; fix lines of a library entry",
        description="verify AUDIO SCRIPT | verify ENTRY | verify ENTRY --regenerate LINES",
    )
    verify_parser.add_argument("target", help="library entry id, or the recording (AUDIO) to check")
    verify_parser.add_argument(
        "script", type=Path, nargs="?", help="script the recording was made from (with AUDIO)"
    )
    _engine_arguments(verify_parser)
    verify_parser.add_argument("--json", action="store_true", help="print the report as JSON")
    verify_parser.add_argument(
        "--regenerate",
        metavar="LINES",
        help="re-synthesize these script lines of ENTRY, e.g. 7, 7,12 or 7-9",
    )
    verify_parser.add_argument(
        "--replace", action="store_true", help="with --regenerate: swap the new version in"
    )
    verify_parser.set_defaults(handler=run_verify)


def _engine_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--engine", choices=engine_names(), help="STT engine (default: settings)")
    parser.add_argument("--model", help="model name, e.g. small or large-v3-turbo")
    parser.add_argument("--device", choices=DEVICES, help="auto, cuda or cpu (default: settings)")
    parser.add_argument("--lang", help="language code (default: settings, usually pl)")


def run_transcribe(args: argparse.Namespace) -> int:
    """Transcribes a file, writes the exports and adds a library entry."""
    source: Path = args.file
    formats = [fmt.strip() for fmt in args.format.split(",") if fmt.strip()]
    unknown = [fmt for fmt in formats if fmt not in export.FORMATS]
    if unknown or not formats:
        print(f"error: unknown format {', '.join(unknown) or '(none)'}", file=sys.stderr)
        return EXIT_ERROR
    if not source.is_file():
        print(f"error: {source} does not exist", file=sys.stderr)
        return EXIT_ERROR
    settings = config.load()
    try:
        engine = _make_engine(args, settings.stt)
        transcript = _transcribe(engine, source, args.lang or settings.stt.language)
    except JobCancelled:
        print("cancelled", file=sys.stderr)
        return EXIT_CANCELLED
    except Exception as exc:  # noqa: BLE001 - shown to the user, details in the log
        logger.exception("transcribe %s failed", source)
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    out_dir = args.output_dir or source.parent
    written = export.write(transcript, out_dir / source.stem, formats, title=source.name)
    duration = probe_duration(source)
    if duration is None:
        duration = transcript.segments[-1].end_s if transcript.segments else 0.0
    with Library.open(settings) as library, tempfile.TemporaryDirectory() as tmp:
        try:
            stored = _entry_audio(source, Path(tmp))
        except AudioError as exc:
            print(f"error: cannot extract the audio track: {exc}", file=sys.stderr)
            return EXIT_ERROR
        entry = library.add_entry(
            "transcript",
            source.name,
            stored,
            duration_s=duration,
            engine=transcript.engine,
            source_path=source.resolve(),
            transcript_files=written,
        )
        for path in written:
            print(path)
        print(
            f"library entry: {entry.id} ({transcript.model}, {len(transcript.segments)} segments)"
        )
        report_upload(sync.auto_upload(library, entry.id, settings.sync))
    return 0


def _entry_audio(source: Path, work: Path) -> Path:
    """Returns the file a transcript entry stores: the input, or only its audio for a video.

    A video would cost disk and upload size for nothing; the player needs only
    the sound. A file ffprobe cannot read is stored as it is.

    Raises:
        AudioError: If a video's audio track cannot be extracted.
    """
    try:
        video = audio.has_video(source)
    except AudioError:
        return source
    if not video:
        return source
    return audio.extract_audio(source, work / f"{source.stem}.mp3")


def report_upload(result: sync.SyncResult | None) -> None:
    """Prints the outcome of an automatic upload; a failure is shown but is not an error exit."""
    if result is None:
        return
    if result.ok:
        print(f"uploaded to {result.target} ({result.transferred} files copied)")
    else:
        print(
            f"upload failed: {result.error} (retry with: notecast sync {result.entry_id})",
            file=sys.stderr,
        )


def run_verify(args: argparse.Namespace) -> int:
    """Dispatches the three ``verify`` forms; returns the exit code."""
    if args.script is None:
        return _verify_entry(args)
    if args.regenerate or args.replace:
        print("error: --regenerate and --replace need a library ENTRY id, not AUDIO SCRIPT",
              file=sys.stderr)  # fmt: skip
        return EXIT_USAGE
    return _verify_file(args, Path(args.target))


def parse_lines(spec: str) -> list[int]:
    """Parses a line list such as ``7``, ``7,12`` or ``7-9`` (parts may be mixed).

    Returns:
        The sorted, distinct line numbers.

    Raises:
        ValueError: If a part is not a positive number or an ascending range.
    """
    lines: set[int] = set()
    for part in spec.split(","):
        match = _LINE_SPEC_RE.fullmatch(part.strip())
        if match is None:
            raise ValueError(f"bad line list {spec!r}; use e.g. 7, 7,12 or 7-9")
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if first < 1 or last < first:
            raise ValueError(f"bad line range {part.strip()!r} in {spec!r}")
        lines.update(range(first, last + 1))
    return sorted(lines)


def _verify_entry(args: argparse.Namespace) -> int:
    """Handles ``verify ENTRY`` and ``verify ENTRY --regenerate LINES [--replace]``."""
    if args.replace and not args.regenerate:
        print("error: --replace needs --regenerate LINES", file=sys.stderr)
        return EXIT_USAGE
    if args.regenerate and args.json:
        print("error: --json cannot be combined with --regenerate", file=sys.stderr)
        return EXIT_USAGE
    try:
        lines = parse_lines(args.regenerate) if args.regenerate else []
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    settings = config.load()
    if args.lang:
        settings = dataclasses.replace(
            settings, stt=dataclasses.replace(settings.stt, language=args.lang)
        )
    from notecast import flows  # Lazy: flows loads the TTS engines.

    with Library.open(settings) as library:
        try:
            entry = library.get(args.target)
        except EntryNotFound:
            print(f"error: no library entry with id {args.target!r} "
                  "(to check a file, give AUDIO SCRIPT)", file=sys.stderr)  # fmt: skip
            return EXIT_ERROR
    # Checked before the job starts, so a wrong id or line is a message, not a job failure.
    try:
        script = flows.entry_script(entry)
        if lines:
            lines = flows.spoken_lines(script, lines)
    except (ValueError, ScriptError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        engine = _make_engine(args, settings.stt)
        if lines:
            return _regenerate(args.target, lines, args.replace, settings, engine)
        report, upload = run_job(
            "verify",
            lambda ctx: _in_library(
                settings, lambda lib: _verify_and_upload(lib, args.target, settings, ctx, engine)
            ),
        )
    except JobCancelled:
        print("cancelled", file=sys.stderr)
        return EXIT_CANCELLED
    except Exception as exc:  # noqa: BLE001 - shown to the user, details in the log
        logger.exception("verify %s failed", args.target)
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    _print_report(report, args.json)
    report_upload(upload)
    return 0


def _verify_and_upload(
    library: Library, entry_id: str, settings: config.Settings, ctx: JobContext, engine: STTEngine
) -> tuple[VerifyReport, sync.SyncResult | None]:
    from notecast import flows  # Lazy: flows loads the TTS engines.

    report = flows.verify_entry(library, entry_id, settings, ctx, stt=engine)
    # The stored report changed the entry, so an automatic upload refreshes the cloud copy.
    return report, sync.auto_upload(library, entry_id, settings.sync)


def _regenerate(
    entry_id: str, lines: list[int], replace: bool, settings: config.Settings, engine: STTEngine
) -> int:
    from notecast import flows  # Lazy: flows loads the TTS engines.

    outcome: flows.RegenerateOutcome = run_job(
        "regenerate",
        lambda ctx: _in_library(
            settings,
            lambda lib: flows.regenerate(
                lib, entry_id, lines, settings, ctx, replace=replace, stt=engine
            ),
        ),
    )
    result = outcome.render
    print(f"lines: {result.synthesized_lines} synthesized, {result.cached_lines} cached")
    print(format_report(outcome.report))
    if outcome.replaced:
        print(f"replaced: {outcome.entry.audio_path}")
    else:
        print("kept current (the new version was discarded; add --replace to keep it)")
    report_upload(outcome.upload)
    return 0


def _in_library(settings: config.Settings, fn: Callable[[Library], Any]) -> Any:
    # Opened inside the job: SQLite connections are per thread, so the worker owns this one.
    with Library.open(settings) as library:
        return fn(library)


def _print_report(report: VerifyReport, as_json: bool) -> None:
    if as_json:
        print(json.dumps(dataclasses.asdict(report), ensure_ascii=False, indent=2))
    else:
        print(format_report(report))


def _verify_file(args: argparse.Namespace, audio_path: Path) -> int:
    """Handles ``verify AUDIO SCRIPT``: prints the diff, stores nothing."""
    try:
        script = parse_file(args.script)
    except ScriptError as exc:
        print(f"{args.script}:", file=sys.stderr)
        print(exc, file=sys.stderr)
        return EXIT_ERROR
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if not audio_path.is_file():
        print(f"error: {audio_path} does not exist", file=sys.stderr)
        return EXIT_ERROR
    settings = config.load()
    try:
        engine = _make_engine(args, settings.stt)
        transcript = _transcribe(engine, audio_path, args.lang or settings.stt.language)
    except JobCancelled:
        print("cancelled", file=sys.stderr)
        return EXIT_CANCELLED
    except Exception as exc:  # noqa: BLE001 - shown to the user, details in the log
        logger.exception("verify %s failed", audio_path)
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    _print_report(verify(script, transcript), args.json)
    return 0


def format_report(report: VerifyReport) -> str:
    """Formats a verify report for the terminal (spelling diffs only counted)."""
    lines = [f"match: {report.match_pct:.1f} %"]
    spelling = 0
    for diff in report.diffs:
        if diff.op == "spelling":
            spelling += 1
            continue
        where = f"linia {diff.line_no}" if diff.line_no is not None else "linia ?"
        when = _clock(diff.approx_time_s) if diff.approx_time_s is not None else "?"
        script_words = " ".join(diff.script_words) or "—"
        heard_words = " ".join(diff.heard_words) or "—"
        lines.append(
            f"{where} [{when}] {_OPS_PL[diff.op]}: skrypt „{script_words}”, słychać „{heard_words}”"
        )
    if spelling:
        lines.append(f"różnice zapisu (bez znaczenia): {spelling}")
    return "\n".join(lines)


def probe_duration(path: Path) -> float | None:
    """Returns the media duration from ffprobe, or None if it cannot tell."""
    try:
        return audio.duration(path)
    except AudioError:
        return None


def _make_engine(args: argparse.Namespace, settings: config.STTSettings) -> STTEngine:
    name = args.engine or settings.engine
    if name == ENGINE_NAME:
        # The registry builds engines without arguments; CLI overrides need the constructor.
        return WhisperEngine(settings, model=args.model, device=args.device)
    return engine_for(name)


def _transcribe(engine: STTEngine, path: Path, language: str) -> Transcript:
    result = run_job("transcribe", lambda ctx: engine.transcribe(path, language, ctx))
    if not isinstance(result, Transcript):
        raise TypeError(f"engine returned {type(result).__name__}, not a Transcript")
    return result


def run_job(kind: str, fn: Callable[[JobContext], Any], out: TextIO | None = None) -> Any:
    """Runs one job in the background with a progress line; Ctrl+C cancels it.

    Args:
        kind: Job label.
        fn: The work.
        out: Stream for the progress line; defaults to stderr (shown only on a TTY).

    Returns:
        The job's result.

    Raises:
        JobCancelled: If the job was cancelled.
        RuntimeError: If the job failed; the message is the job's error.
    """
    stream = out or sys.stderr
    live = stream.isatty()
    manager = JobManager()
    job_id = manager.submit(kind, fn)
    try:
        while (job := manager.wait(job_id, timeout=_POLL_S)).status not in FINISHED:
            if live:
                print(f"\r[{job.progress:4.0%}] {job.message:<60}", end="", file=stream)
    except KeyboardInterrupt:
        manager.cancel(job_id)
        job = manager.wait(job_id)
    finally:
        if live:
            print(file=stream)
        # Join the worker so engine resources (CTranslate2 threads) are released before exit.
        manager.shutdown(wait=True)
    if job.status is JobStatus.CANCELLED:
        raise JobCancelled
    if job.status is JobStatus.FAILED:
        raise RuntimeError(job.error)
    return job.result


def _clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"
