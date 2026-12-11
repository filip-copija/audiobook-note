"""CLI subcommands ``transcribe`` and ``verify``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from notecast import audio, config, sync
from notecast.audio import AudioError
from notecast.jobs import FINISHED, JobCancelled, JobContext, JobManager, JobStatus
from notecast.library import Library
from notecast.script_parser import ScriptError, parse_file
from notecast.stt import export
from notecast.stt.base import STTEngine, Transcript, VerifyReport, engine_for, engine_names
from notecast.stt.verify import verify
from notecast.stt.whisper import DEVICES, ENGINE_NAME, WhisperEngine

EXIT_ERROR = 1
EXIT_CANCELLED = 130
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
        "verify", help="transcribe a recording and compare it with its script"
    )
    verify_parser.add_argument("audio", type=Path, help="recording to check")
    verify_parser.add_argument("script", type=Path, help="script the recording was made from")
    _engine_arguments(verify_parser)
    verify_parser.add_argument("--json", action="store_true", help="print the report as JSON")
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
    """Transcribes a recording and prints its word-level diff against the script."""
    try:
        script = parse_file(args.script)
    except ScriptError as exc:
        print(f"{args.script}:", file=sys.stderr)
        print(exc, file=sys.stderr)
        return EXIT_ERROR
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    if not args.audio.is_file():
        print(f"error: {args.audio} does not exist", file=sys.stderr)
        return EXIT_ERROR
    settings = config.load()
    try:
        engine = _make_engine(args, settings.stt)
        transcript = _transcribe(engine, args.audio, args.lang or settings.stt.language)
    except JobCancelled:
        print("cancelled", file=sys.stderr)
        return EXIT_CANCELLED
    except Exception as exc:  # noqa: BLE001 - shown to the user, details in the log
        logger.exception("verify %s failed", args.audio)
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    report = verify(script, transcript)
    if args.json:
        print(json.dumps(dataclasses.asdict(report), ensure_ascii=False, indent=2))
    else:
        print(format_report(report))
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
