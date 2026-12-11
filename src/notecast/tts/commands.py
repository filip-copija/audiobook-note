"""CLI subcommands ``read`` and ``voices``.

Engines and the pipeline are imported inside the handlers, so other
subcommands do not pay for loading edge-tts or Piper.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from notecast import config
from notecast.script_parser import ScriptError, parse_file

ENGINE_CHOICES = ("auto", "edge", "piper")
_POLL_S = 0.2
_EXIT_INTERRUPTED = 130


def register(subparsers: Any) -> None:
    """Adds ``read`` and ``voices`` to the CLI.

    Args:
        subparsers: The object returned by ``ArgumentParser.add_subparsers``.
    """
    read = subparsers.add_parser("read", help="read a script aloud into an MP3 with chapters")
    read.add_argument("file", type=Path, metavar="FILE", help="script in format v1 (.txt)")
    read.add_argument("--engine", choices=ENGINE_CHOICES, help="TTS engine (default: settings)")
    read.add_argument("--voice", help="engine voice id; overrides the GLOSY mapping")
    read.add_argument("--rate", type=int, metavar="PCT", help="speed change in percent, e.g. -10")
    read.add_argument("--out", type=Path, metavar="MP3", help="output MP3 (default: FILE.mp3)")
    read.add_argument("--m4b", action="store_true", default=None, help="also write an M4B")
    read.set_defaults(handler=run_read)

    voices = subparsers.add_parser("voices", help="list voices; optionally write samples")
    voices.add_argument("--engine", choices=ENGINE_CHOICES[1:], help="only this engine")
    voices.add_argument(
        "--sample",
        type=Path,
        metavar="DIR",
        nargs="?",
        const=Path("."),
        help="write a sample of each voice into DIR (default: current folder)",
    )
    voices.add_argument("--rate", type=int, default=0, metavar="PCT", help="sample speed change")
    voices.set_defaults(handler=run_voices)


def _format_duration(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _progress(stream: TextIO, fraction: float, message: str) -> None:
    if stream.isatty():
        stream.write(f"\r\033[K[{fraction:4.0%}] {message}")
        stream.flush()


def run_read(args: argparse.Namespace) -> int:
    """Handles ``notecast read``; returns the exit code."""
    from notecast.jobs import JobManager, JobStatus
    from notecast.tts import pipeline
    from notecast.tts.base import RenderResult

    try:
        script = parse_file(args.file)
        settings = config.load()
    except (ScriptError, config.ConfigError) as exc:
        print(f"{args.file}: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"cannot read {args.file}: {exc.strerror}", file=sys.stderr)
        return 1

    render_settings = pipeline.render_settings(
        settings.tts, engine=args.engine, voice=args.voice, rate_pct=args.rate, m4b=args.m4b
    )
    out_path: Path = args.out or args.file.with_suffix(".mp3")
    manager = JobManager()
    job_id = manager.submit(
        "tts",
        lambda ctx: pipeline.render(
            script, render_settings, ctx, out_path=out_path, tts=settings.tts
        ),
    )
    try:
        while (job := manager.wait(job_id, timeout=_POLL_S)).status not in (
            JobStatus.DONE,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        ):
            _progress(sys.stderr, job.progress, job.message)
    except KeyboardInterrupt:
        manager.cancel(job_id)
        manager.wait(job_id)
        print("\ncancelled; nothing written", file=sys.stderr)
        return _EXIT_INTERRUPTED
    finally:
        manager.shutdown()
    if sys.stderr.isatty():
        sys.stderr.write("\r\033[K")

    if job.status is not JobStatus.DONE:
        print(f"error: {job.error or job.status.value}", file=sys.stderr)
        print("finished lines are cached; run the same command again to resume", file=sys.stderr)
        return 1
    result: RenderResult = job.result
    rows = [
        ("engine", result.engine),
        ("voice", result.voice),
        ("lines", f"{result.cached_lines} cached, {result.synthesized_lines} synthesized"),
        ("duration", _format_duration(result.duration_s)),
        ("chapters", str(len(result.chapters))),
        ("output", str(result.mp3_path)),
    ]
    if result.m4b_path:
        rows.append(("m4b", str(result.m4b_path)))
    rows.append(("peaks", str(result.peaks_path)))
    for label, value in rows:
        print(f"{label + ':':<10} {value}")
    return 0


def run_voices(args: argparse.Namespace) -> int:
    """Handles ``notecast voices``; returns the exit code."""
    from notecast.tts import pipeline, piper, voices
    from notecast.tts.errors import TTSError

    try:
        tts = config.load().tts
    except config.ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    defaults = {
        (engine, voices.voice_for_role(role, engine, tts)): role
        for engine in ENGINE_CHOICES[1:]
        for role in ("zenski", "meski")
    }
    listed = voices.catalogue(args.engine)
    for info in listed:
        marks = []
        if (info.engine, info.id) in defaults:
            marks.append(f"default {defaults[info.engine, info.id]}")
        if info.engine == "piper":
            marks.append("downloaded" if piper.voice_present(info.id) else "not downloaded")
        print(f"{info.engine:<6} {info.id:<26} {info.role or '?':<7} {info.note}"
              + (f" [{', '.join(marks)}]" if marks else ""))  # fmt: skip

    if args.sample is None:
        return 0
    out_dir: Path = args.sample
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for info in listed:
        started = time.monotonic()
        try:
            produced = voices.synthesize_sample(
                pipeline.pick_engine(info.engine), info.id, args.rate, out_dir
            )
        except TTSError as exc:
            failures += 1
            print(f"sample {info.id}: {exc}", file=sys.stderr)
            continue
        target = produced.with_name(f"{info.engine}-{info.id}{produced.suffix}")
        produced.replace(target)
        print(f"sample {info.id}: {target} ({time.monotonic() - started:.1f}s)")
    return 1 if failures else 0
