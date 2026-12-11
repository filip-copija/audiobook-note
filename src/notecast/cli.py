"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

from notecast import __version__, doctor, library_commands, sync_commands
from notecast.log import setup_logging
from notecast.stt import commands as stt_commands
from notecast.tts import commands as tts_commands


def _run_doctor(_args: argparse.Namespace) -> int:
    return doctor.run_doctor()


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser with every subcommand."""
    parser = argparse.ArgumentParser(
        prog="notecast",
        description="Read audio scripts aloud, transcribe audio and manage the library.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    doctor_parser = subparsers.add_parser("doctor", help="check the environment and app folders")
    doctor_parser.set_defaults(handler=_run_doctor)
    tts_commands.register(subparsers)
    stt_commands.register(subparsers)
    library_commands.register(subparsers)
    sync_commands.register(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the CLI.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.

    Returns:
        The process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "handler", None) is None:
        parser.print_help(sys.stderr)
        return 2
    setup_logging()
    handler: Callable[[argparse.Namespace], int] = args.handler
    return handler(args)
