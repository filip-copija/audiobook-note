"""Command-line interface."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from notecast import __version__, doctor, library_commands, sync_commands
from notecast.log import setup_logging
from notecast.stt import commands as stt_commands
from notecast.tts import commands as tts_commands

GUI_HINT = (
    "The window needs the [gui] extra: pip install -e '.[gui]' in a venv made with "
    "--system-site-packages, plus apt packages python3-gi gir1.2-webkit2-4.1."
)


def _run_doctor(_args: argparse.Namespace) -> int:
    return doctor.run_doctor()


def gui_available() -> bool:
    """Returns whether pywebview (the ``[gui]`` extra) can be imported."""
    return importlib.util.find_spec("webview") is not None


def _run_gui(args: argparse.Namespace) -> int:
    if not gui_available():
        print(GUI_HINT, file=sys.stderr)
        return 2
    from notecast.ui import app  # Imported here: the window code is not needed by other commands.

    return app.run_app(args.file)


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
    gui_parser = subparsers.add_parser(
        "gui", help="open the window (also the default when no command is given)"
    )
    gui_parser.add_argument(
        "file", type=Path, nargs="?", metavar="FILE", help="script to read aloud at start"
    )
    gui_parser.set_defaults(handler=_run_gui)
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
        if not (sys.argv[1:] if argv is None else argv) and gui_available():
            args = parser.parse_args(["gui"])  # Bare ``notecast`` opens the window.
        else:
            parser.print_help(sys.stderr)
            if not gui_available():
                print(f"\n{GUI_HINT}", file=sys.stderr)
            return 2
    setup_logging()
    handler: Callable[[argparse.Namespace], int] = args.handler
    return handler(args)
