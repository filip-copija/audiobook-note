"""CLI subcommand ``library``: list, show, rename, rm and export entries."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from notecast.library import Entry, EntryKind, EntryNotFound, Library, SortKey

EXIT_ERROR = 1


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Adds ``library`` and its actions to the CLI."""
    parser = subparsers.add_parser("library", help="list and manage library entries")
    actions = parser.add_subparsers(dest="library_action", metavar="ACTION", required=True)

    list_parser = actions.add_parser("list", help="list entries")
    list_parser.add_argument("query", nargs="?", default="", help="text the title must contain")
    list_parser.add_argument("--sort", choices=get_args(SortKey), default="created")
    list_parser.add_argument("--asc", action="store_true", help="oldest, shortest or A first")
    list_parser.add_argument("--kind", choices=get_args(EntryKind))
    list_parser.set_defaults(handler=_with_library(_list))

    show = actions.add_parser("show", help="show one entry")
    show.add_argument("id")
    show.set_defaults(handler=_with_library(_show))

    rename = actions.add_parser("rename", help="change an entry's title")
    rename.add_argument("id")
    rename.add_argument("title")
    rename.set_defaults(handler=_with_library(_rename))

    remove = actions.add_parser("rm", help="move an entry to the trash")
    remove.add_argument("id")
    remove.set_defaults(handler=_with_library(_remove))

    export = actions.add_parser("export", help="copy an entry's files to a folder")
    export.add_argument("id")
    export.add_argument("dest", type=Path)
    export.set_defaults(handler=_with_library(_export))


Action = Callable[[Library, argparse.Namespace], int]


def _with_library(action: Action) -> Callable[[argparse.Namespace], int]:
    def handler(args: argparse.Namespace) -> int:
        try:
            with Library.open() as library:
                return action(library, args)
        except EntryNotFound as exc:
            print(f"error: no library entry with id {exc.args[0]!r}", file=sys.stderr)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    return handler


def _list(library: Library, args: argparse.Namespace) -> int:
    entries = library.entries(args.query, sort=args.sort, descending=not args.asc, kind=args.kind)
    for entry in entries:
        duration = _clock(entry.duration_s)
        print(f"{entry.id}  {entry.kind:<10}  {duration:>8}  {entry.sync_status:<7}  {entry.title}")
    if not entries:
        print("no entries", file=sys.stderr)
    return 0


def _show(library: Library, args: argparse.Namespace) -> int:
    print(format_entry(library.get(args.id)))
    return 0


def _rename(library: Library, args: argparse.Namespace) -> int:
    entry = library.rename(args.id, args.title)
    print(f"{entry.id}  {entry.title}")
    return 0


def _remove(library: Library, args: argparse.Namespace) -> int:
    library.remove(args.id)
    print(f"moved {args.id} to the trash")
    return 0


def _export(library: Library, args: argparse.Namespace) -> int:
    for path in library.export(args.id, args.dest):
        print(path)
    return 0


def format_entry(entry: Entry) -> str:
    """Formats every field of an entry as ``key: value`` lines (``dir`` absolute)."""
    data = entry.to_dict()
    data["dir"] = str(entry.dir)
    width = max(len(key) for key in data)
    return "\n".join(f"{key:<{width}}  {value}" for key, value in data.items())


def _clock(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"
