"""CLI subcommand ``sync``: upload library entries with rclone, list remotes."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from notecast import config, sync
from notecast.jobs import JobCancelled, JobContext
from notecast.library import EntryNotFound, Library
from notecast.stt.commands import run_job
from notecast.sync import SyncError, SyncResult

EXIT_ERROR = 1
EXIT_CANCELLED = 130
REMOTES_ACTION = "remotes"


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Adds ``sync`` to the CLI."""
    parser = subparsers.add_parser(
        "sync",
        help="upload library entries to an rclone remote (copy only, never deletes)",
        description=(
            "Upload library entries to a cloud remote with rclone copy. Files are only added or"
            " updated on the remote, never deleted. 'notecast sync remotes' lists the remotes"
            " set up with 'rclone config'."
        ),
    )
    parser.add_argument(
        "entry_id",
        nargs="?",
        metavar="ENTRY_ID",
        help=f"entry to upload, or '{REMOTES_ACTION}' to list the rclone remotes",
    )
    parser.add_argument(
        "--all", action="store_true", help="upload every entry that is not synced yet"
    )
    parser.add_argument(
        "--include-synced", action="store_true", help="with --all, also upload synced entries"
    )
    parser.add_argument(
        "--remote", metavar="NAME", help="rclone remote name (default: sync.remote in settings)"
    )
    parser.add_argument(
        "--path", metavar="P", help="folder on the remote (default: sync.path in settings)"
    )
    parser.add_argument(
        "--rclone-config",
        type=Path,
        metavar="FILE",
        help="rclone config file (default: rclone's own)",
    )
    parser.set_defaults(handler=run_sync)


def run_sync(args: argparse.Namespace) -> int:
    """Uploads one entry or all of them, or lists the remotes."""
    if args.entry_id == REMOTES_ACTION:
        return _list_remotes(args)
    if bool(args.entry_id) == args.all:
        print("error: give one ENTRY_ID or --all", file=sys.stderr)
        return EXIT_ERROR
    settings = config.load().sync
    settings = dataclasses.replace(
        settings,
        remote=settings.remote if args.remote is None else args.remote,
        path=settings.path if args.path is None else args.path,
    )
    if not settings.remote.strip():
        print(
            "error: no remote configured; set sync.remote in config.toml or pass --remote"
            f" (see: notecast sync {REMOTES_ACTION})",
            file=sys.stderr,
        )
        return EXIT_ERROR
    library = Library.open()
    try:
        if args.entry_id:
            library.get(args.entry_id)
        results = _upload(library, settings, args)
    except EntryNotFound as exc:
        print(f"error: no library entry with id {exc.args[0]!r}", file=sys.stderr)
        return EXIT_ERROR
    except JobCancelled:
        print("cancelled", file=sys.stderr)
        return EXIT_CANCELLED
    except (SyncError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        library.close()
    if not results:
        print("nothing to upload", file=sys.stderr)
    for result in results:
        print(format_result(result), file=sys.stdout if result.ok else sys.stderr)
    return EXIT_ERROR if any(not result.ok for result in results) else 0


def format_result(result: SyncResult) -> str:
    """Formats one upload as a summary line."""
    if not result.ok:
        return f"error   {result.entry_id}: {result.error}"
    if result.transferred == 0:
        return f"synced  {result.entry_id} -> {result.target} (up to date, nothing copied)"
    return (
        f"synced  {result.entry_id} -> {result.target}"
        f" ({result.transferred} files, {result.bytes} bytes copied)"
    )


def _upload(
    library: Library, settings: config.SyncSettings, args: argparse.Namespace
) -> list[SyncResult]:
    def job(ctx: JobContext) -> list[SyncResult]:
        try:
            if args.all:
                return sync.sync_all(
                    library,
                    settings,
                    ctx,
                    include_synced=args.include_synced,
                    config=args.rclone_config,
                )
            return [
                sync.sync_entry(library, args.entry_id, settings, ctx, config=args.rclone_config)
            ]
        finally:
            # The job runs on the worker thread, which has its own SQLite connection.
            library.close()

    results: list[SyncResult] = run_job("upload", job)
    return results


def _list_remotes(args: argparse.Namespace) -> int:
    try:
        remotes = sync.list_remotes(args.rclone_config)
    except SyncError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    configured = config.load().sync.remote.strip().removesuffix(":")
    for name in remotes:
        print(f"{name}:  (default)" if name == configured else f"{name}:")
    if not remotes:
        print("no rclone remotes; create one with: rclone config", file=sys.stderr)
    return 0
