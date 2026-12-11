"""Upload library entries to a cloud remote with rclone.

Only ``rclone copy`` is ever run: it adds and updates files on the remote and
never removes any, so a file deleted locally stays in the cloud. Remotes are
configured by the user with ``rclone config``; rclone reads its usual config
file (or ``RCLONE_CONFIG``) unless a ``config`` path is passed.

Each entry folder goes to ``<remote>:<path>/<entry folder name>``. The upload
state lives in the library database (``Library.set_sync_status``), never in
``meta.json``, so an unchanged entry uploads nothing the second time.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import queue
import re
import shutil
import subprocess
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from notecast.config import SyncSettings
from notecast.jobs import JobCancelled
from notecast.library import Entry, Library

RCLONE = "rclone"
_QUERY_TIMEOUT_S = 30
_POLL_S = 0.2
_TERMINATE_TIMEOUT_S = 5
_NO_REMOTE = "no remote configured; set sync.remote in config.toml or pass --remote"
_NOT_FOUND = "rclone not found on PATH; install it from https://rclone.org"
# A remote name as ``rclone config`` accepts it; a leading ``:`` is an on-the-fly backend
# (``:local:``). No leading ``-``, so a remote can never be read as a flag.
_REMOTE_NAME = re.compile(r":?[\w.+@][\w.+@ -]*")

logger = logging.getLogger(__name__)


class SyncError(Exception):
    """rclone is missing, misconfigured or failed; the message is for the user."""


class RcloneNotFound(SyncError):
    """The ``rclone`` executable is not on PATH."""


class ProgressContext(Protocol):
    """What an upload needs from a job: ``JobContext`` fits."""

    def check(self) -> None:
        """Raises ``JobCancelled`` once cancellation was requested."""

    def report(self, progress: float, message: str | None = None) -> None:
        """Updates progress (0–1) and, if given, the message."""


class Process(Protocol):
    """The part of ``subprocess.Popen`` an upload uses."""

    @property
    def stdout(self) -> Iterable[str] | None:
        """The merged stdout and stderr of rclone, one log line at a time."""

    def wait(self, timeout: float | None = None) -> int:
        """Waits for exit and returns the exit code."""

    def terminate(self) -> None:
        """Asks the process to stop."""

    def kill(self) -> None:
        """Stops the process."""


Spawn = Callable[[Sequence[str]], Process]


@dataclasses.dataclass(frozen=True)
class SyncResult:
    """Outcome of uploading one entry.

    Attributes:
        entry_id: The entry.
        target: ``remote:path/folder`` the entry was copied to.
        ok: Whether the upload finished without errors.
        transferred: Files rclone copied (0 when the remote was up to date).
        bytes: Bytes rclone copied.
        error: The user-facing failure message when ``ok`` is False.
    """

    entry_id: str
    target: str
    ok: bool = True
    transferred: int = 0
    bytes: int = 0
    error: str | None = None


Uploader = Callable[..., SyncResult]


def rclone_path() -> str | None:
    """Returns the rclone executable on PATH, or None."""
    return shutil.which(RCLONE)


def version() -> str:
    """Returns the rclone version, e.g. ``v1.60.1``.

    Raises:
        SyncError: If rclone is missing or cannot be run.
    """
    output = _query(["version"])
    words = output.partition("\n")[0].split()
    # The first line reads "rclone v1.60.1".
    return words[1] if len(words) > 1 else "unknown version"


def list_remotes(config: Path | None = None) -> list[str]:
    """Returns the configured remote names, without the trailing colon.

    Args:
        config: rclone config file; None lets rclone use its default or ``RCLONE_CONFIG``.

    Raises:
        SyncError: If rclone is missing or fails.
    """
    output = _query(["listremotes", *_config_args(config)])
    return [line.strip().removesuffix(":") for line in output.splitlines() if line.strip()]


def remote_target(remote: str, path: str, folder: str) -> str:
    """Builds the rclone destination ``<remote>:<path>/<folder>``.

    Args:
        remote: Remote name, with or without the trailing colon.
        path: Folder on the remote; empty means the remote's root.
        folder: The entry folder name.

    Raises:
        ValueError: If the remote name is empty or not a plain remote name.
    """
    name = remote.strip()
    name = name.removesuffix(":")
    if not _REMOTE_NAME.fullmatch(name):
        raise ValueError(
            f"invalid remote {remote!r}: give a remote name such as gdrive or gdrive:"
            " and put folders in the path"
        )
    parts = [part for part in (path.rstrip("/"), folder) if part]
    return f"{name}:{'/'.join(parts)}"


def upload_argv(rclone: str, source: Path, target: str, config: Path | None = None) -> list[str]:
    """Returns the rclone argv that copies ``source`` into ``target``.

    ``copy`` never removes anything on the remote. ``--stats 1s`` with ``-v``
    logs a JSON stats line every second, which drives the progress.
    """
    return [
        rclone,
        "copy",
        str(source),
        target,
        "--use-json-log",
        "--stats",
        "1s",
        "-v",
        *_config_args(config),
    ]


def upload(
    entry: Entry,
    remote: str,
    path: str,
    ctx: ProgressContext,
    *,
    config: Path | None = None,
    spawn: Spawn | None = None,
) -> SyncResult:
    """Copies an entry folder to the remote, reporting progress from rclone's stats.

    Args:
        entry: Entry whose folder is uploaded.
        remote: Remote name, with or without the trailing colon.
        path: Folder on the remote that holds the entry folders.
        ctx: Progress and cancellation; rclone is stopped when the job is cancelled.
        config: rclone config file; None uses rclone's default or ``RCLONE_CONFIG``.
        spawn: Starts the process (tests pass a fake); defaults to ``subprocess.Popen``.

    Returns:
        A successful result with the copied file and byte counts.

    Raises:
        SyncError: If rclone is missing, the folder is gone or rclone fails.
        JobCancelled: If the job was cancelled; rclone has been stopped.
    """
    try:
        target = remote_target(remote, path, entry.dir.name)
    except ValueError as exc:
        raise SyncError(str(exc)) from exc
    if not entry.dir.is_dir():
        raise SyncError(f"entry folder {entry.dir} does not exist")
    rclone = rclone_path()
    if rclone is None and spawn is None:
        raise RcloneNotFound(_NOT_FOUND)
    ctx.check()
    argv = upload_argv(rclone or RCLONE, entry.dir, target, config)
    logger.info("upload %s -> %s", entry.id, target)
    try:
        process = (spawn or _popen)(argv)
    except OSError as exc:
        raise SyncError(f"cannot run rclone: {exc}") from exc
    stats, errors, code = _follow(process, ctx, entry.title)
    if code != 0:
        message = errors[-1] if errors else f"rclone exited with code {code}"
        # INFO, not WARNING: the caller shows the message (CLI line, status badge).
        logger.info("upload %s failed (exit %d): %s", entry.id, code, message)
        raise SyncError(message)
    result = SyncResult(
        entry.id,
        target,
        transferred=int(stats.get("transfers", 0)),
        bytes=int(stats.get("bytes", 0)),
    )
    logger.info("upload %s done: %d files, %d bytes", entry.id, result.transferred, result.bytes)
    return result


def sync_entry(
    library: Library,
    entry_id: str,
    settings: SyncSettings,
    ctx: ProgressContext,
    *,
    config: Path | None = None,
    uploader: Uploader | None = None,
) -> SyncResult:
    """Uploads one entry and records ``pending`` → ``synced`` or ``error`` in the library.

    Args:
        library: The library holding the entry.
        entry_id: Entry to upload.
        settings: Remote and path (``settings.remote`` must be set).
        ctx: Progress and cancellation.
        config: rclone config file; None uses rclone's default.
        uploader: Does the copy (tests pass a fake); None means ``upload``.

    Returns:
        The result; on failure ``ok`` is False and the entry has status ``error``.

    Raises:
        SyncError: If no remote is configured (the entry is left unchanged).
        EntryNotFound: If no entry has this id.
        JobCancelled: If cancelled; the entry gets status ``error`` ("upload cancelled").
    """
    if not settings.remote.strip():
        raise SyncError(_NO_REMOTE)
    entry = library.set_sync_status(entry_id, "pending")
    try:
        run = uploader or upload
        result: SyncResult = run(entry, settings.remote, settings.path, ctx, config=config)
    except SyncError as exc:
        library.set_sync_status(entry_id, "error", str(exc))
        return SyncResult(entry_id, _safe_target(settings, entry), ok=False, error=str(exc))
    except JobCancelled:
        library.set_sync_status(entry_id, "error", "upload cancelled")
        raise
    except BaseException as exc:
        # Never leave an entry stuck in ``pending`` after an unexpected failure.
        library.set_sync_status(entry_id, "error", f"{type(exc).__name__}: {exc}")
        raise
    library.set_sync_status(entry_id, "synced")
    return result


def sync_all(
    library: Library,
    settings: SyncSettings,
    ctx: ProgressContext,
    *,
    include_synced: bool = False,
    config: Path | None = None,
    uploader: Uploader | None = None,
) -> list[SyncResult]:
    """Uploads every entry that is not ``synced`` (or every entry), oldest first.

    One failed entry does not stop the others; its result has ``ok`` False.

    Args:
        library: The library.
        settings: Remote and path.
        ctx: Progress (spread over the entries) and cancellation.
        include_synced: Also upload entries already marked ``synced``.
        config: rclone config file; None uses rclone's default.
        uploader: Does the copy (tests pass a fake); None means ``upload``.

    Returns:
        One result per uploaded entry, in upload order.

    Raises:
        SyncError: If no remote is configured.
        JobCancelled: If cancelled between or during uploads.
    """
    if not settings.remote.strip():
        raise SyncError(_NO_REMOTE)
    entries = [
        entry
        for entry in library.entries(sort="created", descending=False)
        if include_synced or entry.sync_status != "synced"
    ]
    results = []
    for index, entry in enumerate(entries):
        ctx.check()
        part = _PartContext(ctx, index, len(entries))
        results.append(
            sync_entry(library, entry.id, settings, part, config=config, uploader=uploader)
        )
    ctx.report(1.0, f"{len(results)} entries")
    return results


def auto_upload(
    library: Library,
    entry_id: str,
    settings: SyncSettings,
    *,
    config: Path | None = None,
    uploader: Uploader | None = None,
) -> SyncResult | None:
    """Uploads a new entry if automatic upload is on; never raises into the caller.

    Args:
        library: The library holding the entry.
        entry_id: The entry just added.
        settings: ``auto`` and ``remote`` must both be set, else nothing happens.
        config: rclone config file; None uses rclone's default.
        uploader: Does the copy (tests pass a fake); None means ``upload``.

    Returns:
        The result (``ok`` False on any failure), or None when automatic upload is off.
    """
    if not settings.auto or not settings.remote.strip():
        return None
    try:
        result = sync_entry(
            library, entry_id, settings, _NullContext(), config=config, uploader=uploader
        )
    except Exception as exc:  # noqa: BLE001 - the caller's work is done; a failed upload must not undo it
        logger.exception("automatic upload of %s failed", entry_id)
        return SyncResult(entry_id, settings.remote, ok=False, error=f"{type(exc).__name__}: {exc}")
    if not result.ok:
        logger.info("automatic upload of %s failed: %s", entry_id, result.error)
    return result


def _popen(argv: Sequence[str]) -> Process:
    return subprocess.Popen(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _follow(
    process: Process, ctx: ProgressContext, title: str
) -> tuple[dict[str, Any], list[str], int]:
    """Reads rclone's log until it exits; returns the last stats, error lines and exit code."""
    lines: queue.SimpleQueue[str | None] = queue.SimpleQueue()
    # A reader thread, so cancellation is noticed even while rclone prints nothing.
    reader = threading.Thread(target=_pump, args=(process.stdout or (), lines), daemon=True)
    reader.start()
    stats: dict[str, Any] = {}
    errors: list[str] = []
    while True:
        if _cancelled(ctx):
            _stop(process)
            raise JobCancelled
        try:
            line = lines.get(timeout=_POLL_S)
        except queue.Empty:
            continue
        if line is None:
            break
        record = parse_log_line(line)
        if record is None:
            # Fatal errors (bad remote, bad flag) are printed as plain text.
            if line.strip():
                errors.append(line.strip())
            continue
        if isinstance(record.get("stats"), dict):
            stats = record["stats"]
            ctx.report(*_progress(stats, title))
        elif record.get("level") in ("error", "critical"):
            errors.append(_error_text(record))
    reader.join()
    return stats, errors, process.wait()


def _cancelled(ctx: ProgressContext) -> bool:
    try:
        ctx.check()
    except JobCancelled:
        return True
    return False


def parse_log_line(line: str) -> dict[str, Any] | None:
    """Parses one ``--use-json-log`` line; None for plain text or broken JSON."""
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


def _pump(stream: Iterable[str], lines: queue.SimpleQueue[str | None]) -> None:
    try:
        for line in stream:
            lines.put(line)
    finally:
        lines.put(None)


def _stop(process: Process) -> None:
    process.terminate()
    try:
        process.wait(timeout=_TERMINATE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _progress(stats: dict[str, Any], title: str) -> tuple[float, str]:
    done = int(stats.get("bytes", 0))
    total = int(stats.get("totalBytes", 0))
    fraction = done / total if total else 0.0
    return fraction, f"{title}: {_size(done)} / {_size(total)}"


def _error_text(record: dict[str, Any]) -> str:
    message = str(record.get("msg", "")).strip()
    target = record.get("object")
    return f"{target}: {message}" if target else message


def _size(count: int) -> str:
    if count < 1000:
        return f"{count} B"
    value = count / 1000
    for unit in ("KB", "MB"):
        if value < 1000:
            return f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} GB"


def _config_args(config: Path | None) -> list[str]:
    return ["--config", str(config)] if config else []


def _query(args: list[str]) -> str:
    rclone = rclone_path()
    if rclone is None:
        raise RcloneNotFound(_NOT_FOUND)
    try:
        result = subprocess.run(
            [rclone, *args],
            capture_output=True,
            text=True,
            timeout=_QUERY_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SyncError(f"cannot run rclone: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip().splitlines()
        raise SyncError(detail[-1] if detail else f"rclone exited with code {result.returncode}")
    return result.stdout


def _safe_target(settings: SyncSettings, entry: Entry) -> str:
    try:
        return remote_target(settings.remote, settings.path, entry.dir.name)
    except ValueError:
        return settings.remote


class _PartContext:
    """Maps one entry's 0–1 progress onto its share of a multi-entry job."""

    def __init__(self, ctx: ProgressContext, index: int, count: int) -> None:
        self._ctx, self._index, self._count = ctx, index, count

    def check(self) -> None:
        self._ctx.check()

    def report(self, progress: float, message: str | None = None) -> None:
        prefix = f"[{self._index + 1}/{self._count}] "
        overall = (self._index + min(max(progress, 0.0), 1.0)) / self._count
        self._ctx.report(overall, prefix + message if message else None)


class _NullContext:
    """A context that is never cancelled and ignores progress (automatic uploads)."""

    def check(self) -> None:
        return None

    def report(self, progress: float, message: str | None = None) -> None:
        return None
