"""Background jobs: one worker thread, a FIFO queue and cooperative cancellation.

One worker is enough by design: synthesis and transcription each saturate the
CPU or GPU, so running them in parallel would only slow both down.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import logging
import os
import queue
import sys
import threading
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

logger = logging.getLogger(__name__)


class JobStatus(enum.StrEnum):
    """Lifecycle of a job."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINISHED = frozenset({JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED})


class JobCancelled(Exception):
    """Raised inside a job by ``JobContext.check`` after a cancel request."""


class AlreadyRunning(RuntimeError):
    """Another process holds the instance lock."""


@dataclasses.dataclass
class Job:
    """Snapshot of a job's state.

    Attributes:
        id: Unique id returned by ``JobManager.submit``.
        kind: Free-form label such as ``"tts"`` or ``"transcribe"``.
        status: Current lifecycle state.
        progress: Fraction done, from 0.0 to 1.0.
        message: Last progress message for the user.
        result: Return value of the job function once done.
        error: ``"ExceptionType: message"`` once failed.
        data: Structured progress for the UI, e.g. ``{"line": 4, "lines": 6,
            "cached": 2}`` or ``{"phase": "encoding"}``; each report merges
            its keys into it.
    """

    id: str
    kind: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    data: dict[str, Any] = dataclasses.field(default_factory=dict)


class JobContext:
    """Handle a running job uses to report progress and notice cancellation."""

    def __init__(self, manager: JobManager, job_id: str, cancel_event: threading.Event) -> None:
        """Binds the context to one job; created by ``JobManager`` only."""
        self._manager = manager
        self._job_id = job_id
        self._cancel_event = cancel_event

    @property
    def job_id(self) -> str:
        """Id of the job this context belongs to."""
        return self._job_id

    @property
    def cancelled(self) -> bool:
        """Whether cancellation was requested."""
        return self._cancel_event.is_set()

    def check(self) -> None:
        """Raises ``JobCancelled`` if cancellation was requested.

        Jobs call this between units of work (a line, a segment).
        """
        if self.cancelled:
            raise JobCancelled

    def report(
        self, progress: float, message: str | None = None, *, data: dict[str, Any] | None = None
    ) -> None:
        """Updates progress (clamped to 0–1) and, if given, the message and data.

        Args:
            progress: Fraction done.
            message: New message; None keeps the last one.
            data: Keys merged into ``Job.data``; None leaves it as it is.
        """
        self._manager._update(
            self._job_id, progress=min(max(progress, 0.0), 1.0), message=message, data=data
        )


@dataclasses.dataclass
class _Entry:
    job: Job
    fn: Callable[[JobContext], Any]
    cancel_event: threading.Event = dataclasses.field(default_factory=threading.Event)


class JobManager:
    """Runs submitted jobs one at a time on a background thread.

    All public methods are thread-safe and return copies, so callers (the UI
    poller, the CLI) never see a job change under them.
    """

    def __init__(self) -> None:
        """Starts the worker thread."""
        self._lock = threading.Condition()
        self._entries: dict[str, _Entry] = {}
        self._queue: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="notecast-jobs", daemon=True)
        self._worker.start()

    def submit(self, kind: str, fn: Callable[[JobContext], Any]) -> str:
        """Queues ``fn(ctx)`` to run after earlier jobs.

        Args:
            kind: Label for the job.
            fn: Work to run; its return value becomes ``Job.result``.

        Returns:
            The new job id.

        Raises:
            RuntimeError: If the manager was shut down.
        """
        job_id = uuid.uuid4().hex
        with self._lock:
            if self._closed:
                raise RuntimeError("JobManager is shut down")
            self._entries[job_id] = _Entry(Job(id=job_id, kind=kind), fn)
        self._queue.put(job_id)
        return job_id

    def get(self, job_id: str) -> Job:
        """Returns a snapshot of one job.

        Raises:
            KeyError: If the id is unknown.
        """
        with self._lock:
            return _snapshot(self._entries[job_id].job)

    def list(self) -> list[Job]:
        """Returns snapshots of all jobs in submission order."""
        with self._lock:
            return [_snapshot(entry.job) for entry in self._entries.values()]

    def cancel(self, job_id: str) -> bool:
        """Requests cancellation.

        A queued job is cancelled at once; a running job stops at its next
        ``ctx.check()``.

        Returns:
            True if the job was still queued or running.

        Raises:
            KeyError: If the id is unknown.
        """
        with self._lock:
            entry = self._entries[job_id]
            if entry.job.status in FINISHED:
                return False
            entry.cancel_event.set()
            if entry.job.status is JobStatus.QUEUED:
                entry.job.status = JobStatus.CANCELLED
                self._lock.notify_all()
            return True

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        """Blocks until the job finishes or ``timeout`` seconds pass.

        Returns:
            A snapshot of the job (check ``status`` after a timeout).

        Raises:
            KeyError: If the id is unknown.
        """
        with self._lock:
            self._lock.wait_for(lambda: self._entries[job_id].job.status in FINISHED, timeout)
            return _snapshot(self._entries[job_id].job)

    def shutdown(self, wait: bool = True) -> None:
        """Cancels pending and running jobs and stops the worker.

        Args:
            wait: Whether to wait for the worker thread to exit.
        """
        with self._lock:
            self._closed = True
            for job_id in self._entries:
                self.cancel(job_id)
        self._queue.put(None)
        if wait:
            self._worker.join()

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            job = self._entries[job_id].job
            if (data := changes.pop("data", None)) is not None:
                job.data = {**job.data, **data}
            for key, value in changes.items():
                if value is not None:
                    setattr(job, key, value)
            self._lock.notify_all()

    def _run(self) -> None:
        while (job_id := self._queue.get()) is not None:
            with self._lock:
                entry = self._entries[job_id]
                if entry.job.status is not JobStatus.QUEUED:
                    continue
                entry.job.status = JobStatus.RUNNING
            ctx = JobContext(self, job_id, entry.cancel_event)
            try:
                result = entry.fn(ctx)
            except JobCancelled:
                self._update(job_id, status=JobStatus.CANCELLED)
            except Exception as exc:  # A failing job must never kill the worker.
                logger.exception("job %s (%s) failed", job_id, entry.job.kind)
                self._update(job_id, status=JobStatus.FAILED, error=f"{type(exc).__name__}: {exc}")
            else:
                self._update(job_id, status=JobStatus.DONE, progress=1.0, result=result)


def _snapshot(job: Job) -> Job:
    # A copy of the data dict too, so a caller can never change the live job.
    return dataclasses.replace(job, data=dict(job.data))


@contextlib.contextmanager
def instance_lock(path: Path) -> Iterator[Path]:
    """Holds an exclusive, non-blocking lock on ``path`` for the block.

    The lock is released by the OS if the process dies, so a stale lock file
    never blocks the next start. The file is left in place on purpose:
    deleting it would let two processes lock different files.

    Args:
        path: Lock file, typically in the data dir.

    Yields:
        The lock file path.

    Raises:
        AlreadyRunning: If another process (or another open handle) holds it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as file:
        try:
            _lock_file(file)
        except OSError as exc:
            raise AlreadyRunning(f"another Notecast instance holds {path}") from exc
        try:
            file.seek(0)
            file.truncate()
            file.write(str(os.getpid()))
            file.flush()
            yield path
        finally:
            _unlock_file(file)


if sys.platform == "win32":
    import msvcrt

    def _lock_file(file: IO[str]) -> None:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock_file(file: IO[str]) -> None:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_file(file: IO[str]) -> None:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_file(file: IO[str]) -> None:
        fcntl.flock(file.fileno(), fcntl.LOCK_UN)
