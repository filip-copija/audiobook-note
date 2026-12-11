import dataclasses
import json
import subprocess
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from notecast import library, sync
from notecast.config import SyncSettings
from notecast.jobs import JobCancelled
from notecast.library import Entry, Library
from notecast.sync import SyncError, SyncResult

DESTRUCTIVE = {
    "sync",
    "move",
    "moveto",
    "delete",
    "deletefile",
    "purge",
    "rmdir",
    "rmdirs",
    "bisync",
}


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def lib() -> Iterator[Library]:
    with Library.open() as opened:
        yield opened


@pytest.fixture
def entry(tmp_path: Path, lib: Library) -> Entry:
    audio = tmp_path / "in" / "nagranie.mp3"
    audio.parent.mkdir()
    audio.write_bytes(b"audio")
    return lib.add_entry("tts", "Nagranie", audio, duration_s=1.0, engine="edge")


class FakeContext:
    def __init__(self, cancel_after_reports: int | None = None) -> None:
        self.reports: list[tuple[float, str | None]] = []
        self.cancel_after_reports = cancel_after_reports

    def check(self) -> None:
        if self.cancel_after_reports is not None and len(self.reports) >= self.cancel_after_reports:
            raise JobCancelled

    def report(self, progress: float, message: str | None = None) -> None:
        self.reports.append((progress, message))


class FakeProcess:
    """Prints the given lines, then exits with ``code`` (or waits to be terminated)."""

    def __init__(self, lines: Sequence[str], code: int = 0, block: bool = False) -> None:
        self.lines = lines
        self.code = code
        self.block = block
        self.terminated = threading.Event()
        self.killed = False

    @property
    def stdout(self) -> Iterator[str]:
        yield from (line + "\n" for line in self.lines)
        if self.block:
            self.terminated.wait(5)

    def wait(self, timeout: float | None = None) -> int:
        return -15 if self.terminated.is_set() else self.code

    def terminate(self) -> None:
        self.terminated.set()

    def kill(self) -> None:
        self.killed = True


class FakeSpawn:
    def __init__(self, process: FakeProcess) -> None:
        self.process = process
        self.argv: list[str] = []

    def __call__(self, argv: Sequence[str]) -> FakeProcess:
        self.argv = list(argv)
        return self.process


def stats_line(done: int, total: int, transfers: int = 0) -> str:
    stats = {"bytes": done, "totalBytes": total, "transfers": transfers, "errors": 0}
    return json.dumps({"level": "info", "msg": "\nTransferred: …", "stats": stats})


def error_line(msg: str, obj: str | None = None) -> str:
    record: dict[str, Any] = {"level": "error", "msg": msg, "source": "operations/x.go:1"}
    if obj:
        record["object"] = obj
    return json.dumps(record)


def test_upload_argv_copies_only() -> None:
    argv = sync.upload_argv("/usr/bin/rclone", Path("/lib/e1"), "gdrive:notecast/e1")
    assert argv == [
        "/usr/bin/rclone", "copy", "/lib/e1", "gdrive:notecast/e1",
        "--use-json-log", "--stats", "1s", "-v",
    ]  # fmt: skip
    with_config = sync.upload_argv("rclone", Path("/e"), "r:e", Path("/tmp/rc.conf"))
    assert with_config[-2:] == ["--config", "/tmp/rc.conf"]
    assert DESTRUCTIVE.isdisjoint(with_config)
    assert not any(arg.startswith("--delete") for arg in with_config)


@pytest.mark.parametrize(
    ("remote", "path", "expected"),
    [
        ("gdrive", "notecast", "gdrive:notecast/e1"),
        ("gdrive:", "notecast/", "gdrive:notecast/e1"),
        (" my-drive.2: ", "a/b", "my-drive.2:a/b/e1"),
        ("gdrive", "", "gdrive:e1"),
        (":local:", "/srv/backup", ":local:/srv/backup/e1"),
    ],
)
def test_remote_target(remote: str, path: str, expected: str) -> None:
    assert sync.remote_target(remote, path, "e1") == expected


@pytest.mark.parametrize("remote", ["", ":", "-v", "--config", "gdrive:folder", "a/b"])
def test_remote_target_rejects_non_names(remote: str) -> None:
    with pytest.raises(ValueError, match="invalid remote"):
        sync.remote_target(remote, "notecast", "e1")


def test_upload_reports_progress_and_counts(entry: Entry) -> None:
    spawn = FakeSpawn(
        FakeProcess(
            [
                json.dumps({"level": "info", "msg": "Copied (new)", "object": "audio.mp3"}),
                stats_line(500_000, 2_000_000, 1),
                "not json at all",
                stats_line(2_000_000, 2_000_000, 2),
            ]
        )
    )
    ctx = FakeContext()
    result = sync.upload(entry, "gdrive:", "notecast", ctx, config=Path("/x/rc.conf"), spawn=spawn)

    assert result == SyncResult(entry.id, f"gdrive:notecast/{entry.id}", True, 2, 2_000_000)
    assert spawn.argv[1:4] == ["copy", str(entry.dir), f"gdrive:notecast/{entry.id}"]
    assert spawn.argv[-2:] == ["--config", "/x/rc.conf"]
    assert ctx.reports == [
        (0.25, "Nagranie: 500.0 KB / 2.0 MB"),
        (1.0, "Nagranie: 2.0 MB / 2.0 MB"),
    ]


def test_upload_nothing_to_transfer(entry: Entry) -> None:
    spawn = FakeSpawn(FakeProcess([stats_line(0, 0, 0)]))
    ctx = FakeContext()
    result = sync.upload(entry, "r", "p", ctx, spawn=spawn)
    assert (result.ok, result.transferred, result.bytes) == (True, 0, 0)
    assert ctx.reports == [(0.0, "Nagranie: 0 B / 0 B")]


def test_upload_error_uses_last_error_line(entry: Entry) -> None:
    lines = [
        error_line("Failed to copy: mkdir /x: permission denied", "audio.mp3"),
        error_line("Attempt 1/3 failed with 1 errors and: mkdir /x: permission denied"),
        stats_line(0, 0),
        "Failed to copy with 1 errors: last error was: mkdir /x: permission denied",
    ]
    with pytest.raises(SyncError) as caught:
        sync.upload(entry, "r", "p", FakeContext(), spawn=FakeSpawn(FakeProcess(lines, code=1)))
    assert str(caught.value) == (
        "Failed to copy with 1 errors: last error was: mkdir /x: permission denied"
    )


def test_upload_error_from_json_only(entry: Entry) -> None:
    process = FakeProcess([error_line("Failed to copy: quota exceeded", "audio.mp3")], code=7)
    with pytest.raises(SyncError, match=r"^audio\.mp3: Failed to copy: quota exceeded$"):
        sync.upload(entry, "r", "p", FakeContext(), spawn=FakeSpawn(process))


def test_upload_error_without_output(entry: Entry) -> None:
    with pytest.raises(SyncError, match="rclone exited with code 3"):
        sync.upload(entry, "r", "p", FakeContext(), spawn=FakeSpawn(FakeProcess([], code=3)))


def test_upload_ignores_error_lines_when_rclone_succeeds(entry: Entry) -> None:
    process = FakeProcess([error_line("transient"), stats_line(5, 5, 1)], code=0)
    assert sync.upload(entry, "r", "p", FakeContext(), spawn=FakeSpawn(process)).ok


def test_upload_without_rclone(entry: Entry, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sync, "rclone_path", lambda: None)
    with pytest.raises(sync.RcloneNotFound, match="rclone not found"):
        sync.upload(entry, "r", "p", FakeContext())


def test_upload_spawn_failure(entry: Entry) -> None:
    def spawn(argv: Sequence[str]) -> FakeProcess:
        raise PermissionError("denied")

    with pytest.raises(SyncError, match="cannot run rclone: denied"):
        sync.upload(entry, "r", "p", FakeContext(), spawn=spawn)


def test_upload_bad_remote_or_missing_folder(entry: Entry, tmp_path: Path) -> None:
    spawn = FakeSpawn(FakeProcess([]))
    with pytest.raises(SyncError, match="invalid remote"):
        sync.upload(entry, "-x", "p", FakeContext(), spawn=spawn)
    gone = dataclasses.replace(entry, dir=tmp_path / "gone")
    with pytest.raises(SyncError, match="does not exist"):
        sync.upload(gone, "r", "p", FakeContext(), spawn=spawn)
    assert spawn.argv == []


def test_upload_cancel_terminates_rclone(entry: Entry) -> None:
    process = FakeProcess([stats_line(1, 10)], block=True)
    ctx = FakeContext(cancel_after_reports=1)
    with pytest.raises(JobCancelled):
        sync.upload(entry, "r", "p", ctx, spawn=FakeSpawn(process))
    assert process.terminated.is_set()


def test_upload_cancel_kills_rclone_that_ignores_terminate(
    entry: Entry, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Stubborn(FakeProcess):
        def wait(self, timeout: float | None = None) -> int:
            if timeout is not None and not self.killed:
                raise subprocess.TimeoutExpired("rclone", timeout)
            return -9

    process = Stubborn([stats_line(1, 10)], block=True)
    with pytest.raises(JobCancelled):
        sync.upload(entry, "r", "p", FakeContext(cancel_after_reports=1), spawn=FakeSpawn(process))
    assert process.killed


def test_upload_cancelled_before_start(entry: Entry) -> None:
    spawn = FakeSpawn(FakeProcess([]))
    with pytest.raises(JobCancelled):
        sync.upload(entry, "r", "p", FakeContext(cancel_after_reports=0), spawn=spawn)
    assert spawn.argv == []


def test_parse_log_line() -> None:
    assert sync.parse_log_line('{"level": "info", "msg": "x"}') == {"level": "info", "msg": "x"}
    assert sync.parse_log_line("Failed to create file system") is None
    assert sync.parse_log_line("{broken") is None
    assert sync.parse_log_line("[1, 2]") is None


class FakeRun:
    def __init__(self, stdout: str = "", stderr: str = "", code: int = 0) -> None:
        self.result = subprocess.CompletedProcess([], code, stdout, stderr)
        self.argv: list[str] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.argv = argv
        assert kwargs.get("shell") is not True
        return self.result


def test_list_remotes(monkeypatch: pytest.MonkeyPatch) -> None:
    run = FakeRun("gdrive:\nnextcloud:\n\n")
    monkeypatch.setattr(sync, "rclone_path", lambda: "/usr/bin/rclone")
    monkeypatch.setattr(sync.subprocess, "run", run)
    assert sync.list_remotes(Path("/tmp/rc.conf")) == ["gdrive", "nextcloud"]
    assert run.argv == ["/usr/bin/rclone", "listremotes", "--config", "/tmp/rc.conf"]
    assert sync.list_remotes() == ["gdrive", "nextcloud"]
    assert run.argv == ["/usr/bin/rclone", "listremotes"]


def test_list_remotes_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sync, "rclone_path", lambda: "/usr/bin/rclone")
    monkeypatch.setattr(sync.subprocess, "run", FakeRun(stderr="boom\nconfig broken\n", code=1))
    with pytest.raises(SyncError, match="^config broken$"):
        sync.list_remotes()
    monkeypatch.setattr(sync, "rclone_path", lambda: None)
    with pytest.raises(sync.RcloneNotFound):
        sync.list_remotes()


def test_version(monkeypatch: pytest.MonkeyPatch) -> None:
    run = FakeRun("rclone v1.60.1-DEV\n- os/version: ubuntu\n")
    monkeypatch.setattr(sync, "rclone_path", lambda: "/usr/bin/rclone")
    monkeypatch.setattr(sync.subprocess, "run", run)
    assert sync.version() == "v1.60.1-DEV"
    assert run.argv == ["/usr/bin/rclone", "version"]


def test_version_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, 30)

    monkeypatch.setattr(sync, "rclone_path", lambda: "/usr/bin/rclone")
    monkeypatch.setattr(sync.subprocess, "run", run)
    with pytest.raises(SyncError, match="cannot run rclone"):
        sync.version()


class FakeUploader:
    """Stands in for ``sync.upload``; records calls and the status seen during the upload."""

    def __init__(self, lib: Library, fail: dict[str, Exception] | None = None) -> None:
        self.lib = lib
        self.fail = fail or {}
        self.calls: list[tuple[str, str, str, Path | None]] = []
        self.status_during: list[str] = []

    def __call__(
        self, entry: Entry, remote: str, path: str, ctx: Any, *, config: Path | None = None
    ) -> SyncResult:
        self.calls.append((entry.id, remote, path, config))
        self.status_during.append(self.lib.get(entry.id).sync_status)
        ctx.report(0.5, "half")
        if entry.id in self.fail:
            raise self.fail[entry.id]
        return SyncResult(entry.id, f"{remote}:{path}/{entry.id}", transferred=2, bytes=10)


SETTINGS = SyncSettings(remote="gdrive", path="notecast")


def _add(lib: Library, tmp_path: Path, title: str) -> Entry:
    audio = tmp_path / "in" / f"{title}.mp3"
    audio.parent.mkdir(exist_ok=True)
    audio.write_bytes(title.encode())
    return lib.add_entry("tts", title, audio, duration_s=1.0, engine="edge")


def test_sync_entry_pending_then_synced(entry: Entry, lib: Library) -> None:
    meta_before = (entry.dir / "meta.json").read_bytes()
    uploader = FakeUploader(lib)
    result = sync.sync_entry(
        lib, entry.id, SETTINGS, FakeContext(), config=Path("/c"), uploader=uploader
    )
    assert result.ok and result.transferred == 2
    assert uploader.calls == [(entry.id, "gdrive", "notecast", Path("/c"))]
    assert uploader.status_during == ["pending"]
    stored = lib.get(entry.id)
    assert (stored.sync_status, stored.sync_error) == ("synced", None)
    assert (entry.dir / "meta.json").read_bytes() == meta_before


def test_sync_entry_failure_records_error(entry: Entry, lib: Library) -> None:
    uploader = FakeUploader(lib, {entry.id: SyncError("didn't find section in config file")})
    result = sync.sync_entry(lib, entry.id, SETTINGS, FakeContext(), uploader=uploader)
    assert not result.ok
    assert result.error == "didn't find section in config file"
    assert result.target == f"gdrive:notecast/{entry.id}"
    stored = lib.get(entry.id)
    assert (stored.sync_status, stored.sync_error) == ("error", result.error)
    # A later success clears the error.
    sync.sync_entry(lib, entry.id, SETTINGS, FakeContext(), uploader=FakeUploader(lib))
    assert (lib.get(entry.id).sync_status, lib.get(entry.id).sync_error) == ("synced", None)


def test_sync_entry_cancel_and_crash_never_stay_pending(entry: Entry, lib: Library) -> None:
    uploader = FakeUploader(lib, {entry.id: JobCancelled()})
    with pytest.raises(JobCancelled):
        sync.sync_entry(lib, entry.id, SETTINGS, FakeContext(), uploader=uploader)
    assert (lib.get(entry.id).sync_status, lib.get(entry.id).sync_error) == (
        "error",
        "upload cancelled",
    )
    uploader = FakeUploader(lib, {entry.id: KeyError("bug")})
    with pytest.raises(KeyError):
        sync.sync_entry(lib, entry.id, SETTINGS, FakeContext(), uploader=uploader)
    assert lib.get(entry.id).sync_status == "error"
    assert lib.get(entry.id).sync_error == "KeyError: 'bug'"


def test_sync_entry_needs_a_remote(entry: Entry, lib: Library) -> None:
    uploader = FakeUploader(lib)
    for settings in (SyncSettings(), SyncSettings(remote="  ")):
        with pytest.raises(SyncError, match="no remote configured"):
            sync.sync_entry(lib, entry.id, settings, FakeContext(), uploader=uploader)
    assert uploader.calls == []
    assert lib.get(entry.id).sync_status == "off"


def test_sync_entry_unknown_id(lib: Library) -> None:
    with pytest.raises(library.EntryNotFound):
        sync.sync_entry(lib, "nope", SETTINGS, FakeContext(), uploader=FakeUploader(lib))


def test_sync_all_skips_synced_and_continues_after_failure(tmp_path: Path, lib: Library) -> None:
    first, second, third = (_add(lib, tmp_path, title) for title in ("a", "b", "c"))
    lib.set_sync_status(second.id, "synced")
    uploader = FakeUploader(lib, {first.id: SyncError("quota")})
    ctx = FakeContext()

    results = sync.sync_all(lib, SETTINGS, ctx, uploader=uploader)
    assert [(r.entry_id, r.ok) for r in results] == [(first.id, False), (third.id, True)]
    assert [call[0] for call in uploader.calls] == [first.id, third.id]
    assert [lib.get(e.id).sync_status for e in (first, second, third)] == [
        "error",
        "synced",
        "synced",
    ]
    # Progress is spread over the entries.
    assert ctx.reports == [(0.25, "[1/2] half"), (0.75, "[2/2] half"), (1.0, "2 entries")]

    everything = sync.sync_all(
        lib, SETTINGS, FakeContext(), include_synced=True, uploader=FakeUploader(lib)
    )
    assert [r.entry_id for r in everything] == [first.id, second.id, third.id]


def test_sync_all_needs_a_remote_and_stops_on_cancel(tmp_path: Path, lib: Library) -> None:
    with pytest.raises(SyncError, match="no remote"):
        sync.sync_all(lib, SyncSettings(), FakeContext(), uploader=FakeUploader(lib))
    _add(lib, tmp_path, "a")
    uploader = FakeUploader(lib)
    with pytest.raises(JobCancelled):
        sync.sync_all(lib, SETTINGS, FakeContext(cancel_after_reports=0), uploader=uploader)
    assert uploader.calls == []


@pytest.mark.parametrize(
    "settings",
    [SyncSettings(remote="gdrive", auto=False), SyncSettings(remote="", auto=True)],
)
def test_auto_upload_off(entry: Entry, lib: Library, settings: SyncSettings) -> None:
    uploader = FakeUploader(lib)
    assert sync.auto_upload(lib, entry.id, settings, uploader=uploader) is None
    assert uploader.calls == []
    assert lib.get(entry.id).sync_status == "off"


def test_auto_upload_on(entry: Entry, lib: Library) -> None:
    settings = SyncSettings(remote="gdrive:", path="n", auto=True)
    result = sync.auto_upload(lib, entry.id, settings, uploader=FakeUploader(lib))
    assert result is not None and result.ok
    assert lib.get(entry.id).sync_status == "synced"


def test_auto_upload_never_raises(
    entry: Entry, lib: Library, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="notecast.sync")
    settings = SyncSettings(remote="gdrive", auto=True)
    failing = FakeUploader(lib, {entry.id: SyncError("network down")})
    result = sync.auto_upload(lib, entry.id, settings, uploader=failing)
    assert result is not None and not result.ok
    assert (lib.get(entry.id).sync_status, lib.get(entry.id).sync_error) == (
        "error",
        "network down",
    )
    assert "network down" in caplog.text

    crashing = FakeUploader(lib, {entry.id: RuntimeError("bug")})
    crashed = sync.auto_upload(lib, entry.id, settings, uploader=crashing)
    assert crashed == SyncResult(entry.id, "gdrive", ok=False, error="RuntimeError: bug")
    assert lib.get(entry.id).sync_error == "RuntimeError: bug"
    missing = sync.auto_upload(lib, "nope", settings, uploader=FakeUploader(lib))
    assert missing is not None and missing.error == "EntryNotFound: 'nope'"
