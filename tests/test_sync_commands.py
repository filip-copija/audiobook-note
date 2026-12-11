from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from notecast import config, library, sync
from notecast.cli import build_parser, main
from notecast.config import Settings, SyncSettings
from notecast.jobs import JobCancelled
from notecast.library import Entry, Library
from notecast.sync import SyncError, SyncResult


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


class FakeUpload:
    def __init__(self, fail: dict[str, Exception] | None = None, transferred: int = 2) -> None:
        self.fail = fail or {}
        self.transferred = transferred
        self.calls: list[tuple[str, str, str, Path | None]] = []

    def __call__(
        self, entry: Entry, remote: str, path: str, ctx: Any, *, config: Path | None = None
    ) -> SyncResult:
        self.calls.append((entry.id, remote, path, config))
        ctx.report(1.0, "done")
        if entry.id in self.fail:
            raise self.fail[entry.id]
        return SyncResult(
            entry.id, f"{remote}:{path}/{entry.id}", transferred=self.transferred, bytes=42
        )


@pytest.fixture
def upload(monkeypatch: pytest.MonkeyPatch) -> FakeUpload:
    fake = FakeUpload()
    monkeypatch.setattr(sync, "upload", fake)
    return fake


def _add(tmp_path: Path, title: str = "Nagranie") -> Entry:
    audio = tmp_path / "in" / f"{title}.mp3"
    audio.parent.mkdir(exist_ok=True)
    audio.write_bytes(b"audio")
    with Library.open() as lib:
        return lib.add_entry("tts", title, audio, duration_s=1.0, engine="edge")


def _status(entry_id: str) -> tuple[str, str | None]:
    with Library.open() as lib:
        entry = lib.get(entry_id)
    return entry.sync_status, entry.sync_error


def test_help_lists_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["sync", "--help"])
    out = capsys.readouterr().out
    for option in ("ENTRY_ID", "--all", "--include-synced", "--remote NAME", "--path P"):
        assert option in out
    assert "remotes" in out and "never deleted" in out


def test_sync_one_entry_with_settings(
    tmp_path: Path, upload: FakeUpload, capsys: pytest.CaptureFixture[str]
) -> None:
    config.save(Settings(sync=SyncSettings(remote="gdrive", path="notecast")))
    entry = _add(tmp_path)
    assert main(["sync", entry.id]) == 0
    assert upload.calls == [(entry.id, "gdrive", "notecast", None)]
    assert _status(entry.id) == ("synced", None)
    assert capsys.readouterr().out == (
        f"synced  {entry.id} -> gdrive:notecast/{entry.id} (2 files, 42 bytes copied)\n"
    )


def test_sync_overrides_remote_path_and_rclone_config(
    tmp_path: Path, upload: FakeUpload, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = _add(tmp_path)
    upload.transferred = 0
    rc = tmp_path / "rclone.conf"
    argv = ["sync", entry.id, "--remote", "nc:", "--path", "", "--rclone-config", str(rc)]
    assert main(argv) == 0
    assert upload.calls == [(entry.id, "nc:", "", rc)]
    assert "(up to date, nothing copied)" in capsys.readouterr().out


def test_sync_failure_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = _add(tmp_path)
    monkeypatch.setattr(sync, "upload", FakeUpload({entry.id: SyncError("quota exceeded")}))
    assert main(["sync", entry.id, "--remote", "gdrive"]) == 1
    assert f"error   {entry.id}: quota exceeded" in capsys.readouterr().err
    assert _status(entry.id) == ("error", "quota exceeded")


def test_sync_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config.save(Settings(sync=SyncSettings(remote="gdrive")))
    first, second, third = (_add(tmp_path, title) for title in ("a", "b", "c"))
    with Library.open() as lib:
        lib.set_sync_status(second.id, "synced")
    fake = FakeUpload({third.id: SyncError("network down")})
    monkeypatch.setattr(sync, "upload", fake)

    assert main(["sync", "--all"]) == 1
    assert [call[0] for call in fake.calls] == [first.id, third.id]
    captured = capsys.readouterr()
    assert captured.out.startswith(f"synced  {first.id} ")
    assert f"error   {third.id}: network down" in captured.err

    fake.fail.clear()
    assert main(["sync", "--all"]) == 0
    assert [call[0] for call in fake.calls[2:]] == [third.id]
    assert main(["sync", "--all", "--include-synced"]) == 0
    assert len(fake.calls) == 6


def test_sync_all_with_nothing_to_do(
    upload: FakeUpload, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["sync", "--all", "--remote", "gdrive"]) == 0
    assert "nothing to upload" in capsys.readouterr().err
    assert upload.calls == []


@pytest.mark.parametrize("argv", [["sync"], ["sync", "some-id", "--all"]])
def test_sync_needs_one_target(
    argv: list[str], upload: FakeUpload, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 1
    assert "give one ENTRY_ID or --all" in capsys.readouterr().err


def test_sync_without_remote(
    tmp_path: Path, upload: FakeUpload, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = _add(tmp_path)
    assert main(["sync", entry.id]) == 1
    assert "no remote configured" in capsys.readouterr().err
    assert upload.calls == []
    assert _status(entry.id) == ("off", None)


def test_sync_unknown_entry(upload: FakeUpload, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sync", "nope", "--remote", "gdrive"]) == 1
    assert "no library entry with id 'nope'" in capsys.readouterr().err


def test_sync_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = _add(tmp_path)
    monkeypatch.setattr(sync, "upload", FakeUpload({entry.id: JobCancelled()}))
    assert main(["sync", entry.id, "--remote", "gdrive"]) == 130
    assert "cancelled" in capsys.readouterr().err
    assert _status(entry.id) == ("error", "upload cancelled")


def test_sync_remotes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[Path | None] = []

    def list_remotes(rclone_config: Path | None = None) -> Sequence[str]:
        seen.append(rclone_config)
        return ["gdrive", "nc"]

    monkeypatch.setattr(sync, "list_remotes", list_remotes)
    config.save(Settings(sync=SyncSettings(remote="nc:")))
    assert main(["sync", "remotes", "--rclone-config", "/x/rc.conf"]) == 0
    assert capsys.readouterr().out == "gdrive:\nnc:  (default)\n"
    assert seen == [Path("/x/rc.conf")]


def test_sync_remotes_empty_or_missing_rclone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sync, "list_remotes", lambda rclone_config=None: [])
    assert main(["sync", "remotes"]) == 0
    assert "rclone config" in capsys.readouterr().err

    def missing(rclone_config: Path | None = None) -> list[str]:
        raise sync.RcloneNotFound("rclone not found on PATH")

    monkeypatch.setattr(sync, "list_remotes", missing)
    assert main(["sync", "remotes"]) == 1
    assert "error: rclone not found on PATH" in capsys.readouterr().err


def test_library_show_includes_sync_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = _add(tmp_path)
    with Library.open() as lib:
        lib.set_sync_status(entry.id, "error", "quota exceeded")
    assert main(["library", "show", entry.id]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(line.split() == ["sync_status", "error"] for line in lines)
    assert any(line.split(maxsplit=1) == ["sync_error", "quota exceeded"] for line in lines)
