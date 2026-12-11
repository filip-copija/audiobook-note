"""Uploads with the real rclone binary to an ``alias`` remote on a temp dir.

rclone only ever sees a temp config file (``--config`` and ``RCLONE_CONFIG``),
never the user's own remotes.
"""

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from notecast import config, library, sync
from notecast.cli import main
from notecast.config import Settings, SyncSettings
from notecast.library import Entry, Library

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("rclone") is None, reason="rclone is not installed"),
]

REMOTE = "notecasttest"


class Context:
    def __init__(self) -> None:
        self.reports: list[float] = []

    def check(self) -> None:
        return None

    def report(self, progress: float, message: str | None = None) -> None:
        self.reports.append(progress)


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def remote_dir(tmp_path: Path) -> Path:
    path = tmp_path / "cloud"
    path.mkdir()
    return path


@pytest.fixture
def rclone_config(tmp_path: Path, remote_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "rclone.conf"
    path.write_text(f"[{REMOTE}]\ntype = alias\nremote = {remote_dir}\n", encoding="utf-8")
    # Belt and braces: even a call without --config only sees the temp file.
    monkeypatch.setenv("RCLONE_CONFIG", str(path))
    return path


@pytest.fixture
def lib() -> Iterator[Library]:
    with Library.open() as opened:
        yield opened


@pytest.fixture
def entry(tmp_path: Path, lib: Library) -> Entry:
    source = tmp_path / "in"
    source.mkdir()
    (source / "nagranie.mp3").write_bytes(os.urandom(300_000))
    (source / "peaks.json").write_text('{"version": 1, "peaks": [0.5]}', encoding="utf-8")
    return lib.add_entry(
        "tts",
        "Szyfrowanie postkwantowe",
        source / "nagranie.mp3",
        duration_s=12.0,
        engine="edge",
        peaks_path=source / "peaks.json",
    )


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(folder)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def test_copy_then_nothing_then_never_delete(
    entry: Entry, lib: Library, remote_dir: Path, rclone_config: Path
) -> None:
    settings = SyncSettings(remote=f"{REMOTE}:", path="notecast")
    ctx = Context()

    first = sync.sync_entry(lib, entry.id, settings, ctx, config=rclone_config)
    assert first.ok, first.error
    assert first.target == f"{REMOTE}:notecast/{entry.id}"
    assert first.transferred == 3 and first.bytes > 300_000
    assert ctx.reports and ctx.reports[-1] == 1.0
    uploaded = remote_dir / "notecast" / entry.id
    assert sorted(p.name for p in uploaded.iterdir()) == ["audio.mp3", "meta.json", "peaks.json"]
    assert (uploaded / "audio.mp3").read_bytes() == entry.audio_path.read_bytes()
    assert (lib.get(entry.id).sync_status, lib.get(entry.id).sync_error) == ("synced", None)
    # The status change did not touch meta.json, so the remote copy still matches.
    assert (uploaded / "meta.json").read_bytes() == (entry.dir / "meta.json").read_bytes()
    before = _snapshot(remote_dir)

    second = sync.sync_entry(lib, entry.id, settings, Context(), config=rclone_config)
    assert second.ok and second.transferred == 0 and second.bytes == 0
    assert _snapshot(remote_dir) == before

    (entry.dir / "peaks.json").unlink()
    third = sync.sync_entry(lib, entry.id, settings, Context(), config=rclone_config)
    assert third.ok and third.transferred == 0
    assert _snapshot(remote_dir) == before  # deleted locally, still in the cloud

    lib.rename(entry.id, "Nowy tytuł")
    fourth = sync.sync_entry(lib, entry.id, settings, Context(), config=rclone_config)
    assert fourth.ok and fourth.transferred == 1
    assert '"title": "Nowy tytuł"' in (uploaded / "meta.json").read_text(encoding="utf-8")
    assert (uploaded / "peaks.json").exists()


def test_unknown_remote_sets_error(entry: Entry, lib: Library, rclone_config: Path) -> None:
    settings = SyncSettings(remote="nosuchremote", path="notecast")
    result = sync.sync_entry(lib, entry.id, settings, Context(), config=rclone_config)
    assert not result.ok
    assert result.error is not None and "didn't find section in config file" in result.error
    stored = lib.get(entry.id)
    assert (stored.sync_status, stored.sync_error) == ("error", result.error)


def test_unwritable_target_sets_error(
    entry: Entry, lib: Library, tmp_path: Path, rclone_config: Path
) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file", encoding="utf-8")
    settings = SyncSettings(remote=":local:", path=str(blocker))
    result = sync.sync_entry(lib, entry.id, settings, Context(), config=rclone_config)
    assert not result.ok and result.error
    assert lib.get(entry.id).sync_status == "error"
    assert blocker.read_text(encoding="utf-8") == "file"


def test_cli_remotes_and_sync(
    entry: Entry,
    remote_dir: Path,
    rclone_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config.save(Settings(sync=SyncSettings(remote=REMOTE, path="lib")))
    assert main(["sync", "remotes", "--rclone-config", str(rclone_config)]) == 0
    assert capsys.readouterr().out == f"{REMOTE}:  (default)\n"

    assert main(["sync", entry.id, "--rclone-config", str(rclone_config)]) == 0
    assert capsys.readouterr().out.startswith(f"synced  {entry.id} -> {REMOTE}:lib/{entry.id} (3")
    assert main(["sync", "--all", "--include-synced"]) == 0  # RCLONE_CONFIG from the env
    assert "up to date, nothing copied" in capsys.readouterr().out
    assert (remote_dir / "lib" / entry.id / "audio.mp3").is_file()
