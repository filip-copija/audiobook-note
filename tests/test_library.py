import dataclasses
import json
import sqlite3
import subprocess
import threading
from pathlib import Path

import pytest

from notecast import config, library
from notecast.config import LibrarySettings, Settings
from notecast.library import Entry, EntryNotFound, Library
from notecast.paths import AppPaths

REAL_SYSTEM_TRASH = library._system_trash


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps tests out of the user's real desktop trash."""
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def lib() -> Library:
    return Library.open()


def _file(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _add(lib: Library, tmp_path: Path, title: str = "Notatka", **kwargs: object) -> Entry:
    audio = _file(tmp_path / "in" / f"{title}.MP3", "audio")
    defaults: dict[str, object] = {"duration_s": 12.5, "engine": "edge", "voice": "zofia"}
    return lib.add_entry("tts", title, audio, **{**defaults, **kwargs})  # type: ignore[arg-type]


def _meta(entry: Entry) -> dict[str, object]:
    return json.loads((entry.dir / library.META_FILE_NAME).read_text(encoding="utf-8"))


def _row(lib: Library, entry_id: str) -> dict[str, object]:
    conn = sqlite3.connect(lib.db_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
    conn.close()
    return dict(row)


def test_migration_from_empty_db(isolated_home: Path, lib: Library) -> None:
    assert lib.db_path == isolated_home / "data" / "library.db"
    assert lib.root == isolated_home / "library"
    conn = sqlite3.connect(lib.db_path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == library.SCHEMA_VERSION == 2
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    columns = [row[1] for row in conn.execute("PRAGMA table_info(entries)")]
    conn.close()
    assert columns == [field.name for field in dataclasses.fields(Entry)]
    assert lib.entries() == []
    assert lib.quick_check() == "ok"
    # Reopening an up-to-date database runs no migration and keeps the data.
    Library.open().close()


def test_newer_schema_is_refused(lib: Library) -> None:
    conn = sqlite3.connect(lib.db_path)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(RuntimeError, match="newer than this app"):
        Library.open()


def test_add_copies_files_and_meta_matches_row(tmp_path: Path, lib: Library) -> None:
    script = _file(tmp_path / "in" / "s.txt", "# TYTUL: T\nL: a\n")
    peaks = _file(tmp_path / "in" / "p.json", "[0.1, 0.5]")
    entry = _add(
        lib,
        tmp_path,
        "Zażółć: gęślą/jaźń",
        script_path=script,
        source_path=script,
        peaks_path=peaks,
        line_starts=[(5, 0.0), (6, 3.25)],
    )
    assert entry.dir.parent == lib.root
    assert entry.id == entry.dir.name
    assert "-zazolc-gesla-jazn-" in entry.id
    assert entry.audio_file == "audio.mp3"
    assert entry.audio_path.read_text() == "audio"
    assert (entry.dir / "script.txt").read_text() == script.read_text()
    assert entry.peaks_file == "peaks.json"
    assert entry.line_starts == ((5, 0.0), (6, 3.25))
    assert entry.source_path == str(script)
    assert entry.opened is False
    assert entry.sync_status == "off"
    assert script.exists()  # inputs stay in place
    assert lib.get(entry.id) == entry

    meta = _meta(entry)
    assert meta == entry.meta_dict()
    assert meta["dir"] == entry.id
    assert meta["source_path"] == "s.txt"
    assert library.LOCAL_FIELDS.isdisjoint(meta)
    assert {"position_s", "opened"} <= library.LOCAL_FIELDS
    row = _row(lib, entry.id)
    assert row == {
        **meta,
        "line_starts": json.dumps(meta["line_starts"]),
        "transcript_files": json.dumps(meta["transcript_files"]),
        "source_path": str(script),
        "position_s": 0.0,
        "opened": 0,
        "sync_status": "off",
        "sync_error": None,
    }


def test_transcript_entry(tmp_path: Path, lib: Library) -> None:
    exports = [_file(tmp_path / "out" / f"x.{ext}", ext) for ext in ("txt", "srt", "md")]
    audio = _file(tmp_path / "in" / "wykład.wav")
    entry = lib.add_entry(
        "transcript", "wykład.wav", audio, duration_s=3.0, engine="whisper",
        transcript_files=exports,
    )  # fmt: skip
    assert entry.transcript_files == ("transcript.txt", "transcript.srt", "transcript.md")
    assert entry.voice == ""
    assert (entry.dir / "transcript.srt").read_text() == "srt"
    assert _meta(entry)["transcript_files"] == list(entry.transcript_files)


def test_add_rejects_bad_input_and_cleans_up(tmp_path: Path, lib: Library) -> None:
    audio = _file(tmp_path / "a.mp3")
    with pytest.raises(ValueError):
        lib.add_entry("podcast", "t", audio, duration_s=1, engine="e")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        lib.add_entry(
            "transcript", "t", audio, duration_s=1, engine="e",
            transcript_files=[_file(tmp_path / "a.txt"), _file(tmp_path / "b.txt")],
        )  # fmt: skip
    with pytest.raises(FileNotFoundError):
        lib.add_entry("tts", "t", tmp_path / "missing.mp3", duration_s=1, engine="e")
    assert [p for p in lib.root.iterdir()] == []
    assert lib.entries() == []


def test_search_and_sort(tmp_path: Path, lib: Library) -> None:
    a = _add(lib, tmp_path, "Łódź nocą", duration_s=30)
    b = _add(lib, tmp_path, "algorytmy", duration_s=10)
    c = _add(lib, tmp_path, "Zebra", duration_s=20)
    ids = lambda entries: [e.id for e in entries]  # noqa: E731

    assert ids(lib.entries(sort="created", descending=False)) == [a.id, b.id, c.id]
    assert ids(lib.entries()) == [c.id, b.id, a.id]
    assert ids(lib.entries(sort="title", descending=False)) == [b.id, c.id, a.id]
    assert ids(lib.entries(sort="duration")) == [a.id, c.id, b.id]
    assert ids(lib.entries("ŁÓDŹ")) == [a.id]
    assert ids(lib.entries("r", sort="title", descending=False)) == [b.id, c.id]
    assert lib.entries("brak") == []
    assert ids(lib.entries(kind="tts")) == ids(lib.entries())
    assert lib.entries(kind="transcript") == []
    with pytest.raises(ValueError):
        lib.entries(sort="size")  # type: ignore[arg-type]


def test_rename_position_opened(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    renamed = lib.rename(entry.id, "Nowa nazwa")
    assert renamed.title == "Nowa nazwa" and renamed.dir == entry.dir
    with pytest.raises(ValueError):
        lib.rename(entry.id, "  ")
    assert lib.set_position(entry.id, 42.5).position_s == 42.5
    assert lib.set_position(entry.id, -3).position_s == 0.0
    lib.set_position(entry.id, 61.0)
    assert lib.mark_opened(entry.id).opened is True

    reloaded = Library.open().get(entry.id)
    assert (reloaded.title, reloaded.position_s, reloaded.opened) == ("Nowa nazwa", 61.0, True)
    assert _meta(reloaded) == reloaded.meta_dict()
    assert _row(lib, entry.id)["opened"] == 1


def test_missing_entry(lib: Library) -> None:
    for call in (
        lambda: lib.get("nope"),
        lambda: lib.rename("nope", "x"),
        lambda: lib.set_position("nope", 1),
        lambda: lib.set_sync_status("nope", "synced"),
        lambda: lib.remove("nope"),
        lambda: lib.export("nope", Path("x")),
    ):
        with pytest.raises(EntryNotFound):
            call()


def test_sync_status_transitions_keep_meta_json_unchanged(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    meta_file = entry.dir / library.META_FILE_NAME
    before = meta_file.read_bytes()
    mtime = meta_file.stat().st_mtime_ns

    pending = lib.set_sync_status(entry.id, "pending")
    assert (pending.sync_status, pending.sync_error) == ("pending", None)
    failed = lib.set_sync_status(entry.id, "error", "remote: brak miejsca")
    assert (failed.sync_status, failed.sync_error) == ("error", "remote: brak miejsca")
    reloaded = Library.open().get(entry.id)
    assert (reloaded.sync_status, reloaded.sync_error) == ("error", "remote: brak miejsca")
    assert _row(lib, entry.id)["sync_error"] == "remote: brak miejsca"
    # A later success clears the old message.
    synced = lib.set_sync_status(entry.id, "synced", "ignored")
    assert (synced.sync_status, synced.sync_error) == ("synced", None)
    assert lib.set_sync_status(entry.id, "off").sync_status == "off"
    assert lib.get(entry.id) == dataclasses.replace(entry, sync_status="off")

    assert meta_file.read_bytes() == before
    assert meta_file.stat().st_mtime_ns == mtime
    assert sorted(p.name for p in entry.dir.iterdir()) == ["audio.mp3", "meta.json"]


def test_other_updates_keep_sync_state_out_of_meta(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    lib.set_sync_status(entry.id, "error", "boom")
    renamed = lib.rename(entry.id, "Inny tytuł")
    assert (renamed.sync_status, renamed.sync_error) == ("error", "boom")
    meta = _meta(renamed)
    assert meta["title"] == "Inny tytuł"
    assert library.LOCAL_FIELDS.isdisjoint(meta)


def test_set_sync_status_rejects_bad_input(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    with pytest.raises(ValueError, match="unknown sync status"):
        lib.set_sync_status(entry.id, "done")  # type: ignore[arg-type]
    for message in (None, "", "  "):
        with pytest.raises(ValueError, match="needs a message"):
            lib.set_sync_status(entry.id, "error", message)
    assert lib.get(entry.id).sync_status == "off"


def test_remove_moves_folder_to_library_trash(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    lib.remove(entry.id)
    assert not entry.dir.exists()
    assert lib.entries() == []
    trashed = list((lib.root / library.TRASH_DIR_NAME).iterdir())
    assert len(trashed) == 1 and (trashed[0] / "audio.mp3").read_text() == "audio"


def test_replace_audio(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    lib.mark_opened(entry.id)
    conn = sqlite3.connect(lib.db_path)
    conn.execute("UPDATE entries SET verify_match_pct = 91.0 WHERE id = ?", (entry.id,))
    conn.commit()
    conn.close()
    new = _file(tmp_path / "regen" / "new.mp3", "new audio")
    peaks = _file(tmp_path / "regen" / "peaks.json", "[1]")

    updated = lib.replace_audio(
        entry.id, new, duration_s=13.0, peaks_path=peaks, line_starts=[(5, 0.5)]
    )
    assert updated.audio_path.read_text() == "new audio"
    assert not new.exists()
    assert (updated.duration_s, updated.peaks_file, updated.line_starts) == (
        13.0, "peaks.json", ((5, 0.5),),
    )  # fmt: skip
    assert updated.verify_match_pct is None
    assert updated.opened is True
    assert sorted(p.name for p in entry.dir.iterdir()) == ["audio.mp3", "meta.json", "peaks.json"]
    old = list((lib.root / library.TRASH_DIR_NAME).iterdir())
    assert [p.read_text() for p in old] == ["audio"]
    assert _meta(updated) == updated.meta_dict() == lib.get(entry.id).meta_dict()

    with pytest.raises(FileNotFoundError):
        lib.replace_audio(entry.id, tmp_path / "missing.mp3")


def test_replace_audio_with_other_format(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    updated = lib.replace_audio(entry.id, _file(tmp_path / "n.WAV", "wav"))
    assert updated.audio_file == "audio.wav"
    assert not (entry.dir / "audio.mp3").exists()


def test_custom_library_dir(tmp_path: Path, isolated_home: Path) -> None:
    custom = tmp_path / "Moje nagrania"
    config.save(dataclasses.replace(Settings(), library=LibrarySettings(dir=str(custom))))
    lib = Library.open()
    assert lib.root == custom
    assert lib.db_path == isolated_home / "data" / "library.db"
    entry = _add(lib, tmp_path)
    assert entry.dir.parent == custom
    assert not (isolated_home / "library").exists() or not any(
        (isolated_home / "library").iterdir()
    )
    assert library.library_root(Settings(library=LibrarySettings(dir="~/x"))) == (Path.home() / "x")


def test_export(tmp_path: Path, lib: Library) -> None:
    script = _file(tmp_path / "in" / "s.txt", "skrypt")
    entry = _add(lib, tmp_path, "Lekcja: 1", script_path=script)
    dest = tmp_path / "eksport"
    first = lib.export(entry.id, dest)
    assert [p.name for p in first] == ["Lekcja_ 1.mp3", "Lekcja_ 1.script.txt"]
    second = lib.export(entry.id, dest)
    assert [p.name for p in second] == ["Lekcja_ 1 (2).mp3", "Lekcja_ 1.script (2).txt"]
    assert second[0].read_text() == "audio"


def test_show_in_folder_uses_argv(
    tmp_path: Path, lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(library.sys, "platform", "linux")
    monkeypatch.setattr(library.subprocess, "Popen", lambda argv, **kwargs: calls.append(argv))
    entry = _add(lib, tmp_path)
    lib.show_in_folder(entry.id)
    assert calls == [["xdg-open", str(entry.dir)]]


def test_system_trash_calls_gio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = _file(tmp_path / "old.mp3")
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if returncode == 0:
            Path(argv[-1]).unlink()
        return subprocess.CompletedProcess(argv, returncode, "", "no trash")

    monkeypatch.setattr(library.shutil, "which", lambda name: "/usr/bin/gio")
    monkeypatch.setattr(library.subprocess, "run", fake_run)
    returncode = 1
    assert REAL_SYSTEM_TRASH(target) is False
    returncode = 0
    assert REAL_SYSTEM_TRASH(target) is True
    assert calls == [["/usr/bin/gio", "trash", "--", str(target)]] * 2
    assert not target.exists()
    monkeypatch.setattr(library.shutil, "which", lambda name: None)
    assert REAL_SYSTEM_TRASH(target) is False


def test_threads_get_their_own_connection(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    seen: list[str] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            seen.append(lib.set_position(entry.id, 5.0).id)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            lib.close()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert errors == [] and seen == [entry.id]
    assert lib.get(entry.id).position_s == 5.0


def test_module_add_entry_uses_default_library(tmp_path: Path, isolated_home: Path) -> None:
    entry = library.add_entry("tts", "t", _file(tmp_path / "a.mp3"), duration_s=1.0, engine="piper")
    assert entry.dir.parent == AppPaths.from_env().library_dir
    assert Library.open().get(entry.id) == entry


def test_migration_from_schema_1_keeps_entries(tmp_path: Path, isolated_home: Path) -> None:
    db = isolated_home / "data" / "library.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.executescript(library._MIGRATIONS[0] + "PRAGMA user_version = 1;")
    conn.execute(
        "INSERT INTO entries (id, kind, title, created_at, duration_s, engine, voice, dir,"
        " audio_file) VALUES ('e1', 'tts', 'Stary', '2026-12-01T10:00:00+00:00', 3.0, 'edge',"
        " 'v', 'e1', 'audio.mp3')"
    )
    conn.commit()
    conn.close()

    lib = Library.open()
    entry = lib.get("e1")
    assert (entry.title, entry.m4b_file, entry.render_settings) == ("Stary", None, None)
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    columns = [row[1] for row in conn.execute("PRAGMA table_info(entries)")]
    conn.close()
    assert columns[-2:] == ["m4b_file", "render_settings"]


def test_m4b_and_render_settings_round_trip(tmp_path: Path, lib: Library) -> None:
    m4b = _file(tmp_path / "in" / "x.M4B", "m4b audio")
    settings = {"engine": "edge", "voice": "", "rate_pct": -10, "m4b": True, "głos": "Żaneta"}
    entry = _add(lib, tmp_path, m4b_path=m4b, render_settings=settings)
    assert entry.m4b_file == "audio.m4b"
    assert (entry.dir / "audio.m4b").read_text() == "m4b audio"
    assert entry.render_settings == settings
    reloaded = Library.open().get(entry.id)
    assert reloaded == entry
    meta = _meta(entry)
    assert (meta["m4b_file"], meta["render_settings"]) == ("audio.m4b", settings)
    assert json.loads(_row(lib, entry.id)["render_settings"]) == settings  # type: ignore[arg-type]

    plain = _add(lib, tmp_path, "Bez")
    assert (plain.m4b_file, plain.render_settings) == (None, None)
    assert _row(lib, plain.id)["render_settings"] is None

    with pytest.raises(ValueError, match="M4B already"):
        lib.add_entry("transcript", "t", m4b, duration_s=1, engine="e", m4b_path=m4b)


def test_set_verify_writes_report(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    report = {"match_pct": 96.5, "diffs": [{"op": "changed", "script_words": ["zażółć"]}]}
    updated = lib.set_verify(entry.id, 96.5, report)
    assert updated.verify_match_pct == 96.5
    assert lib.get(entry.id).verify_match_pct == 96.5
    raw = (entry.dir / library.VERIFY_FILE_NAME).read_text(encoding="utf-8")
    assert "zażółć" in raw  # UTF-8, not \u escapes
    assert json.loads(raw) == report
    assert _meta(updated)["verify_match_pct"] == 96.5
    assert not [p for p in entry.dir.iterdir() if p.name.endswith(".tmp")]
    with pytest.raises(EntryNotFound):
        lib.set_verify("nope", 1.0, {})


def test_replace_audio_swaps_m4b_and_drops_stale_verify(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path, m4b_path=_file(tmp_path / "in" / "old.m4b", "old m4b"))
    lib.set_verify(entry.id, 90.0, {"match_pct": 90.0, "diffs": []})
    new_mp3 = _file(tmp_path / "regen" / "out.mp3", "new audio")
    new_m4b = _file(tmp_path / "regen" / "out.m4b", "new m4b")

    updated = lib.replace_audio(entry.id, new_mp3, m4b_path=new_m4b)
    assert updated.m4b_file == "audio.m4b"
    assert (entry.dir / "audio.m4b").read_text() == "new m4b"
    assert not new_m4b.exists()
    assert updated.verify_match_pct is None
    assert not (entry.dir / library.VERIFY_FILE_NAME).exists()
    trashed = sorted(p.read_text() for p in (lib.root / library.TRASH_DIR_NAME).iterdir())
    assert len(trashed) == 3 and "old m4b" in trashed and "audio" in trashed

    # Without a new M4B the stale one is dropped, not kept next to new audio.
    dropped = lib.replace_audio(entry.id, _file(tmp_path / "regen" / "2.mp3", "third"))
    assert dropped.m4b_file is None
    assert not (entry.dir / "audio.m4b").exists()
    with pytest.raises(FileNotFoundError):
        lib.replace_audio(entry.id, new_mp3, m4b_path=tmp_path / "missing.m4b")


def test_export_includes_m4b(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path, "Lekcja", m4b_path=_file(tmp_path / "in" / "a.m4b", "m4b"))
    assert [p.name for p in lib.export(entry.id, tmp_path / "out")] == ["Lekcja.mp3", "Lekcja.m4b"]


def test_position_and_opened_stay_out_of_meta(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path, source_path=Path("/home/someone/notatki/skrypt.txt"))
    meta_file = entry.dir / library.META_FILE_NAME
    before, mtime = meta_file.read_bytes(), meta_file.stat().st_mtime_ns
    meta = json.loads(before)
    assert "position_s" not in meta and "opened" not in meta
    assert meta["source_path"] == "skrypt.txt"
    assert lib.get(entry.id).source_path == "/home/someone/notatki/skrypt.txt"

    lib.set_sync_status(entry.id, "synced")
    assert lib.set_position(entry.id, 33.0).position_s == 33.0
    assert lib.mark_opened(entry.id).opened is True
    assert meta_file.read_bytes() == before
    assert meta_file.stat().st_mtime_ns == mtime
    reloaded = lib.get(entry.id)
    assert (reloaded.position_s, reloaded.opened, reloaded.sync_status) == (33.0, True, "synced")


@pytest.mark.parametrize("change", ["rename", "replace_audio", "set_verify"])
def test_content_changes_make_a_synced_entry_pending(
    change: str, tmp_path: Path, lib: Library
) -> None:
    entry = _add(lib, tmp_path)
    lib.set_sync_status(entry.id, "synced")
    if change == "rename":
        updated = lib.rename(entry.id, "Nowy")
    elif change == "replace_audio":
        # Same name, no new duration: meta.json stays equal, yet the audio changed.
        updated = lib.replace_audio(entry.id, _file(tmp_path / "r" / "n.mp3", "new"))
    else:
        updated = lib.set_verify(entry.id, 99.0, {"match_pct": 99.0, "diffs": []})
    assert (updated.sync_status, updated.sync_error) == ("pending", None)
    assert lib.get(entry.id).sync_status == "pending"


def test_content_change_keeps_other_sync_states(tmp_path: Path, lib: Library) -> None:
    entry = _add(lib, tmp_path)
    assert lib.rename(entry.id, "A").sync_status == "off"
    lib.set_sync_status(entry.id, "error", "boom")
    assert (lib.rename(entry.id, "B").sync_status, lib.get(entry.id).sync_error) == (
        "error",
        "boom",
    )


class _Ctx:
    job_id = "move"

    def __init__(self, cancel_after: int | None = None) -> None:
        self.cancel_after = cancel_after
        self.reports: list[float] = []

    @property
    def cancelled(self) -> bool:
        return self.cancel_after is not None and len(self.reports) >= self.cancel_after

    def check(self) -> None:
        from notecast.jobs import JobCancelled

        if self.cancelled:
            raise JobCancelled

    def report(self, progress: float, message: str | None = None) -> None:
        self.reports.append(progress)


def _three(lib: Library, tmp_path: Path) -> list[Entry]:
    return [_add(lib, tmp_path, title, script_path=_file(tmp_path / f"{title}.txt", title))
            for title in ("Pierwsza", "Druga", "Trzecia")]  # fmt: skip


def test_move_root_moves_every_entry(tmp_path: Path, lib: Library) -> None:
    entries = _three(lib, tmp_path)
    old_root = lib.root
    target = tmp_path / "nowe miejsce"
    ctx = _Ctx()
    assert lib.move_root(target, ctx) == 3  # type: ignore[arg-type]
    assert lib.root == target.resolve() and ctx.reports[-1] == 1.0
    assert not [p for p in old_root.iterdir() if not p.name.startswith(".")]
    config.save(dataclasses.replace(Settings(), library=LibrarySettings(dir=str(target))))
    reopened = Library.open()
    for entry in entries:
        moved = reopened.get(entry.id)
        assert (
            moved.dir == target.resolve() / entry.dir.name or moved.dir == target / entry.dir.name
        )
        assert moved.audio_path.read_text(encoding="utf-8") == "audio"
        assert _meta(moved)["title"] == entry.title
    assert lib.move_root(target) == 0  # same folder: nothing to do


def test_move_root_refuses_a_clash_and_an_entry_folder(tmp_path: Path, lib: Library) -> None:
    entries = _three(lib, tmp_path)
    target = tmp_path / "zajete"
    (target / entries[1].dir.name).mkdir(parents=True)
    with pytest.raises(ValueError, match="already has a folder"):
        lib.move_root(target)
    with pytest.raises(ValueError, match="inside the entry folder"):
        lib.move_root(entries[0].dir / "pod")
    assert all(lib.get(e.id).dir.is_dir() for e in entries)
    assert sorted(p.name for p in target.iterdir()) == [entries[1].dir.name]


def test_move_root_cancel_moves_everything_back(tmp_path: Path, lib: Library) -> None:
    entries = _three(lib, tmp_path)
    old_root = lib.root
    target = tmp_path / "nowe"
    from notecast.jobs import JobCancelled

    with pytest.raises(JobCancelled):
        lib.move_root(target, _Ctx(cancel_after=2))  # type: ignore[arg-type]
    assert lib.root == old_root
    for entry in entries:
        assert (old_root / entry.dir.name / "audio.mp3").is_file()
        assert not (target / entry.dir.name).exists()


def test_move_across_file_systems_copies_then_renames(
    tmp_path: Path, lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno
    import os

    entries = _three(lib, tmp_path)
    real_rename = os.rename

    def rename(src: object, dst: object) -> None:
        if not Path(str(src)).name.startswith(".moving-"):
            raise OSError(errno.EXDEV, "cross-device link")
        real_rename(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr(library.os, "rename", rename)
    target = tmp_path / "inny dysk"
    assert lib.move_root(target) == 3
    for entry in entries:
        assert (target / entry.dir.name / "audio.mp3").read_text(encoding="utf-8") == "audio"
        assert not entry.dir.exists()
    assert not list(target.glob(".moving-*"))
