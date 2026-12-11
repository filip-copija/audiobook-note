"""Library of rendered and transcribed audio.

Every entry is a folder under the library dir (``Settings.library.dir``, by
default ``AppPaths.library_dir``) holding its audio, side files and a
``meta.json`` that mirrors the database row, so a synced copy describes
itself. ``LOCAL_FIELDS`` (the sync state, the playback position and the
"opened" flag) are the exception: they describe this machine, not the entry,
and stay in the database only. Writing them to ``meta.json`` would change the
folder on every upload or pause and make the next upload copy it again. For
the same reason ``meta.json`` keeps only the file name of ``source_path``.

``meta.json`` therefore changes only when the entry's content changes, and
every such change turns a ``synced`` entry back into ``pending``, so the next
upload picks it up. The SQLite index (``library.db``) lives in the data dir.

``Library`` is a Repository over that index and the folders: callers never
touch SQL or entry folders directly.
"""

from __future__ import annotations

import dataclasses
import datetime
import errno
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unicodedata
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from notecast.config import Settings
from notecast.config import load as load_settings
from notecast.paths import AppPaths

if TYPE_CHECKING:
    from notecast.jobs import JobContext

EntryKind = Literal["tts", "transcript"]
SyncStatus = Literal["off", "pending", "synced", "error"]
SortKey = Literal["created", "title", "duration"]

DB_FILE_NAME = "library.db"
META_FILE_NAME = "meta.json"
TRASH_DIR_NAME = ".trash"
AUDIO_STEM = "audio"
SCRIPT_STEM = "script"
TRANSCRIPT_STEM = "transcript"
PEAKS_FILE_NAME = "peaks.json"
M4B_FILE_NAME = AUDIO_STEM + ".m4b"
VERIFY_FILE_NAME = "verify.json"
# Entry fields kept out of ``meta.json``: they describe this machine, not the entry.
LOCAL_FIELDS = frozenset({"sync_status", "sync_error", "position_s", "opened"})
_BUSY_TIMEOUT_MS = 5000
_SLUG_MAX = 40
_GIO_TIMEOUT_S = 30

logger = logging.getLogger(__name__)

# One script per schema version; ``PRAGMA user_version`` records how many ran.
_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE entries (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        title TEXT NOT NULL,
        created_at TEXT NOT NULL,
        duration_s REAL NOT NULL,
        engine TEXT NOT NULL,
        voice TEXT NOT NULL,
        dir TEXT NOT NULL,
        audio_file TEXT NOT NULL,
        peaks_file TEXT,
        line_starts TEXT NOT NULL DEFAULT '[]',
        script_file TEXT,
        source_path TEXT,
        transcript_files TEXT NOT NULL DEFAULT '[]',
        verify_match_pct REAL,
        position_s REAL NOT NULL DEFAULT 0,
        opened INTEGER NOT NULL DEFAULT 0,
        sync_status TEXT NOT NULL DEFAULT 'off',
        sync_error TEXT
    );
    CREATE INDEX entries_created_at ON entries (created_at);
    """,
    """
    ALTER TABLE entries ADD COLUMN m4b_file TEXT;
    ALTER TABLE entries ADD COLUMN render_settings TEXT;
    """,
)
SCHEMA_VERSION = len(_MIGRATIONS)


class EntryNotFound(KeyError):
    """No library entry has the given id."""


@dataclasses.dataclass(frozen=True)
class Entry:
    """One library item; stored in SQLite and mirrored in the entry's ``meta.json``.

    Attributes:
        id: Unique id; also the entry folder's name.
        kind: ``tts`` (rendered from a script) or ``transcript``.
        title: Display title.
        created_at: ISO 8601 timestamp in UTC.
        duration_s: Audio length.
        engine: Engine that produced the audio or transcript.
        voice: TTS voice, or an empty string for transcripts.
        dir: Entry folder (absolute).
        audio_file: Audio file name inside ``dir``.
        peaks_file: Waveform peaks file name inside ``dir``, if any.
        line_starts: ``(line_no, start_s)`` of every utterance, for rendered entries.
        script_file: Script file name inside ``dir``, if any.
        source_path: Where the input came from, if any.
        transcript_files: Transcript file names inside ``dir``.
        verify_match_pct: Last verification score, if verified.
        position_s: Saved playback position.
        opened: Whether the entry was opened since it was added (the "ready" badge).
        sync_status: ``off``, ``pending``, ``synced`` or ``error`` (local only).
        sync_error: Last sync error message, if any (local only).
        m4b_file: M4B copy of the audio inside ``dir`` (``audio.m4b``), if any.
        render_settings: The render settings used (engine resolved), so a
            regenerated line reuses them and hits the line cache.
    """

    id: str
    kind: EntryKind
    title: str
    created_at: str
    duration_s: float
    engine: str
    voice: str
    dir: Path
    audio_file: str
    peaks_file: str | None = None
    line_starts: tuple[tuple[int, float], ...] = ()
    script_file: str | None = None
    source_path: str | None = None
    transcript_files: tuple[str, ...] = ()
    verify_match_pct: float | None = None
    position_s: float = 0.0
    opened: bool = False
    sync_status: SyncStatus = "off"
    sync_error: str | None = None
    m4b_file: str | None = None
    render_settings: dict[str, Any] | None = None

    @property
    def audio_path(self) -> Path:
        """Absolute path of the audio file."""
        return self.dir / self.audio_file

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view of every field; ``dir`` is the folder name only.

        A copied or synced folder therefore never carries an absolute local path.
        """
        data = dataclasses.asdict(self)
        data["dir"] = self.dir.name
        data["line_starts"] = [list(pair) for pair in self.line_starts]
        data["transcript_files"] = list(self.transcript_files)
        return data

    def meta_dict(self) -> dict[str, Any]:
        """Returns what ``meta.json`` holds.

        That is ``to_dict()`` without ``LOCAL_FIELDS`` and with only the file
        name of ``source_path``, so no local path reaches a synced copy.
        """
        data = {key: value for key, value in self.to_dict().items() if key not in LOCAL_FIELDS}
        if self.source_path:
            data["source_path"] = Path(self.source_path).name
        return data


def library_root(settings: Settings | None = None, paths: AppPaths | None = None) -> Path:
    """Returns the folder that holds the entry folders.

    Args:
        settings: User settings; None loads them from ``config.toml``.
        paths: App directories; None builds them from the environment.

    Returns:
        ``settings.library.dir`` if set (``~`` expanded), else ``paths.library_dir``.
    """
    paths = paths or AppPaths.from_env()
    settings = settings or load_settings(paths)
    if settings.library.dir:
        return Path(settings.library.dir).expanduser()
    return paths.library_dir


class Library:
    """Repository over the SQLite index and the entry folders.

    Each thread gets its own SQLite connection (WAL mode), so the job worker
    and the UI thread can share one ``Library`` object.
    """

    def __init__(self, db_path: Path, root: Path) -> None:
        """Opens the library, creating or migrating the database as needed.

        Args:
            db_path: SQLite database file.
            root: Folder for the entry folders.

        Raises:
            RuntimeError: If the database was written by a newer app version.
        """
        self.db_path = db_path
        self.root = root
        self._local = threading.local()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        root.mkdir(parents=True, exist_ok=True)
        self._migrate()

    @classmethod
    def open(cls, settings: Settings | None = None, paths: AppPaths | None = None) -> Library:
        """Opens the user's library at its configured location.

        Args:
            settings: User settings; None loads them.
            paths: App directories; None builds them from the environment.

        Returns:
            The library.
        """
        paths = paths or AppPaths.from_env()
        return cls(paths.data_dir / DB_FILE_NAME, library_root(settings, paths))

    def close(self) -> None:
        """Closes the calling thread's connection, if it has one."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def __enter__(self) -> Library:
        """Returns the library itself."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Closes the calling thread's connection."""
        self.close()

    def get(self, entry_id: str) -> Entry:
        """Returns one entry.

        Raises:
            EntryNotFound: If no entry has this id.
        """
        row = self._conn().execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            raise EntryNotFound(entry_id)
        return self._entry(row)

    def entries(
        self,
        query: str = "",
        *,
        sort: SortKey = "created",
        descending: bool = True,
        kind: EntryKind | None = None,
    ) -> list[Entry]:
        """Lists entries, optionally filtered by title and kind.

        Args:
            query: Case-insensitive text the title must contain; empty matches all.
            sort: ``created``, ``title`` or ``duration``.
            descending: Newest, longest or Z-first when True.
            kind: Only entries of this kind, if given.

        Returns:
            The matching entries in the requested order.

        Raises:
            ValueError: If ``sort`` is unknown.
        """
        columns = {"created": "created_at", "title": "casefold(title)", "duration": "duration_s"}
        if sort not in columns:
            raise ValueError(f"unknown sort key {sort!r}; use one of {', '.join(columns)}")
        order = "DESC" if descending else "ASC"
        # Only whitelisted column expressions reach the SQL text; values are bound.
        sql = (
            "SELECT * FROM entries WHERE instr(casefold(title), casefold(?)) > 0"
            " AND (? IS NULL OR kind = ?)"
            f" ORDER BY {columns[sort]} {order}, rowid {order}"
        )
        rows = self._conn().execute(sql, (query, kind, kind)).fetchall()
        return [self._entry(row) for row in rows]

    def quick_check(self) -> str:
        """Runs ``PRAGMA quick_check``; returns ``"ok"`` for a healthy database."""
        rows = self._conn().execute("PRAGMA quick_check").fetchall()
        return "; ".join(str(row[0]) for row in rows)

    def add_entry(
        self,
        kind: EntryKind,
        title: str,
        audio_path: Path,
        *,
        duration_s: float,
        engine: str,
        voice: str = "",
        script_path: Path | None = None,
        source_path: Path | None = None,
        peaks_path: Path | None = None,
        line_starts: Sequence[tuple[int, float]] = (),
        transcript_files: Sequence[Path] = (),
        m4b_path: Path | None = None,
        render_settings: Mapping[str, Any] | None = None,
    ) -> Entry:
        """Copies the files into a new entry folder and records the entry.

        Files get fixed names inside the folder (``audio.<ext>``,
        ``audio.m4b``, ``script.<ext>``, ``transcript.<ext>``, ``peaks.json``);
        the inputs are left in place.

        Args:
            kind: Entry kind.
            title: Display title.
            audio_path: Audio file to store.
            duration_s: Audio length in seconds.
            engine: Engine that produced the audio (``tts``) or the transcript.
            voice: TTS voice; empty for transcripts.
            script_path: Script the audio was rendered from, if any.
            source_path: Original input location, recorded as given.
            peaks_path: Waveform peaks JSON, if any.
            line_starts: ``(line_no, start_s)`` per utterance, if any.
            transcript_files: Exported transcripts (one per extension).
            m4b_path: M4B copy of the audio (with MP4 chapters), if any.
            render_settings: Render settings used, as a JSON-friendly mapping.

        Returns:
            The stored entry.

        Raises:
            ValueError: If ``kind`` is unknown, two transcripts share an
                extension, or an M4B is given for M4B audio.
            FileNotFoundError: If an input file does not exist.
        """
        if kind not in get_args(EntryKind):
            raise ValueError(f"unknown entry kind {kind!r}")
        suffixes = [path.suffix.lower() for path in transcript_files]
        if len(set(suffixes)) != len(suffixes):
            raise ValueError("transcript files must have different extensions")
        if m4b_path is not None and AUDIO_STEM + audio_path.suffix.lower() == M4B_FILE_NAME:
            raise ValueError("the audio is an M4B already; pass no separate m4b_path")
        created = datetime.datetime.now(datetime.UTC)
        entry_id = _new_id(title, created)
        entry_dir = self.root / entry_id
        entry_dir.mkdir(parents=True)
        try:
            entry = Entry(
                id=entry_id,
                kind=kind,
                title=title,
                created_at=created.isoformat(timespec="seconds"),
                duration_s=float(duration_s),
                engine=engine,
                voice=voice,
                dir=entry_dir,
                audio_file=_copy_in(audio_path, entry_dir, AUDIO_STEM),
                peaks_file=_copy_peaks(peaks_path, entry_dir) if peaks_path else None,
                line_starts=_line_starts(line_starts),
                script_file=_copy_in(script_path, entry_dir, SCRIPT_STEM) if script_path else None,
                source_path=str(source_path) if source_path else None,
                transcript_files=tuple(
                    _copy_in(path, entry_dir, TRANSCRIPT_STEM) for path in transcript_files
                ),
                m4b_file=_copy_as(m4b_path, entry_dir, M4B_FILE_NAME) if m4b_path else None,
                render_settings=dict(render_settings) if render_settings is not None else None,
            )
            _write_meta(entry)
            values = _row_values(entry)
            columns = ", ".join(values)
            marks = ", ".join("?" * len(values))
            self._conn().execute(
                f"INSERT INTO entries ({columns}) VALUES ({marks})", tuple(values.values())
            )
        except BaseException:
            shutil.rmtree(entry_dir, ignore_errors=True)
            raise
        logger.info("library: added %s entry %s", kind, entry_id)
        return entry

    def rename(self, entry_id: str, title: str) -> Entry:
        """Changes an entry's display title (the folder keeps its name).

        Raises:
            EntryNotFound: If no entry has this id.
            ValueError: If the title is blank.
        """
        if not title.strip():
            raise ValueError("title must not be empty")
        return self._update(entry_id, title=title)

    def set_position(self, entry_id: str, position_s: float) -> Entry:
        """Stores the playback position (negative values become 0; database only).

        Raises:
            EntryNotFound: If no entry has this id.
        """
        return self._update(entry_id, position_s=max(0.0, float(position_s)))

    def mark_opened(self, entry_id: str, opened: bool = True) -> Entry:
        """Sets the ``opened`` flag, which clears the "ready" badge (database only).

        Raises:
            EntryNotFound: If no entry has this id.
        """
        return self._update(entry_id, opened=opened)

    def set_sync_status(self, entry_id: str, status: SyncStatus, error: str | None = None) -> Entry:
        """Records the upload state of an entry in the database only.

        ``meta.json`` is not rewritten (see ``LOCAL_FIELDS``), so the entry
        folder stays byte-identical and an unchanged entry uploads nothing.

        Args:
            entry_id: Entry to update.
            status: ``off``, ``pending``, ``synced`` or ``error``.
            error: The failure message; required for ``error``, cleared otherwise.

        Returns:
            The updated entry.

        Raises:
            EntryNotFound: If no entry has this id.
            ValueError: If ``status`` is unknown, or ``error`` has no message.
        """
        if status not in get_args(SyncStatus):
            raise ValueError(f"unknown sync status {status!r}")
        if status == "error" and not (error and error.strip()):
            raise ValueError("an error status needs a message")
        message = error if status == "error" else None
        cursor = self._conn().execute(
            "UPDATE entries SET sync_status = ?, sync_error = ? WHERE id = ?",
            (status, message, entry_id),
        )
        if cursor.rowcount == 0:
            raise EntryNotFound(entry_id)
        return self.get(entry_id)

    def set_verify(self, entry_id: str, match_pct: float, report: Mapping[str, Any]) -> Entry:
        """Stores a verification result: ``verify.json`` and ``verify_match_pct``.

        Args:
            entry_id: Entry that was verified.
            match_pct: The report's match score (0–100).
            report: The full report as a JSON-friendly mapping (the library
                does not depend on the STT types).

        Returns:
            The updated entry.

        Raises:
            EntryNotFound: If no entry has this id.
        """
        entry = self.get(entry_id)
        _write_json(entry.dir / VERIFY_FILE_NAME, dict(report))
        return self._update(entry_id, files_changed=True, verify_match_pct=float(match_pct))

    def remove(self, entry_id: str) -> None:
        """Deletes an entry: its folder goes to the trash and its row is dropped.

        Raises:
            EntryNotFound: If no entry has this id.
        """
        entry = self.get(entry_id)
        if entry.dir.exists():
            self._trash(entry.dir)
        self._conn().execute("DELETE FROM entries WHERE id = ?", (entry_id,))
        logger.info("library: removed entry %s", entry_id)

    def replace_audio(
        self,
        entry_id: str,
        new_file: Path,
        *,
        duration_s: float | None = None,
        peaks_path: Path | None = None,
        line_starts: Sequence[tuple[int, float]] | None = None,
        m4b_path: Path | None = None,
    ) -> Entry:
        """Swaps in a regenerated recording; the old audio goes to the trash.

        ``new_file`` and ``m4b_path`` are moved into the entry folder. The old
        M4B and the old ``verify.json`` no longer describe the audio, so they
        go to the trash too and the verification score is cleared.

        Args:
            entry_id: Entry to update.
            new_file: The new audio file.
            duration_s: New length, if it changed.
            peaks_path: New waveform peaks, if any (replaces the old file).
            line_starts: New utterance start times, if any.
            m4b_path: New M4B, if any; without it the entry keeps no M4B.

        Returns:
            The updated entry.

        Raises:
            EntryNotFound: If no entry has this id.
            FileNotFoundError: If ``new_file`` does not exist.
        """
        entry = self.get(entry_id)
        for path in (new_file, m4b_path):
            if path is not None and not path.is_file():
                raise FileNotFoundError(path)
        stale = [entry.audio_path, entry.dir / VERIFY_FILE_NAME]
        if entry.m4b_file:
            stale.append(entry.dir / entry.m4b_file)
        for path in stale:
            if path.exists():
                self._trash(path)
        audio_file = AUDIO_STEM + new_file.suffix.lower()
        shutil.move(new_file, entry.dir / audio_file)
        m4b_file = None
        if m4b_path is not None:
            m4b_file = M4B_FILE_NAME
            shutil.move(m4b_path, entry.dir / m4b_file)
        changes: dict[str, Any] = {
            "audio_file": audio_file,
            "m4b_file": m4b_file,
            "verify_match_pct": None,
        }
        if duration_s is not None:
            changes["duration_s"] = float(duration_s)
        if peaks_path is not None:
            changes["peaks_file"] = _copy_peaks(peaks_path, entry.dir)
        if line_starts is not None:
            changes["line_starts"] = _line_starts(line_starts)
        logger.info("library: replaced audio of entry %s", entry_id)
        return self._update(entry_id, files_changed=True, **changes)

    def export(self, entry_id: str, dest_dir: Path) -> list[Path]:
        """Copies an entry's audio, M4B, transcripts and script out of the library.

        Files are named after the title (the script as ``<title>.script.<ext>``);
        an existing file is never overwritten, a `` (2)`` suffix is added instead.

        Args:
            entry_id: Entry to export.
            dest_dir: Target folder; created if missing.

        Returns:
            The written files.

        Raises:
            EntryNotFound: If no entry has this id.
        """
        entry = self.get(entry_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        stem = _safe_file_stem(entry.title)
        files = (entry.audio_file, *([entry.m4b_file] if entry.m4b_file else []))
        names = [(name, Path(name).suffix) for name in (*files, *entry.transcript_files)]
        if entry.script_file:
            names.append((entry.script_file, f".{SCRIPT_STEM}{Path(entry.script_file).suffix}"))
        written = []
        for name, suffix in names:
            target = _free_path(dest_dir / f"{stem}{suffix}")
            shutil.copy2(entry.dir / name, target)
            written.append(target)
        return written

    def show_in_folder(self, entry_id: str) -> None:
        """Opens the entry folder in the system file manager.

        Raises:
            EntryNotFound: If no entry has this id.
            OSError: If no file manager can be started.
        """
        folder = self.get(entry_id).dir
        if sys.platform == "win32":
            os.startfile(folder)  # type: ignore[attr-defined,unused-ignore]
            return
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        # Popen, not run: the file manager may keep running after we return.
        subprocess.Popen(
            [opener, str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    def check_move(self, new_root: Path) -> Path:
        """Checks that the entry folders can move to ``new_root``; returns it resolved.

        Raises:
            ValueError: If ``new_root`` is a file, lies inside an entry folder,
                or already holds a folder with an entry's name.
        """
        target = new_root.expanduser().resolve()
        if target == self.root.resolve():
            return target
        if target.exists() and not target.is_dir():
            raise ValueError(f"{target} is not a folder")
        for entry in self.entries():
            if target.is_relative_to(entry.dir.resolve()):
                raise ValueError(f"{target} is inside the entry folder {entry.dir.name}")
            if (target / entry.dir.name).exists():
                raise ValueError(f"{target} already has a folder named {entry.dir.name}")
        return target

    def move_root(self, new_root: Path, ctx: JobContext | None = None) -> int:
        """Moves every entry folder to ``new_root``, which becomes the library folder.

        Entries store their folder name only, so changing the library folder
        without moving them would orphan them. Folders move one at a time; a
        cancel or failure moves the ones already moved back, so every entry is
        always in exactly one place and the library stays where it was. The
        caller saves the new ``library.dir`` setting afterwards.

        Args:
            new_root: The new library folder; created if missing.
            ctx: Job context for progress and cancellation, if run as a job.

        Returns:
            The number of entry folders moved.

        Raises:
            ValueError: See ``check_move``.
            JobCancelled: If cancelled (everything moved back).
            OSError: If a folder cannot be moved (everything moved back).
        """
        target = self.check_move(new_root)
        if target == self.root.resolve():
            return 0
        entries = self.entries()
        target.mkdir(parents=True, exist_ok=True)
        moved: list[str] = []
        try:
            for number, entry in enumerate(entries, start=1):
                if ctx is not None:
                    ctx.check()
                if entry.dir.exists():
                    _move_dir(entry.dir, target / entry.dir.name)
                    moved.append(entry.dir.name)
                if ctx is not None:
                    ctx.report(number / len(entries), entry.title)
        except BaseException:
            for name in reversed(moved):
                _move_dir(target / name, self.root / name)
            logger.warning("library: move to %s stopped, %d folders moved back", target, len(moved))
            raise
        logger.info("library: moved %d entry folders from %s to %s", len(moved), self.root, target)
        self.root = target
        return len(moved)

    def _conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            # Autocommit: each statement is its own transaction; migrations open explicit ones.
            conn = sqlite3.connect(self.db_path, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.create_function("casefold", 1, _casefold, deterministic=True)
            self._local.conn = conn
        return conn

    def _migrate(self) -> None:
        conn = self._conn()
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.db_path} has schema {version}, newer than this app ({SCHEMA_VERSION})"
            )
        for number, script in enumerate(_MIGRATIONS[version:], start=version + 1):
            # One transaction per step, so a failed step leaves the previous version intact.
            conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")
            logger.info("library: migrated %s to schema %d", self.db_path, number)

    def _update(self, entry_id: str, *, files_changed: bool = False, **changes: Any) -> Entry:
        """Applies field changes; rewrites ``meta.json`` only when its content changes.

        A content change (``meta.json`` or, per ``files_changed``, another file
        in the folder) makes a ``synced`` entry ``pending``, so the next upload
        copies it again.
        """
        old = self.get(entry_id)
        entry = dataclasses.replace(old, **changes)
        meta_changed = entry.meta_dict() != old.meta_dict()
        if (meta_changed or files_changed) and entry.sync_status == "synced":
            entry = dataclasses.replace(entry, sync_status="pending", sync_error=None)
        values = _row_values(entry)
        assignments = ", ".join(f"{column} = ?" for column in values)
        self._conn().execute(
            f"UPDATE entries SET {assignments} WHERE id = ?", (*values.values(), entry_id)
        )
        if meta_changed:
            _write_meta(entry)
        return entry

    def _trash(self, path: Path) -> None:
        if _system_trash(path):
            return
        trash_dir = self.root / TRASH_DIR_NAME
        trash_dir.mkdir(exist_ok=True)
        target = _free_path(trash_dir / f"{path.parent.name}-{path.name}")
        shutil.move(path, target)
        logger.info("library: moved %s to %s", path, target)

    def _entry(self, row: sqlite3.Row) -> Entry:
        return Entry(
            id=row["id"],
            kind=row["kind"],
            title=row["title"],
            created_at=row["created_at"],
            duration_s=row["duration_s"],
            engine=row["engine"],
            voice=row["voice"],
            dir=self.root / row["dir"],
            audio_file=row["audio_file"],
            peaks_file=row["peaks_file"],
            line_starts=_line_starts(json.loads(row["line_starts"])),
            script_file=row["script_file"],
            source_path=row["source_path"],
            transcript_files=tuple(json.loads(row["transcript_files"])),
            verify_match_pct=row["verify_match_pct"],
            position_s=row["position_s"],
            opened=bool(row["opened"]),
            sync_status=row["sync_status"],
            sync_error=row["sync_error"],
            m4b_file=row["m4b_file"],
            render_settings=_json_or_none(row["render_settings"]),
        )


def add_entry(
    kind: EntryKind,
    title: str,
    audio_path: Path,
    *,
    duration_s: float,
    engine: str,
    voice: str = "",
    script_path: Path | None = None,
    source_path: Path | None = None,
    peaks_path: Path | None = None,
    line_starts: Sequence[tuple[int, float]] = (),
    transcript_files: Sequence[Path] = (),
    m4b_path: Path | None = None,
    render_settings: Mapping[str, Any] | None = None,
) -> Entry:
    """Adds an entry to the user's library; see ``Library.add_entry``."""
    with Library.open() as library:
        return library.add_entry(
            kind,
            title,
            audio_path,
            duration_s=duration_s,
            engine=engine,
            voice=voice,
            script_path=script_path,
            source_path=source_path,
            peaks_path=peaks_path,
            line_starts=line_starts,
            transcript_files=transcript_files,
            m4b_path=m4b_path,
            render_settings=render_settings,
        )


def _row_values(entry: Entry) -> dict[str, Any]:
    data = entry.to_dict()
    data["line_starts"] = json.dumps(data["line_starts"])
    data["transcript_files"] = json.dumps(data["transcript_files"], ensure_ascii=False)
    data["opened"] = int(entry.opened)
    if entry.render_settings is not None:
        data["render_settings"] = json.dumps(entry.render_settings, ensure_ascii=False)
    return data


def _json_or_none(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def _line_starts(pairs: Sequence[Sequence[float]]) -> tuple[tuple[int, float], ...]:
    return tuple((int(line_no), float(start_s)) for line_no, start_s in pairs)


def _write_meta(entry: Entry) -> None:
    _write_json(entry.dir / META_FILE_NAME, entry.meta_dict())


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    # Temp file + rename, so a synced or crashed copy never holds half a file.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _copy_in(source: Path, entry_dir: Path, stem: str) -> str:
    return _copy_as(source, entry_dir, stem + source.suffix.lower())


def _copy_as(source: Path, entry_dir: Path, name: str) -> str:
    shutil.copy2(source, entry_dir / name)
    return name


def _copy_peaks(source: Path, entry_dir: Path) -> str:
    shutil.copy2(source, entry_dir / PEAKS_FILE_NAME)
    return PEAKS_FILE_NAME


def _move_dir(source: Path, target: Path) -> None:
    """Moves a folder; across file systems it is copied under a temp name first.

    The rename at the end means ``target`` appears only when complete, so a
    failed copy never leaves half a folder under the entry's name.
    """
    try:
        os.rename(source, target)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    partial = target.with_name(f".moving-{target.name}")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        shutil.copytree(source, partial, symlinks=True)
        os.rename(partial, target)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    shutil.rmtree(source)


def _system_trash(path: Path) -> bool:
    """Moves ``path`` to the desktop trash with ``gio trash``; False if that fails."""
    gio = shutil.which("gio")
    if gio is None:
        return False
    try:
        result = subprocess.run(
            [gio, "trash", "--", str(path)],
            capture_output=True,
            text=True,
            timeout=_GIO_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("library: gio trash failed for %s: %s", path, exc)
        return False
    if result.returncode != 0 or path.exists():
        logger.warning("library: gio trash failed for %s: %s", path, result.stderr.strip())
        return False
    return True


def _new_id(title: str, created: datetime.datetime) -> str:
    slug = _slug(title)[:_SLUG_MAX].strip("-") or "nagranie"
    return f"{created:%Y%m%d-%H%M%S}-{slug}-{uuid.uuid4().hex[:6]}"


def _slug(text: str) -> str:
    # NFKD drops most accents; "ł" has no decomposition, so map it first.
    folded = unicodedata.normalize("NFKD", text.replace("ł", "l").replace("Ł", "L"))
    ascii_text = folded.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")


def _safe_file_stem(title: str) -> str:
    # Keep Polish letters (file managers show them fine); drop only path-hostile characters.
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", title).strip(" .")
    return stem or "nagranie"


def _free_path(path: Path) -> Path:
    candidate, number = path, 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem} ({number}){path.suffix}")
        number += 1
    return candidate


def _casefold(value: object) -> str:
    return "" if value is None else str(value).casefold()
