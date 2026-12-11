"""The js_api object the web page calls (Facade over flows, jobs and the library).

pywebview exposes every public method of ``Api`` to JavaScript as
``window.pywebview.api.<name>`` and runs each call on a new thread. So:

* the facade holds no business logic: it parses, submits ``flows`` jobs and
  turns results into JSON-ready dicts shaped for ``app.js``;
* state lives in private attributes only (pywebview walks public ones);
* SQLite connections are per thread: every call closes its own connection at
  the end, and jobs open their own library;
* script problems are data (``{"problems": [...]}``), never exceptions; any
  unexpected error is logged and returned as ``{"error": {"kind": "unexpected", "log": …}}``.

This module imports neither ``webview`` nor ``gi``, so it is tested without a window.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar, cast

from notecast import __version__, flows
from notecast.config import Settings
from notecast.jobs import JobManager, JobStatus
from notecast.library import Entry, EntryNotFound, Library
from notecast.log import LOG_FILE_NAME
from notecast.media_server import MediaServer
from notecast.paths import AppPaths
from notecast.script_parser import (
    Chapter,
    Pause,
    Script,
    ScriptError,
    ScriptIssue,
    Utterance,
    parse_file,
)
from notecast.tts import edge, pipeline
from notecast.tts.base import TTSEngine

PASTED_DIR = "pasted"
JOB_KIND = "read"
_LAMP_TTL_S = 60.0
_PASTED_FALLBACK = "wklejony-skrypt"
_TITLE_RE = re.compile(r"^\s*#\s*TYTUL\s*:(.*)$", re.MULTILINE)
_EDGE_VOICE_RE = re.compile(r"^[a-z]{2}-[A-Z]{2}-(\w+?)(?:Multilingual)?Neural$")
_ENGINE_NAMES = {"edge": "Edge", "piper": "Piper", "whisper": "Whisper"}
_SYNC = {"synced": "ok", "pending": "pending", "error": "error", "off": "off"}

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])


def _guarded(method: _F) -> _F:
    """Turns an unexpected exception into an error dict and closes the thread's DB connection."""

    @functools.wraps(method)
    def wrapper(self: Api, *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except Exception:
            logger.exception("js_api %s failed", method.__name__)
            return {
                "error": {"kind": "unexpected", "log": str(self._paths.log_dir / LOG_FILE_NAME)}
            }
        finally:
            self._library.close()

    return cast(_F, wrapper)


@dataclasses.dataclass
class _JobMeta:
    name: str
    ext: str
    path: Path
    lines_total: int
    started: float | None = None
    dismissed: bool = False


@dataclasses.dataclass
class _Problem:
    id: str
    path: Path
    issues: tuple[ScriptIssue, ...]
    source: list[str]


def open_with_system(path: Path) -> None:
    """Opens a file in its default application (the user's text editor for scripts)."""
    if sys.platform == "win32":
        os.startfile(path)  # type: ignore[attr-defined,unused-ignore]
        return
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    # Popen, not run: the editor keeps running after we return.
    subprocess.Popen(
        [opener, str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def entry_resolver(library: Library) -> Callable[[str], Entry]:
    """Returns a media-server resolver that looks entries up and closes the thread's connection."""

    def resolve(entry_id: str) -> Entry:
        try:
            return library.get(entry_id)
        finally:
            library.close()

    return resolve


class Api:
    """js_api Facade for the main window."""

    def __init__(
        self,
        *,
        jobs: JobManager,
        paths: AppPaths,
        settings: Settings,
        media: MediaServer | None = None,
        reachable: Callable[[], bool] | None = None,
        tts_engine: TTSEngine | None = None,
        choose_file: Callable[[], str | None] | None = None,
        opener: Callable[[Path], None] = open_with_system,
        window_mode: str = "framed",
        start_file: Path | None = None,
    ) -> None:
        """Wires the facade to the app's services (all injectable for tests).

        Args:
            jobs: The app's job manager.
            paths: App directories.
            settings: User settings.
            media: Media server for audio and peaks URLs; None gives no URLs.
            reachable: Online probe for edge-tts; None uses ``edge.reachable``.
            tts_engine: Engine override for every render (tests).
            choose_file: Native "open file" dialog; returns a path or None.
            opener: Opens a script in the user's editor.
            window_mode: ``transparent`` or ``framed``, reported to the page.
            start_file: Script given on the command line, handed out once.
        """
        self._jobs = jobs
        self._paths = paths
        self._settings = settings
        self._media = media
        self._reachable = reachable or (lambda: edge.reachable())
        self._tts_engine = tts_engine
        self._choose_file = choose_file
        self._opener = opener
        self._window_mode = window_mode
        self._start_file = start_file
        self._library = Library.open(settings, paths)
        self._lock = threading.Lock()
        self._job_meta: dict[str, _JobMeta] = {}
        self._problems: dict[str, _Problem] = {}
        self._problem_seq = 0
        self._known_scripts: set[Path] = set()
        self._lamp: tuple[float, dict[str, Any]] | None = None

    # ------------------------------------------------------------------ app

    @_guarded
    def app_state(self) -> dict[str, Any]:
        """Returns version, window mode, library folder, lamp, active jobs and the start file."""
        with self._lock:
            start, self._start_file = self._start_file, None
        return {
            "version": __version__,
            "window_mode": self._window_mode,
            "library_dir": str(self._library.root),
            "lamp": self._lamp_state(),
            "jobs_active": sum(1 for item in self._job_items() if item["status"] != "failed"),
            "start_file": str(start) if start else None,
        }

    @_guarded
    def lamp(self, refresh: bool = False) -> dict[str, Any]:
        """Returns ``{online, engine}``: edge-tts reachable, and the engine a new render uses."""
        return self._lamp_state(refresh)

    # ------------------------------------------------------------------ list

    @_guarded
    def list_items(self) -> list[dict[str, Any]]:
        """Returns jobs (running, queued, failed), script problems, then entries (newest first)."""
        with self._lock:
            problems = [_problem_item(p) for p in reversed(self._problems.values())]
        entries = [_entry_item(entry) for entry in self._library.entries()]
        return self._job_items() + problems + entries

    @_guarded
    def dismiss_item(self, item_id: str) -> dict[str, Any]:
        """Removes a problem item or a failed job from the list."""
        with self._lock:
            self._problems.pop(item_id, None)
            if meta := self._job_meta.get(item_id):
                meta.dismissed = True
        return {"ok": True}

    # ------------------------------------------------------------------ loading

    @_guarded
    def load_script(self, path: str) -> dict[str, Any]:
        """Parses a script once; returns a preview, or a problem item that joins the list."""
        return self._load(Path(path))

    @_guarded
    def load_text(self, text: str) -> dict[str, Any]:
        """Saves pasted text as ``<cache>/pasted/<title>.txt`` and loads it like a file."""
        folder = self._paths.cache_dir / PASTED_DIR
        folder.mkdir(parents=True, exist_ok=True)
        match = _TITLE_RE.search(text)
        stem = _slug(match.group(1)) if match else ""
        target = _free_path(folder / f"{stem or _PASTED_FALLBACK}.txt")
        # Stored exactly as pasted: the words reach the engine unchanged.
        target.write_text(text, encoding="utf-8", newline="")
        return self._load(target)

    @_guarded
    def open_script_dialog(self) -> dict[str, Any]:
        """Shows the native file dialog; returns like ``load_script``, or ``{cancelled}``."""
        chosen = self._choose_file() if self._choose_file else None
        if not chosen:
            return {"cancelled": True}
        return self._load(Path(chosen))

    @_guarded
    def reload_script(self, item_id: str) -> dict[str, Any]:
        """Parses a problem item's file again; a fixed one gives a preview and leaves the list."""
        with self._lock:
            problem = self._problems.get(item_id)
        if problem is None:
            return {"error": {"kind": "not_found"}}
        return self._load(problem.path, replace=item_id)

    @_guarded
    def open_in_editor(self, path: str) -> dict[str, Any]:
        """Opens a script the user loaded in their editor (other paths are refused)."""
        target = Path(path).resolve()
        with self._lock:
            known = target in self._known_scripts
        if not known or not target.is_file():
            return {"error": {"kind": "not_found"}}
        self._opener(target)
        return {"ok": True}

    # ------------------------------------------------------------------ jobs

    @_guarded
    def generate(self, path: str) -> dict[str, Any]:
        """Validates the script again and submits the render as one job.

        Returns:
            ``{"job_id", "item"}``, or the problem item if the file changed and broke.
        """
        source = Path(path)
        loaded = self._load(source)
        if loaded.get("kind") != "preview":
            return loaded
        meta = _JobMeta(loaded["name"], loaded["ext"], source.resolve(), loaded["lines_total"])

        def run(ctx: Any) -> flows.ReadOutcome:
            meta.started = time.monotonic()
            # Resolved inside the job: the lamp and the render agree, and the UI never waits.
            engine = self._settings.tts.engine
            if engine == pipeline.AUTO_ENGINE:
                online = self._reachable()
                engine = pipeline.ONLINE_ENGINE if online else pipeline.OFFLINE_ENGINE
                self._lamp = (time.monotonic(), {"online": online, "engine": engine})
            render_settings = pipeline.render_settings(self._settings.tts, engine=engine)
            return flows.read_to_library(
                meta.path,
                render_settings,
                self._settings,
                ctx,
                tts_engine=self._tts_engine,
                paths=self._paths,
            )

        job_id = self._jobs.submit(JOB_KIND, run)
        with self._lock:
            self._job_meta[job_id] = meta
        return {"job_id": job_id, "item": self._job_item(job_id, meta)}

    @_guarded
    def get_job(self, job_id: str) -> dict[str, Any]:
        """Returns the job's list item, with ``entry_id`` once done; unknown ids: ``not_found``."""
        with self._lock:
            meta = self._job_meta.get(job_id)
        if meta is None:
            return {"error": {"kind": "not_found"}}
        return self._job_item(job_id, meta)

    @_guarded
    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Asks a queued or running job to stop; it stops within one line or ffmpeg step."""
        try:
            return {"ok": self._jobs.cancel(job_id)}
        except KeyError:
            return {"error": {"kind": "not_found"}}

    # ------------------------------------------------------------------ entries

    @_guarded
    def get_entry(self, entry_id: str) -> dict[str, Any]:
        """Returns what the player needs: media URLs, chapters, text with start times, position."""
        try:
            entry = self._library.get(entry_id)
        except EntryNotFound:
            return {"error": {"kind": "not_found"}}
        item = _entry_item(entry)
        script = _entry_script(entry)
        item["chapters"] = _chapter_times(script, entry) if script else []
        item["text"] = _text_items(script, entry) if script else None
        item["audio_url"] = self._url(entry, entry.audio_file)
        item["peaks_url"] = self._url(entry, entry.peaks_file)
        return item

    @_guarded
    def set_position(self, entry_id: str, position_s: float) -> dict[str, Any]:
        """Stores the playback position."""
        try:
            entry = self._library.set_position(entry_id, float(position_s))
        except EntryNotFound:
            return {"error": {"kind": "not_found"}}
        return {"ok": True, "position_s": entry.position_s}

    @_guarded
    def mark_opened(self, entry_id: str) -> dict[str, Any]:
        """Clears the "Gotowe" badge of an entry."""
        try:
            self._library.mark_opened(entry_id)
        except EntryNotFound:
            return {"error": {"kind": "not_found"}}
        return {"ok": True}

    # ------------------------------------------------------------------ helpers

    def _load(self, path: Path, replace: str | None = None) -> dict[str, Any]:
        resolved = path.expanduser().resolve()
        try:
            script = parse_file(resolved)
        except ScriptError as exc:
            return self._add_problem(resolved, exc.issues, replace)
        except OSError as exc:
            return {"error": {"kind": "unreadable", "name": path.name, "detail": exc.strerror}}
        with self._lock:
            self._known_scripts.add(resolved)
            if replace:
                self._problems.pop(replace, None)
        return {
            "kind": "preview",
            "path": str(resolved),
            "name": resolved.stem,
            "ext": resolved.suffix.lstrip("."),
            "title": script.title,
            "words": script.word_count,
            "eta_s": round(script.eta_seconds()),
            "lines_total": len(script.utterances),
            "chapters": [chapter.title for chapter in script.chapters],
        }

    def _add_problem(
        self, path: Path, issues: tuple[ScriptIssue, ...], replace: str | None
    ) -> dict[str, Any]:
        source = path.read_bytes().decode("utf-8-sig", errors="replace").splitlines()
        with self._lock:
            self._known_scripts.add(path)
            if replace is None:
                # The same file loaded again replaces its old problem item.
                replace = next((p.id for p in self._problems.values() if p.path == path), None)
            if replace is None:
                self._problem_seq += 1
                replace = f"problem-{self._problem_seq}"
            problem = _Problem(replace, path, issues, source)
            self._problems[replace] = problem
        return _problem_item(problem)

    def _job_items(self) -> list[dict[str, Any]]:
        with self._lock:
            metas = list(self._job_meta.items())
        items = []
        for job_id, meta in metas:
            item = self._job_item(job_id, meta)
            if item["status"] in ("queued", "running") or (
                item["status"] == "failed" and not meta.dismissed
            ):
                items.append(item)
        # Running first, then queued in submission order, failed last.
        order = {"running": 0, "queued": 1, "failed": 2}
        return sorted(items, key=lambda item: order[item["status"]])

    def _job_item(self, job_id: str, meta: _JobMeta) -> dict[str, Any]:
        job = self._jobs.get(job_id)
        data = job.data
        lines_total = int(data.get("lines", meta.lines_total))
        line = int(data.get("line", 0))
        done_lines = lines_total if data.get("phase") else max(line - 1, 0)
        eta_s = None
        if job.status is JobStatus.RUNNING and meta.started is not None and done_lines:
            elapsed = time.monotonic() - meta.started
            eta_s = round(elapsed / done_lines * (lines_total - done_lines))
        item: dict[str, Any] = {
            "id": job_id,
            "kind": "job",
            "name": meta.name,
            "ext": meta.ext,
            "path": str(meta.path),
            "status": job.status.value,
            "progress": round(job.progress * 100, 1),
            "line": line,
            "lines_done": done_lines,
            "lines_total": lines_total,
            "cached": int(data.get("cached", 0)),
            "phase": data.get("phase"),
            "eta_s": eta_s,
        }
        if job.status is JobStatus.DONE and isinstance(job.result, flows.ReadOutcome):
            item["entry_id"] = job.result.entry.id
        if job.status is JobStatus.FAILED:
            item["error"] = job.error
        return item

    def _lamp_state(self, refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        cached = self._lamp
        if cached is None or refresh or now - cached[0] > _LAMP_TTL_S:
            online = self._reachable()
            engine = self._settings.tts.engine
            if engine == pipeline.AUTO_ENGINE:
                engine = pipeline.ONLINE_ENGINE if online else pipeline.OFFLINE_ENGINE
            cached = (now, {"online": online, "engine": engine})
            self._lamp = cached
        return dict(cached[1])

    def _url(self, entry: Entry, name: str | None) -> str | None:
        if self._media is None or not name:
            return None
        return self._media.url_for(entry.id, name)


def _problem_item(problem: _Problem) -> dict[str, Any]:
    return {
        "id": problem.id,
        "kind": "problem",
        "name": problem.path.stem,
        "ext": problem.path.suffix.lstrip("."),
        "path": str(problem.path),
        "problems": [
            {"line": issue.line_no, "code": issue.code, "params": dict(issue.params)}
            for issue in problem.issues
        ],
        "source": problem.source,
    }


def _entry_item(entry: Entry) -> dict[str, Any]:
    name = Path(entry.source_path).stem if entry.source_path else entry.title
    return {
        "id": entry.id,
        "kind": "stt" if entry.kind == "transcript" else "tts",
        "name": name,
        "title": entry.title,
        "ext": Path(entry.audio_file).suffix.lstrip("."),
        "fresh": not entry.opened,
        "duration_s": entry.duration_s,
        "engine": _ENGINE_NAMES.get(entry.engine, entry.engine),
        "voice": _voice_names(entry.voice),
        "position_s": entry.position_s,
        "sync": _SYNC.get(entry.sync_status, "off"),
        "match_pct": entry.verify_match_pct,
        "chapter_count": _chapter_count(entry),
        "has_script": bool(entry.script_file),
    }


def _voice_names(voice: str) -> str:
    names = []
    for voice_id in filter(None, (part.strip() for part in voice.split(","))):
        if match := _EDGE_VOICE_RE.match(voice_id):
            names.append(match.group(1))
        else:
            # Piper ids look like pl_PL-gosia-medium.
            parts = voice_id.split("-")
            names.append(parts[1] if len(parts) == 3 else voice_id)
    return ", ".join(names)


@functools.lru_cache(maxsize=512)
def _script_cached(path: Path, mtime_ns: int) -> Script | None:
    try:
        return parse_file(path)
    except (ScriptError, OSError):
        return None


def _entry_script(entry: Entry) -> Script | None:
    if not entry.script_file:
        return None
    path = entry.dir / entry.script_file
    try:
        return _script_cached(path, path.stat().st_mtime_ns)
    except OSError:
        return None


def _chapter_count(entry: Entry) -> int:
    script = _entry_script(entry)
    return len(script.chapters) if script else 0


def _starts(script: Script, entry: Entry) -> dict[int, float]:
    """Start time of every chapter, pause and utterance line, from the stored utterance starts.

    The render puts a chapter mark exactly where the next utterance starts,
    minus any ``[PAUZA]`` between them, so the times are exact.
    """
    utterance_start = {line: start for line, start in entry.line_starts}
    starts: dict[int, float] = {}
    upcoming = entry.duration_s
    for item in reversed(script.items):
        if isinstance(item, Utterance):
            upcoming = utterance_start.get(item.line_no, upcoming)
            starts[item.line_no] = upcoming
        elif isinstance(item, Pause):
            upcoming = max(upcoming - item.seconds, 0.0)
            starts[item.line_no] = upcoming
        else:
            starts[item.line_no] = upcoming
    return starts


def _chapter_times(script: Script, entry: Entry) -> list[dict[str, Any]]:
    starts = _starts(script, entry)
    return [
        {"title": chapter.title, "start_s": round(starts[chapter.line_no], 3)}
        for chapter in script.chapters
    ]


def _text_items(script: Script, entry: Entry) -> list[dict[str, Any]]:
    starts = _starts(script, entry)
    items: list[dict[str, Any]] = [{"type": "title", "text": script.title}]
    for item in script.items:
        start = round(starts[item.line_no], 3)
        if isinstance(item, Utterance):
            items.append(
                {"type": "utterance", "line_no": item.line_no, "start_s": start, "text": item.text}
            )
        elif isinstance(item, Chapter):
            items.append(
                {"type": "chapter", "line_no": item.line_no, "start_s": start, "title": item.title}
            )
        else:
            items.append(
                {
                    "type": "pause",
                    "line_no": item.line_no,
                    "start_s": start,
                    "seconds": item.seconds,
                }
            )
    return items


def _slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text.replace("ł", "l").replace("Ł", "L"))
    ascii_text = ascii_text.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:60].strip("-")


def _free_path(path: Path) -> Path:
    candidate, counter = path, 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}-{counter}{path.suffix}")
        counter += 1
    return candidate
