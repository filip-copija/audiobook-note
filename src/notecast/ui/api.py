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

Window-side work (dialogs, showing and hiding windows, relaying the mini
radio's commands to the main page, notifications) goes through ``UiHooks``,
which ``ui/app.py`` fills in (it is the Mediator between the two windows).

This module imports neither ``webview`` nor ``gi``, so it is tested without a window.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, TypeVar, cast

from notecast import __version__, audio, autostart, config, doctor, flows, sync
from notecast.config import Settings
from notecast.jobs import JobContext, JobManager, JobStatus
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
from notecast.stt import export as stt_export
from notecast.stt.base import STTEngine, VerifyReport, WordDiff
from notecast.tts import edge, pipeline, voices
from notecast.tts.base import TTSEngine
from notecast.tts.cache import LineCache

PASTED_DIR = "pasted"
SAMPLES_DIR = "samples"
JOB_KIND = "read"
# Whisper models offered in the UI, with their download size in MB (for the label).
WHISPER_MODELS: dict[str, int] = {
    "small": 466,
    "medium": 1530,
    "large-v3": 3090,
    "large-v3-turbo": 1620,
}
LANGUAGES = ("pl", "en", "auto")
DEVICES = ("auto", "cuda", "cpu")
TTS_ENGINES = ("auto", "edge", "piper")
RATE_RANGE = (-50, 100)
PAUSE_RANGE = (0.0, 10.0)
PLAYER_COMMANDS = ("toggle", "seek", "expand", "close", "quit")
_CONTEXT_WORDS = 3
_SRT_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{3})\s*-->")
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
    kind: str = JOB_KIND
    entry_id: str | None = None
    duration_s: float | None = None
    segments: list[dict[str, Any]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class UiHooks:
    """What the facade asks of the windows; ``ui/app.py`` provides it (Mediator).

    Every hook is optional, so the facade runs without a window in tests.

    Attributes:
        choose_folder: Native folder dialog; returns a path or None.
        choose_media: Native "open audio or video" dialog; returns a path or None.
        choose_save: Native "save as" dialog for a suggested file name.
        window: Shows or hides windows: ``mini``, ``expand``, ``hide_mini``, ``quit``.
        relay: Passes a mini radio command (``{"cmd", "value"}``) to the main page.
        notify: Reports an event (``render_done`` with ``{"name", "entry_id", "duration_s"}``).
        settings_changed: Called with the new settings after they are saved.
    """

    choose_folder: Callable[[], str | None] | None = None
    choose_media: Callable[[], str | None] | None = None
    choose_save: Callable[[str], str | None] | None = None
    window: Callable[[str], None] | None = None
    relay: Callable[[dict[str, Any]], None] | None = None
    notify: Callable[[str, dict[str, Any]], None] | None = None
    settings_changed: Callable[[Settings], None] | None = None


class _Collecting(JobContext):
    """Passes reports through and keeps every transcript segment (Decorator).

    ``Job.data`` keeps only the latest segment, and the page polls slower
    than Whisper may finish short segments, so the facade keeps them all.
    """

    def __init__(self, parent: JobContext, segments: list[dict[str, Any]]) -> None:
        # No super().__init__: this wraps the job's own context.
        self._parent = parent
        self._segments = segments

    @property
    def job_id(self) -> str:
        """Id of the wrapped job."""
        return self._parent.job_id

    @property
    def cancelled(self) -> bool:
        """Whether the wrapped job was asked to cancel."""
        return self._parent.cancelled

    def check(self) -> None:
        """Raises ``JobCancelled`` if the wrapped job was asked to cancel."""
        self._parent.check()

    def report(
        self, progress: float, message: str | None = None, *, data: dict[str, Any] | None = None
    ) -> None:
        """Reports to the job and keeps a reported segment."""
        if data and isinstance(data.get("segment"), dict):
            self._segments.append(dict(data["segment"]))
        self._parent.report(progress, message, data=data)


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
        stt: STTEngine | None = None,
        choose_file: Callable[[], str | None] | None = None,
        opener: Callable[[Path], None] = open_with_system,
        window_mode: str = "framed",
        start_file: Path | None = None,
        hooks: UiHooks | None = None,
        checks: Callable[[AppPaths], list[doctor.Check]] = doctor.run_checks,
        remotes: Callable[[], list[str]] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        """Wires the facade to the app's services (all injectable for tests).

        Args:
            jobs: The app's job manager.
            paths: App directories.
            settings: User settings.
            media: Media server for audio, peaks and sample URLs; None gives no URLs.
            reachable: Online probe for edge-tts; None uses ``edge.reachable``.
            tts_engine: Engine override for every render and sample (tests).
            stt: Speech-to-text override for transcription and verification (tests).
            choose_file: Native "open file" dialog; returns a path or None.
            opener: Opens a file or folder in its default application.
            window_mode: ``transparent`` or ``framed``, reported to the page.
            start_file: Script given on the command line, handed out once.
            hooks: Window-side callbacks; None means no window (tests).
            checks: Runs the health checks (``doctor.run_checks``).
            remotes: Lists the rclone remotes; None uses ``sync.list_remotes``.
            environ: Environment for the autostart folder; None uses ``os.environ``.
        """
        self._jobs = jobs
        self._paths = paths
        self._settings = settings
        self._media = media
        self._reachable = reachable or (lambda: edge.reachable())
        self._tts_engine = tts_engine
        self._stt = stt
        self._choose_file = choose_file
        self._opener = opener
        self._window_mode = window_mode
        self._start_file = start_file
        self._hooks = hooks or UiHooks()
        self._checks = checks
        self._remotes = remotes or (lambda: sync.list_remotes())
        self._environ = environ
        self._library = Library.open(settings, paths)
        self._lock = threading.Lock()
        self._job_meta: dict[str, _JobMeta] = {}
        self._problems: dict[str, _Problem] = {}
        self._problem_seq = 0
        self._known_scripts: set[Path] = set()
        self._lamp: tuple[float, dict[str, Any]] | None = None
        self._candidates: dict[str, flows.Candidate] = {}
        self._player: dict[str, Any] | None = None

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
    def list_items(self, query: str = "") -> list[dict[str, Any]]:
        """Returns jobs (running, queued, failed), script problems, then entries (newest first).

        Args:
            query: Text the name or title must contain (any case); empty lists everything.
        """
        with self._lock:
            problems = [_problem_item(p) for p in reversed(self._problems.values())]
        entries = [_entry_item(entry) for entry in self._library.entries()]
        items = self._job_items() + problems + entries
        needle = str(query or "").strip().casefold()
        if not needle:
            return items
        return [
            item
            for item in items
            if needle in str(item.get("name", "")).casefold()
            or needle in str(item.get("title", "")).casefold()
        ]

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
            outcome = flows.read_to_library(
                meta.path,
                render_settings,
                self._settings,
                ctx,
                tts_engine=self._tts_engine,
                paths=self._paths,
            )
            entry = outcome.entry
            self._emit(
                "render_done",
                {"name": meta.name, "entry_id": entry.id, "duration_s": entry.duration_s},
            )
            return outcome

        job_id = self._jobs.submit(JOB_KIND, run)
        with self._lock:
            self._job_meta[job_id] = meta
        return {"job_id": job_id, "item": self._job_item(job_id, meta)}

    @_guarded
    def get_job(self, job_id: str, since: int = 0) -> dict[str, Any]:
        """Returns a job's state; unknown ids give ``not_found``.

        A render gives its list item (``entry_id`` once done). Other jobs give
        ``{id, kind: "job", job_kind, status, progress, message, error?}`` plus
        what their view needs: a transcription its segments from index
        ``since`` (and ``entry_id`` when done), a verification the report,
        a regeneration the candidate, a sample its URL.
        """
        with self._lock:
            meta = self._job_meta.get(job_id)
        if meta is None:
            return {"error": {"kind": "not_found"}}
        if meta.kind == JOB_KIND:
            return self._job_item(job_id, meta)
        return self._task_item(job_id, meta, max(int(since or 0), 0))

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
        item["text"] = _text_items(script, entry) if script else _transcript_items(entry)
        item["transcript_formats"] = [Path(name).suffix[1:] for name in entry.transcript_files]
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

    # ------------------------------------------------------------------ list extras

    @_guarded
    def rename_entry(self, entry_id: str, title: str) -> dict[str, Any]:
        """Renames an entry (its list name and title)."""
        new_title = " ".join(str(title or "").split())
        if not new_title:
            return _error("invalid", field="title")
        try:
            entry = self._library.rename(entry_id, new_title)
        except EntryNotFound:
            return _error("not_found")
        return {"ok": True, "item": _entry_item(entry)}

    @_guarded
    def delete_entry(self, entry_id: str) -> dict[str, Any]:
        """Moves an entry's folder to the trash and drops it from the library."""
        try:
            self._library.remove(entry_id)
        except EntryNotFound:
            return _error("not_found")
        self._discard(entry_id)
        return {"ok": True}

    @_guarded
    def export_entry(self, entry_id: str) -> dict[str, Any]:
        """Asks for a folder and copies the entry's audio, M4B, transcripts and script there."""
        try:
            self._library.get(entry_id)
        except EntryNotFound:
            return _error("not_found")
        chosen = self._hooks.choose_folder() if self._hooks.choose_folder else None
        if not chosen:
            return {"cancelled": True}
        written = self._library.export(entry_id, Path(chosen))
        return {"ok": True, "dir": str(Path(chosen)), "files": [p.name for p in written]}

    @_guarded
    def show_in_folder(self, entry_id: str) -> dict[str, Any]:
        """Opens the entry's folder in the file manager."""
        try:
            entry = self._library.get(entry_id)
        except EntryNotFound:
            return _error("not_found")
        self._opener(entry.dir)
        return {"ok": True}

    @_guarded
    def upload_entry(self, entry_id: str) -> dict[str, Any]:
        """Sends an entry to the configured rclone remote as a job ("Wyślij do chmury")."""
        try:
            entry = self._library.get(entry_id)
        except EntryNotFound:
            return _error("not_found")
        if not self._settings.sync.remote.strip():
            return _error("no_remote")

        def run(ctx: JobContext) -> sync.SyncResult:
            try:
                return sync.sync_entry(self._library, entry_id, self._settings.sync, ctx)
            finally:
                self._library.close()

        return self._submit("upload", run, _JobMeta(entry.title, "", entry.dir, 0, kind="upload",
                                                     entry_id=entry_id))  # fmt: skip

    # ------------------------------------------------------------------ verify and fix

    @_guarded
    def verify_entry(self, entry_id: str) -> dict[str, Any]:
        """Starts "Sprawdź nagranie": Whisper transcribes the entry and diffs it with the script."""
        checked = self._entry_with_script(entry_id)
        if isinstance(checked, dict):
            return checked
        entry = checked

        def run(ctx: JobContext) -> VerifyReport:
            try:
                report = flows.verify_entry(
                    self._library, entry_id, self._settings, ctx, stt=self._stt, paths=self._paths
                )
                # The stored report changed the entry, so an automatic upload refreshes it.
                sync.auto_upload(self._library, entry_id, self._settings.sync)
                return report
            finally:
                self._library.close()

        meta = _JobMeta(entry.title, "", entry.dir, 0, kind="verify", entry_id=entry_id,
                        duration_s=entry.duration_s)  # fmt: skip
        return self._submit("verify", run, meta)

    @_guarded
    def get_verify(self, entry_id: str) -> dict[str, Any]:
        """Returns the stored report shaped for the view (``{"report": None}`` if not verified)."""
        try:
            entry = self._library.get(entry_id)
        except EntryNotFound:
            return _error("not_found")
        path = entry.dir / "verify.json"
        if not path.is_file():
            return {"report": None}
        data = json.loads(path.read_text(encoding="utf-8"))
        report = VerifyReport(
            float(data.get("match_pct", 0.0)),
            tuple(_word_diff(d) for d in data.get("diffs", ())),
        )
        return {"report": _report_view(report, _entry_script(entry))}

    @_guarded
    def regenerate_lines(self, entry_id: str, lines: Any) -> dict[str, Any]:
        """Starts a job that re-reads ``lines`` (a list or ``"7, 9-10"``) into a candidate."""
        checked = self._entry_with_script(entry_id)
        if isinstance(checked, dict):
            return checked
        entry = checked
        try:
            wanted = flows.spoken_lines(flows.entry_script(entry), _parse_lines(lines))
        except ValueError as exc:
            return _error("bad_lines", detail=str(exc))
        self._discard(entry_id)

        def run(ctx: JobContext) -> flows.Candidate:
            try:
                candidate = flows.render_candidate(
                    self._library, entry_id, wanted, self._settings, ctx,
                    stt=self._stt, tts_engine=self._tts_engine, paths=self._paths,
                )  # fmt: skip
            finally:
                self._library.close()
            with self._lock:
                self._candidates[entry_id] = candidate
            return candidate

        meta = _JobMeta(entry.title, "", entry.dir, len(wanted), kind="regenerate",
                        entry_id=entry_id, duration_s=entry.duration_s)  # fmt: skip
        return self._submit("regenerate", run, meta)

    @_guarded
    def accept_candidate(self, entry_id: str) -> dict[str, Any]:
        """Swaps the regenerated version in ("Podmień plik"); the old audio goes to the trash."""
        with self._lock:
            candidate = self._candidates.pop(entry_id, None)
        if candidate is None:
            return _error("no_candidate")
        try:
            outcome = flows.accept_candidate(self._library, candidate, self._settings)
        except (EntryNotFound, FileNotFoundError):
            return _error("not_found")
        return {
            "ok": True,
            "item": _entry_item(outcome.entry),
            "match_pct": outcome.report.match_pct,
        }

    @_guarded
    def discard_candidate(self, entry_id: str) -> dict[str, Any]:
        """Drops the regenerated version ("Zostaw obecny"); the entry stays as it was."""
        return {"ok": self._discard(entry_id)}

    # ------------------------------------------------------------------ transcribe

    @_guarded
    def transcribe_dialog(self) -> dict[str, Any]:
        """Shows the "open recording" dialog; returns like ``load_media``, or ``{cancelled}``."""
        chosen = self._hooks.choose_media() if self._hooks.choose_media else None
        if not chosen:
            return {"cancelled": True}
        return self._media_info(Path(chosen))

    @_guarded
    def load_media(self, path: str) -> dict[str, Any]:
        """Returns ``{kind: "media", path, name, ext, duration_s, size_bytes}`` for a recording."""
        return self._media_info(Path(str(path)))

    @_guarded
    def whisper_models(self) -> dict[str, Any]:
        """Returns the models (size, downloaded), the GPU state and the transcription defaults."""
        from notecast.stt import whisper  # Lazy: it imports the engine registry.

        stt = self._settings.stt
        names = list(dict.fromkeys([*WHISPER_MODELS, stt.model_gpu, stt.model_cpu]))
        cuda = whisper.cuda_device_count() > 0
        return {
            "models": [
                {
                    "id": name,
                    "size_mb": WHISPER_MODELS.get(name),
                    "cached": whisper.model_cached(name, self._paths),
                }
                for name in names
            ],  # fmt: skip
            "cuda": cuda,
            "installed": whisper.WhisperEngine.is_installed(),
            "model": stt.model_gpu if cuda and stt.device != "cpu" else stt.model_cpu,
            "device": stt.device,
            "language": stt.language,
        }

    @_guarded
    def transcribe(self, path: str, model: str, device: str, language: str) -> dict[str, Any]:
        """Starts a local transcription job; the view polls ``get_job(id, since)`` for live text."""
        info = self._media_info(Path(str(path)))
        if "error" in info:
            return info
        if model not in WHISPER_MODELS and model not in (
            self._settings.stt.model_gpu,
            self._settings.stt.model_cpu,
        ):
            return _error("invalid", field="model")
        if device not in DEVICES:
            return _error("invalid", field="device")
        if language not in LANGUAGES:
            return _error("invalid", field="language")
        source = Path(info["path"])
        meta = _JobMeta(info["name"], info["ext"], source, 0, kind="transcribe",
                        duration_s=info["duration_s"])  # fmt: skip

        def run(ctx: JobContext) -> flows.TranscribeOutcome:
            meta.started = time.monotonic()
            outcome = flows.transcribe_to_library(
                source, self._settings, _Collecting(ctx, meta.segments),
                language=language, model=model, device=device, stt=self._stt, paths=self._paths,
            )  # fmt: skip
            meta.entry_id = outcome.entry.id
            self._emit("transcribe_done", {"name": meta.name, "entry_id": outcome.entry.id})
            return outcome

        return self._submit("transcribe", run, meta)

    @_guarded
    def export_transcript(self, entry_id: str, fmt: str) -> dict[str, Any]:
        """Saves the entry's transcript as TXT, SRT or MD where the user chooses."""
        if fmt not in stt_export.FORMATS:
            return _error("unknown_format")
        try:
            entry = self._library.get(entry_id)
        except EntryNotFound:
            return _error("not_found")
        name = f"transcript.{fmt}"
        if name not in entry.transcript_files:
            return _error("not_found")
        suggested = f"{_display_name(entry)}.{fmt}"
        chosen = self._hooks.choose_save(suggested) if self._hooks.choose_save else None
        if not chosen:
            return {"cancelled": True}
        target = Path(chosen)
        shutil.copyfile(entry.dir / name, target)
        return {"ok": True, "path": str(target)}

    # ------------------------------------------------------------------ settings

    @_guarded
    def get_settings(self) -> dict[str, Any]:
        """Returns every setting, the library folder in use and the autostart state."""
        data: dict[str, Any] = self._settings.to_dict()
        data["library"]["dir_in_use"] = str(self._library.root)
        data["ui"]["autostart"] = autostart.supported() and autostart.is_enabled(self._environ)
        data["autostart_supported"] = autostart.supported()
        return data

    @_guarded
    def save_settings(self, patch: Any) -> dict[str, Any]:
        """Validates ``{section: {key: value}}``, saves it to ``config.toml`` and applies it.

        ``library.dir`` changes only through ``move_library``; ``ui.autostart``
        also writes or removes the autostart entry.
        """
        try:
            settings = _apply_patch(self._settings, patch)
        except _InvalidSetting as exc:
            return _error("invalid_setting", key=exc.key)
        if settings.ui.autostart != self._settings.ui.autostart:
            failed = self._write_autostart(settings.ui.autostart)
            if failed:
                return failed
        self._store_settings(settings)
        return {"ok": True, "settings": self.get_settings()}

    @_guarded
    def voices(self) -> dict[str, Any]:
        """Returns the voice catalogue per engine, with Piper download state."""
        from notecast.tts import piper

        result: dict[str, list[dict[str, Any]]] = {"edge": [], "piper": []}
        for voice in voices.catalogue():
            item: dict[str, Any] = {"id": voice.id, "name": _voice_names(voice.id),
                                    "role": voice.role}  # fmt: skip
            if voice.engine == "piper":
                item["present"] = piper.voice_present(voice.id, self._paths)
            result.setdefault(voice.engine, []).append(item)
        return result

    @_guarded
    def voice_sample(self, engine: str, voice: str, rate: Any = 0) -> dict[str, Any]:
        """Starts a job that speaks the sample phrase; ``get_job`` gives its ``url`` when done."""
        if engine not in ("edge", "piper"):
            return _error("invalid", field="engine")
        if voice not in {v.id for v in voices.catalogue(engine)}:
            return _error("invalid", field="voice")
        rate_pct = _int_in(rate, RATE_RANGE)
        if rate_pct is None:
            return _error("invalid", field="rate")
        folder = self._paths.cache_dir / SAMPLES_DIR
        meta = _JobMeta(voice, "", folder, 0, kind="sample")

        def run(ctx: JobContext) -> str:
            folder.mkdir(parents=True, exist_ok=True)
            stem = f"{engine}-{_slug(voice)}-{rate_pct:+d}"
            existing = next(iter(sorted(folder.glob(f"{stem}.*"))), None)
            if existing is not None:
                return existing.name
            tts = self._tts_engine or pipeline.pick_engine(engine)
            ctx.report(0.1, voice)
            with _temp_dir(folder) as work:
                made = voices.synthesize_sample(tts, voice, rate_pct, work)
                target = folder / f"{stem}{made.suffix.lower()}"
                os.replace(made, target)
            return target.name

        return self._submit("sample", run, meta)

    @_guarded
    def remotes(self) -> dict[str, Any]:
        """Lists the rclone remotes (shown only in Settings → Chmura)."""
        try:
            names = self._remotes()
        except sync.RcloneNotFound:
            return _error("no_rclone")
        except sync.SyncError as exc:
            return _error("rclone", detail=str(exc))
        return {"remotes": names, "current": self._settings.sync.remote}

    @_guarded
    def choose_library_dir(self) -> dict[str, Any]:
        """Shows the folder dialog; returns ``{path}``, ``{cancelled}`` or why it cannot be used."""
        chosen = self._hooks.choose_folder() if self._hooks.choose_folder else None
        if not chosen:
            return {"cancelled": True}
        try:
            target = self._library.check_move(Path(chosen))
        except ValueError as exc:
            return _error("bad_folder", detail=str(exc))
        return {"path": str(target), "entries": len(self._library.entries())}

    @_guarded
    def move_library(self, path: str) -> dict[str, Any]:
        """Moves every entry folder to ``path`` as a job, then saves it as the library folder."""
        target = Path(str(path or ""))
        if not target.is_absolute():
            return _error("bad_folder", detail="not an absolute path")
        try:
            target = self._library.check_move(target)
        except ValueError as exc:
            return _error("bad_folder", detail=str(exc))
        if self._busy():
            return _error("busy")
        meta = _JobMeta(target.name, "", target, 0, kind="move")

        def run(ctx: JobContext) -> int:
            try:
                moved = self._library.move_root(target, ctx)
            finally:
                self._library.close()
            library = dataclasses.replace(self._settings.library, dir=str(target))
            self._store_settings(dataclasses.replace(self._settings, library=library))
            return moved

        return self._submit("move", run, meta)

    @_guarded
    def set_autostart(self, on: bool) -> dict[str, Any]:
        """Turns starting with the desktop session on or off (writes or removes the entry)."""
        enabled = bool(on)
        failed = self._write_autostart(enabled)
        if failed:
            return failed
        ui = dataclasses.replace(self._settings.ui, autostart=enabled)
        self._store_settings(dataclasses.replace(self._settings, ui=ui))
        return {"ok": True, "enabled": enabled}

    @_guarded
    def doctor(self) -> dict[str, Any]:
        """Runs the health checks; rows carry the check name (for the label) and an action."""
        checks = self._checks(self._paths)
        rows = []
        for check in checks:
            row: dict[str, Any] = {
                "name": check.name,
                "ok": check.ok,
                "required": check.required,
                "detail": check.detail,
            }
            if check.name == "piper voices" and not check.ok and "not downloaded" in check.detail:
                row["action"] = "download_piper"
            rows.append(row)
        return {"checks": rows, "raw": doctor.format_table(checks)}

    @_guarded
    def doctor_action(self, name: str) -> dict[str, Any]:
        """Runs a fix a diagnostics row offers, as a job (``download_piper``)."""
        if name != "download_piper":
            return _error("unknown_action")
        from notecast.tts import piper

        tts = self._settings.tts
        wanted = [v for v in (tts.lector_voice_piper, tts.voice_female_piper, tts.voice_male_piper)
                  if v]  # fmt: skip
        missing = [v for v in dict.fromkeys(wanted) if not piper.voice_present(v, self._paths)]
        meta = _JobMeta(", ".join(missing), "", self._paths.models_dir, len(missing), kind="doctor")

        def run(ctx: JobContext) -> int:
            for number, voice in enumerate(missing, start=1):
                ctx.check()
                ctx.report((number - 1) / max(len(missing), 1), voice)
                piper.download_voice(voice, self._paths)
            return len(missing)

        return self._submit("doctor", run, meta)

    @_guarded
    def cache_info(self) -> dict[str, Any]:
        """Returns the size of the TTS line cache in bytes."""
        return {"bytes": LineCache.default(self._paths).size_bytes()}

    @_guarded
    def clear_cache(self) -> dict[str, Any]:
        """Deletes the TTS line cache (not while a job runs: a render reads it)."""
        if self._busy():
            return _error("busy")
        return {"ok": True, "freed": LineCache.default(self._paths).clear()}

    @_guarded
    def open_log(self) -> dict[str, Any]:
        """Opens the log file in the default text viewer."""
        log = self._paths.log_dir / LOG_FILE_NAME
        if not log.is_file():
            return _error("not_found")
        self._opener(log)
        return {"ok": True}

    # ------------------------------------------------------------------ mini radio relay

    @_guarded
    def player_state(self, state: Any) -> dict[str, Any]:
        """Stores what the main page plays, for the mini radio (the page calls it on changes)."""
        if not isinstance(state, dict) or not state.get("entry_id"):
            with self._lock:
                self._player = None
            return {"ok": True}
        clean = {
            "entry_id": str(state["entry_id"]),
            "name": str(state.get("name", "")),
            "playing": bool(state.get("playing")),
            "position_s": _float(state.get("position_s")),
            "duration_s": _float(state.get("duration_s")),
            "rate": _float(state.get("rate")) or 1.0,
            "peaks_url": state.get("peaks_url")
            if isinstance(state.get("peaks_url"), str)
            else None,
            "at": time.monotonic(),
        }
        with self._lock:
            self._player = clean
        return {"ok": True}

    @_guarded
    def now_playing(self) -> dict[str, Any]:
        """Returns the player state (position advanced to now) and the running render, if any."""
        with self._lock:
            player = dict(self._player) if self._player else None
        if player is not None:
            at = player.pop("at")
            if player["playing"]:
                elapsed = (time.monotonic() - at) * player["rate"]
                player["position_s"] = min(player["position_s"] + elapsed, player["duration_s"])
        job = next((item for item in self._job_items() if item["status"] == "running"), None)
        return {
            "player": player,
            "job": job,
            "on_top": self._settings.ui.mini_on_top,
            "window_mode": self._window_mode,
        }

    @_guarded
    def player_command(self, cmd: str, value: Any = None) -> dict[str, Any]:
        """Takes a mini radio command.

        ``toggle`` and ``seek`` (seconds, ±) go to the main page's player;
        ``expand`` shows the main window, ``close`` hides the mini radio and
        ``quit`` ends the app.
        """
        if cmd not in PLAYER_COMMANDS:
            return _error("unknown_command")
        if cmd in ("expand", "quit"):
            return self._window(cmd)
        if cmd == "close":
            return self._window("hide_mini")
        message: dict[str, Any] = {"cmd": cmd}
        if cmd == "seek":
            seconds = _float(value)
            if not seconds:
                return _error("invalid", field="value")
            message["value"] = seconds
        if self._hooks.relay is None:
            return _error("no_window")
        self._hooks.relay(message)
        return {"ok": True}

    @_guarded
    def show_mini(self) -> dict[str, Any]:
        """Collapses the main window into the mini radio ("Zwiń do mini radia", Ctrl+M)."""
        return self._window("mini")

    # ------------------------------------------------------------------ helpers

    def _submit(self, kind: str, fn: Callable[[JobContext], Any], meta: _JobMeta) -> dict[str, Any]:
        job_id = self._jobs.submit(kind, fn)
        with self._lock:
            self._job_meta[job_id] = meta
        return {"job_id": job_id}

    def _task_item(self, job_id: str, meta: _JobMeta, since: int) -> dict[str, Any]:
        job = self._jobs.get(job_id)
        item: dict[str, Any] = {
            "id": job_id,
            "kind": "job",
            "job_kind": meta.kind,
            "name": meta.name,
            "status": job.status.value,
            "progress": round(job.progress * 100, 1),
            "message": job.message,
            "entry_id": meta.entry_id,
        }
        if meta.duration_s is not None:
            item["duration_s"] = meta.duration_s
        if job.status is JobStatus.FAILED:
            item["error"] = job.error
        if meta.kind == "transcribe":
            with self._lock:
                segments = list(meta.segments)
            item["segments"] = segments[since:]
            item["segments_total"] = len(segments)
        if job.status is not JobStatus.DONE:
            return item
        result = job.result
        if isinstance(result, VerifyReport):
            entry_script = self._script_of(meta.entry_id)
            item["report"] = _report_view(result, entry_script)
        elif isinstance(result, flows.Candidate):
            item["candidate"] = {
                "lines": list(result.lines),
                "report": _report_view(result.report, self._script_of(result.entry_id)),
            }
        elif isinstance(result, flows.TranscribeOutcome):
            item["entry_id"] = result.entry.id
            item["model"] = result.transcript.model
        elif isinstance(result, sync.SyncResult):
            item["ok"] = result.ok
            item["sync_error"] = result.error
        elif meta.kind == "sample" and isinstance(result, str):
            item["url"] = self._media.sample_url(result) if self._media else None
        elif meta.kind == "move":
            item["moved"] = result
            item["library_dir"] = str(self._library.root)
        return item

    def _script_of(self, entry_id: str | None) -> Script | None:
        if entry_id is None:
            return None
        try:
            return _entry_script(self._library.get(entry_id))
        except EntryNotFound:
            return None

    def _entry_with_script(self, entry_id: str) -> Entry | dict[str, Any]:
        try:
            entry = self._library.get(entry_id)
        except EntryNotFound:
            return _error("not_found")
        try:
            flows.entry_script(entry)
        except (ValueError, ScriptError, OSError):
            return _error("no_script")
        return entry

    def _discard(self, entry_id: str) -> bool:
        with self._lock:
            candidate = self._candidates.pop(entry_id, None)
        if candidate is None:
            return False
        flows.discard_candidate(candidate)
        return True

    def _discard_all(self) -> None:
        with self._lock:
            candidates, self._candidates = list(self._candidates.values()), {}
        for candidate in candidates:
            flows.discard_candidate(candidate)

    def _media_info(self, path: Path) -> dict[str, Any]:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            return _error("unreadable", name=path.name)
        try:
            duration = audio.duration(resolved)
        except audio.AudioError:
            return _error("not_media", name=path.name)
        return {
            "kind": "media",
            "path": str(resolved),
            "name": resolved.stem,
            "ext": resolved.suffix.lstrip("."),
            "duration_s": duration,
            "size_bytes": resolved.stat().st_size,
        }

    def _busy(self) -> bool:
        return any(job.status in (JobStatus.QUEUED, JobStatus.RUNNING) for job in self._jobs.list())

    def _store_settings(self, settings: Settings) -> None:
        config.save(settings, self._paths)
        self._settings = settings
        self._lamp = None
        if self._hooks.settings_changed:
            self._hooks.settings_changed(settings)

    def _write_autostart(self, enabled: bool) -> dict[str, Any] | None:
        try:
            autostart.set_enabled(enabled, self._environ)
        except autostart.AutostartUnsupported:
            return _error("unsupported")
        except OSError as exc:
            return _error("unwritable", detail=exc.strerror or str(exc))
        return None

    def _window(self, action: str) -> dict[str, Any]:
        if self._hooks.window is None:
            return _error("no_window")
        self._hooks.window(action)
        return {"ok": True}

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self._hooks.notify is None:
            return
        try:
            self._hooks.notify(event, payload)
        except Exception:  # A failed notification must not fail the finished job.
            logger.exception("notify %s failed", event)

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
            metas = [(job_id, m) for job_id, m in self._job_meta.items() if m.kind == JOB_KIND]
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
    return {
        "id": entry.id,
        "kind": "stt" if entry.kind == "transcript" else "tts",
        "name": _display_name(entry),
        "title": entry.title,
        "ext": Path(entry.audio_file).suffix.lstrip("."),
        "fresh": not entry.opened,
        "duration_s": entry.duration_s,
        "engine": _ENGINE_NAMES.get(entry.engine, entry.engine),
        "voice": _voice_names(entry.voice),
        "position_s": entry.position_s,
        "sync": _SYNC.get(entry.sync_status, "off"),
        "sync_error": entry.sync_error,
        "match_pct": entry.verify_match_pct,
        "chapter_count": _chapter_count(entry),
        "has_script": bool(entry.script_file),
    }


def _display_name(entry: Entry) -> str:
    """The list name: the source file's name, or the title once the user renamed the entry.

    A new entry's title is the script's ``TYTUL`` (a recording) or the source
    file name (a transcript), so a different title means a rename.
    """
    if not entry.source_path:
        return entry.title
    source = Path(entry.source_path)
    if entry.kind == "transcript":
        original = source.name
    else:
        script = _entry_script(entry)
        original = script.title if script else entry.title
    return source.stem if entry.title == original else entry.title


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


def shutdown(api: Api) -> None:
    """Drops regenerated versions nobody kept; called once when the app exits."""
    api._discard_all()


def _error(kind: str, **details: Any) -> dict[str, Any]:
    return {"error": {"kind": kind, **details}}


def _float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _int_in(value: Any, bounds: tuple[int, int]) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    number = int(value)
    return number if bounds[0] <= number <= bounds[1] else None


def _parse_lines(lines: Any) -> list[int]:
    """Accepts ``[7, 9]`` or ``"7, 9-10"``; raises ``ValueError`` for anything else."""
    if isinstance(lines, str):
        from notecast.stt.commands import parse_lines  # The CLI's parser: one syntax everywhere.

        return parse_lines(lines)
    if not isinstance(lines, list | tuple) or not all(
        isinstance(n, int) and not isinstance(n, bool) for n in lines
    ):
        raise ValueError("lines must be a list of line numbers")
    return [int(n) for n in lines]


@contextlib.contextmanager
def _temp_dir(parent: Path) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix=".tmp-", dir=parent) as tmp:
        yield Path(tmp)


def _word_diff(data: Mapping[str, Any]) -> WordDiff:
    return WordDiff(
        op=data.get("op", "changed"),
        line_no=data.get("line_no"),
        script_words=tuple(data.get("script_words", ())),
        heard_words=tuple(data.get("heard_words", ())),
        approx_time_s=data.get("approx_time_s"),
    )


def _report_view(report: VerifyReport, script: Script | None) -> dict[str, Any]:
    """Shapes a verify report for the view: real diffs with context, and spelling differences.

    Each real diff gets up to three script words before and after it on the
    same line, so the row reads like the sentence it came from.
    """
    words = {u.line_no: u.text.split() for u in script.utterances} if script else {}
    diffs, notation = [], []
    for diff in report.diffs:
        expected = " ".join(diff.script_words)
        heard = " ".join(diff.heard_words)
        row: dict[str, Any] = {
            "line": diff.line_no,
            "time_s": diff.approx_time_s,
            "expected": expected,
            "heard": heard,
        }
        if diff.op == "spelling":
            notation.append(row)
            continue
        before, after = _context(words.get(diff.line_no or -1, []), list(diff.script_words))
        diffs.append({**row, "kind": diff.op, "before": before, "after": after})
    return {"match_pct": report.match_pct, "diffs": diffs, "notation": notation}


def _context(line: list[str], target: list[str]) -> tuple[str, str]:
    if not target or not line:
        return "", ""
    size = len(target)
    for start in range(len(line) - size + 1):
        if line[start : start + size] == target:
            before = line[max(start - _CONTEXT_WORDS, 0) : start]
            after = line[start + size : start + size + _CONTEXT_WORDS]
            return " ".join(before), " ".join(after)
    return "", ""


def _transcript_items(entry: Entry) -> list[dict[str, Any]] | None:
    """Text pane items of a transcript entry, read from its SRT export."""
    if "transcript.srt" not in entry.transcript_files:
        return None
    try:
        text = (entry.dir / "transcript.srt").read_text(encoding="utf-8")
    except OSError:
        return None
    items: list[dict[str, Any]] = [{"type": "title", "text": entry.title}]
    for number, block in enumerate(re.split(r"\n\s*\n", text.strip()), start=1):
        lines = block.splitlines()
        match = next((m for line in lines if (m := _SRT_TIME.match(line))), None)
        if match is None:
            continue
        hours, minutes, seconds, millis = (int(g) for g in match.groups())
        start = hours * 3600 + minutes * 60 + seconds + millis / 1000
        body = " ".join(line.strip() for line in lines[lines.index(match.string) + 1 :])
        items.append({"type": "utterance", "line_no": number, "start_s": start, "text": body})
    return items


class _InvalidSetting(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _voice_ids(engine: str) -> set[str]:
    return {voice.id for voice in voices.catalogue(engine)}


def _is_remote(value: Any) -> bool:
    return isinstance(value, str) and len(value) <= 100 and "/" not in value and value.isprintable()


def _is_remote_path(value: Any) -> bool:
    if not isinstance(value, str) or len(value) > 200 or not value.isprintable():
        return False
    return not value.startswith("/") and ".." not in value.split("/")


def _in_range(bounds: tuple[float, float]) -> Callable[[Any], bool]:
    def check(value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return False
        return bounds[0] <= value <= bounds[1] and math.isfinite(value)

    return check


def _one_of(choices: Any) -> Callable[[Any], bool]:
    return lambda value: value in choices


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


# Which settings the page may change, and the values each accepts.
_EDITABLE: dict[str, dict[str, Callable[[Any], bool]]] = {
    "tts": {
        "engine": _one_of(TTS_ENGINES),
        "lector_voice_edge": lambda v: v == "" or v in _voice_ids("edge"),
        "lector_voice_piper": lambda v: v == "" or v in _voice_ids("piper"),
        "voice_female_edge": lambda v: v in _voice_ids("edge"),
        "voice_male_edge": lambda v: v in _voice_ids("edge"),
        "voice_female_piper": lambda v: v in _voice_ids("piper"),
        "voice_male_piper": lambda v: v in _voice_ids("piper"),
        "rate_pct": lambda v: _int_in(v, RATE_RANGE) is not None,
        "paragraph_pause_s": _in_range(PAUSE_RANGE),
        "chapter_pause_s": _in_range(PAUSE_RANGE),
        "m4b": _is_bool,
    },
    "stt": {
        "model_gpu": _one_of(WHISPER_MODELS),
        "model_cpu": _one_of(WHISPER_MODELS),
        "device": _one_of(DEVICES),
        "language": _one_of(LANGUAGES),
    },
    "sync": {"remote": _is_remote, "path": _is_remote_path, "auto": _is_bool},
    "ui": {"close_to_tray": _is_bool, "mini_on_top": _is_bool, "autostart": _is_bool},
}


def _apply_patch(settings: Settings, patch: Any) -> Settings:
    """Returns ``settings`` with ``patch`` applied; raises ``_InvalidSetting`` naming the key."""
    if not isinstance(patch, dict) or not patch:
        raise _InvalidSetting("(patch)")
    sections: dict[str, Any] = {}
    for section, values in patch.items():
        rules = _EDITABLE.get(section)
        if rules is None or not isinstance(values, dict):
            raise _InvalidSetting(str(section))
        current = getattr(settings, section)
        updates: dict[str, Any] = {}
        for key, value in values.items():
            check = rules.get(key)
            if check is None or not check(value):
                raise _InvalidSetting(f"{section}.{key}")
            # Typed like the dataclass field: a JSON 1 for a float pause stays a float.
            updates[key] = type(getattr(current, key))(value)
        sections[section] = dataclasses.replace(current, **updates)
    return dataclasses.replace(settings, **sections)
