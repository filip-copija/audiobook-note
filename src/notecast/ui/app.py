"""The desktop window: pywebview over GTK/WebKit2GTK, with the job manager, media server and lock.

``webview`` and ``gi`` are imported inside the functions that need them, so
the CLI, the tests and CI work without the ``[gui]`` extra or GTK.

Window mode: the radio is a frameless, transparent 780×560 window where the
desktop allows it (X11 with a compositor). On Wayland a frameless GTK3 window
cannot be moved by its wood (``window.move`` is ignored there) and cannot stay
on top, so the same page runs in a normal framed window instead. The choice is
automatic, logged, and can be forced with ``NOTECAST_WINDOW``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from notecast import config
from notecast.jobs import AlreadyRunning, JobManager, instance_lock
from notecast.library import Library
from notecast.media_server import MediaServer
from notecast.paths import AppPaths
from notecast.ui.api import Api, entry_resolver

WINDOW_ENV = "NOTECAST_WINDOW"
TRANSPARENT = "transparent"
FRAMED = "framed"
WIDTH, HEIGHT = 780, 560
TITLE = "Notecast"
LOCK_FILE_NAME = "notecast.lock"
ALREADY_RUNNING = "Notecast już działa"
WEB_DIR = Path(__file__).resolve().parent / "web"
# Shown before the page paints and behind it in the framed window: the darkest wood tone.
_BACKGROUND = "#0b0402"
_FILE_TYPES = ("Skrypty (*.txt)", "Wszystkie pliki (*.*)")
_CLOSE_DELAY_S = 0.3

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class DisplayInfo:
    """What the window mode depends on.

    Attributes:
        backend: ``x11``, ``wayland``, or another GDK backend name / ``none``.
        composited: Whether a compositor runs (needed for transparency).
        rgba: Whether the screen offers an RGBA visual.
    """

    backend: str
    composited: bool
    rgba: bool


def probe_display() -> DisplayInfo:
    """Opens the default GDK display and reports its backend and compositing."""
    if not sys.platform.startswith("linux"):
        return DisplayInfo(sys.platform, composited=False, rgba=False)
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, Gtk

    Gtk.init_check()
    display = Gdk.Display.get_default()
    if display is None:
        return DisplayInfo("none", composited=False, rgba=False)
    name = type(display).__name__.lower()
    backend = "wayland" if "wayland" in name else "x11" if "x11" in name else name
    screen = display.get_default_screen()
    return DisplayInfo(backend, bool(screen.is_composited()), screen.get_rgba_visual() is not None)


def choose_window_mode(
    environ: Mapping[str, str] | None = None,
    probe: Callable[[], DisplayInfo] = probe_display,
) -> tuple[str, str]:
    """Picks the window mode.

    Args:
        environ: Environment; ``NOTECAST_WINDOW=transparent|framed`` wins.
        probe: Display probe (replaced in tests).

    Returns:
        ``(mode, reason)``; the reason goes to the log.
    """
    env = os.environ if environ is None else environ
    forced = env.get(WINDOW_ENV, "").strip().lower()
    if forced in (TRANSPARENT, FRAMED):
        return forced, f"{WINDOW_ENV}={forced}"
    if forced:
        logger.warning("ignoring %s=%r; use %s or %s", WINDOW_ENV, forced, TRANSPARENT, FRAMED)
    try:
        info = probe()
    except Exception as exc:  # A missing gir or display must not stop the app: fall back.
        return FRAMED, f"display probe failed: {exc}"
    if info.backend != "x11":
        return FRAMED, f"{info.backend} session: a frameless window cannot be moved there"
    if not (info.composited and info.rgba):
        return FRAMED, "no compositor or RGBA visual: transparency unavailable"
    return TRANSPARENT, "x11 with a compositor"


def window_options(mode: str) -> dict[str, Any]:
    """Returns the ``webview.create_window`` options for a mode."""
    frameless = mode == TRANSPARENT
    return {
        "width": WIDTH,
        "height": HEIGHT,
        "resizable": False,
        "frameless": frameless,
        "transparent": frameless,
        # GTK's easy drag moves the window on a press anywhere, buttons included;
        # the wood's drag region does it instead.
        "easy_drag": False,
        "background_color": _BACKGROUND,
    }


def run_app(start_file: Path | None = None, paths: AppPaths | None = None) -> int:
    """Runs the window until it closes; returns the process exit code.

    A second instance prints ``Notecast już działa`` and returns 1.
    """
    paths = (paths or AppPaths.from_env()).ensure()
    try:
        with instance_lock(paths.data_dir / LOCK_FILE_NAME):
            return _run(paths, start_file)
    except AlreadyRunning:
        print(ALREADY_RUNNING, file=sys.stderr)
        return 1


def _run(paths: AppPaths, start_file: Path | None) -> int:
    import webview
    from webview.dom import DOMEventHandler

    settings = config.load(paths)
    mode, reason = choose_window_mode()
    logger.info("window mode %s (%s)", mode, reason)
    jobs = JobManager()
    library = Library.open(settings, paths)
    media = MediaServer(entry_resolver(library)).start()
    holder: dict[str, Any] = {}

    def choose_file() -> str | None:
        chosen = holder["window"].create_file_dialog(
            webview.FileDialog.OPEN, file_types=_FILE_TYPES
        )
        return str(chosen[0]) if chosen else None

    api = Api(
        jobs=jobs,
        paths=paths,
        settings=settings,
        media=media,
        choose_file=choose_file,
        window_mode=mode,
        start_file=start_file.resolve() if start_file else None,
    )
    webview.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] = True
    window = webview.create_window(
        TITLE, str(WEB_DIR / "index.html"), js_api=api, **window_options(mode)
    )
    holder["window"] = window

    def close_app() -> None:
        # pywebview sends this call's result back to the page on a non-daemon thread; if the
        # window were gone first, that thread would wait forever and the process never exit.
        timer = threading.Timer(_CLOSE_DELAY_S, window.destroy)
        timer.daemon = True
        timer.start()

    def on_drop(event: dict[str, Any]) -> None:
        files = event.get("dataTransfer", {}).get("files", [])
        path = next((f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")), None)
        if path:
            push_result(window, api.load_script(path))

    def on_loaded() -> None:
        if holder.get("drop"):
            return
        holder["drop"] = True
        window.dom.document.events.drop += DOMEventHandler(on_drop, prevent_default=True)

    window.expose(close_app)
    window.events.loaded += on_loaded
    try:
        webview.start(private_mode=True)
    finally:
        # Closing the window cancels the running render (within one line or ffmpeg step).
        jobs.shutdown(wait=True)
        media.stop()
        library.close()
    return 0


def push_result(window: Any, result: Any) -> None:
    """Hands a facade result produced outside a JS call (a dropped file) to the page."""
    window.evaluate_js(f"window.NotecastUI && window.NotecastUI.loaded({json.dumps(result)})")
