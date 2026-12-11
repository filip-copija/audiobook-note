"""The desktop windows: pywebview over GTK/WebKit2GTK, with the tray, jobs, media server and lock.

``webview`` and ``gi`` are imported inside the functions that need them, so
the CLI, the tests and CI work without the ``[gui]`` extra or GTK.

Window mode: the radio is a frameless, transparent 780×560 window where the
desktop allows it (X11 with a compositor). On Wayland a frameless GTK3 window
cannot be moved by its wood (``window.move`` is ignored there) and cannot stay
on top, so the same page runs in a normal framed window instead. The choice is
automatic, logged, and can be forced with ``NOTECAST_WINDOW``. The mini radio
follows the same mode; it stays on top only in the transparent (X11) mode.

``Shell`` is the Mediator between the main window, the mini radio, the tray
and the js_api facade: the facade asks it through ``UiHooks``, the tray menu
through ``TrayActions``, and only the main page owns the ``<audio>`` element.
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
from notecast.config import Settings
from notecast.jobs import AlreadyRunning, JobManager, instance_lock
from notecast.library import Library, library_root
from notecast.media_server import MediaServer
from notecast.paths import AppPaths
from notecast.ui import tray
from notecast.ui.api import SAMPLES_DIR, Api, UiHooks, entry_resolver
from notecast.ui.api import shutdown as api_shutdown

WINDOW_ENV = "NOTECAST_WINDOW"
TRANSPARENT = "transparent"
FRAMED = "framed"
WIDTH, HEIGHT = 780, 560
MINI_WIDTH, MINI_HEIGHT = 340, 130
TITLE = "Notecast"
MINI_TITLE = "Notecast mini"
LOCK_FILE_NAME = "notecast.lock"
ALREADY_RUNNING = "Notecast już działa"
WEB_DIR = Path(__file__).resolve().parent / "web"
# Shown before the page paints and behind it in the framed window: the darkest wood tone.
_BACKGROUND = "#0b0402"
_FILE_TYPES = ("Skrypty (*.txt)", "Wszystkie pliki (*.*)")
# What a drop on the window hands to Transkrybuj instead of the script reader.
MEDIA_SUFFIXES = frozenset(
    {".mp3", ".m4a", ".m4b", ".wav", ".ogg", ".oga", ".opus", ".flac", ".aac", ".wma",
     ".mp4", ".mkv", ".webm", ".mov", ".avi"}
)  # fmt: skip
_MEDIA_TYPES = (
    "Nagrania (*.mp3;*.m4a;*.wav;*.ogg;*.opus;*.flac;*.mp4;*.mkv;*.webm;*.mov)",
    "Wszystkie pliki (*.*)",
)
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


def mini_window_options(mode: str, on_top: bool) -> dict[str, Any]:
    """Returns the ``webview.create_window`` options of the mini radio (created hidden).

    It keeps above other windows only in the transparent mode: GTK3 has no
    keep-above on Wayland, where the framed mode is used.
    """
    frameless = mode == TRANSPARENT
    return {
        "width": MINI_WIDTH,
        "height": MINI_HEIGHT,
        "resizable": False,
        "frameless": frameless,
        "transparent": frameless,
        "on_top": frameless and on_top,
        "easy_drag": False,
        "hidden": True,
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


class Shell:
    """Mediator between the main window, the mini radio, the tray and the facade.

    It decides what closing does (hide to the tray, or quit), shows and hides
    the two windows, relays mini radio and tray commands to the main page
    (the only ``<audio>`` owner) and turns finished renders into notifications.
    """

    def __init__(
        self,
        main: Any,
        mini: Any,
        mode: str,
        settings: Settings,
        strings: Mapping[str, str],
        notifier: tray.Notifier,
    ) -> None:
        """Wires the windows; ``tray_started`` reports the tray once it runs."""
        self.main = main
        self.mini = mini
        self.mode = mode
        self.settings = settings
        self.strings = strings
        self.notifier = notifier
        self.tray_ready = False
        self.quitting = False
        self.main_shown = True

    # ------------------------------------------------------------ facade hooks (UiHooks)

    def window(self, action: str) -> None:
        """Shows or hides windows: ``mini``, ``expand``, ``hide_mini``, ``quit``."""
        if action == "mini":
            self.show_mini()
        elif action == "expand":
            self.show_main()
        elif action == "hide_mini":
            self.mini.hide()
            if not self.main_shown and not self.tray_ready:
                self.show_main()  # never leave the app without a way back
        elif action == "quit":
            self.quit()
        else:
            logger.warning("unknown window action %r", action)

    def relay(self, message: dict[str, Any]) -> None:
        """Passes a player command to the main page, the only ``<audio>`` owner."""
        self.main.evaluate_js(
            f"window.NotecastUI && window.NotecastUI.command({json.dumps(message)})"
        )

    def notify(self, event: str, payload: dict[str, Any]) -> None:
        """Shows "Nagranie gotowe" when a render finishes while the main window is away.

        With the main window on screen its own list says so; a notification is
        for work done in the background (tray or mini radio).
        """
        if event != "render_done" or self.main_shown:
            return
        title = tray.text(self.strings, "notify.doneTitle")
        body = tray.text(
            self.strings,
            "notify.doneBody",
            name=payload.get("name", ""),
            dur=_clock(float(payload.get("duration_s") or 0.0)),
        )
        how = self.notifier.notify(title, body)
        logger.info("render done: notification via %s", how)

    def settings_changed(self, settings: Settings) -> None:
        """Applies settings the windows depend on (mini radio on top, close to tray)."""
        self.settings = settings
        if self.mode == TRANSPARENT:
            self.mini.on_top = settings.ui.mini_on_top

    # ------------------------------------------------------------ windows

    def show_main(self) -> None:
        """Shows the main window and hides the mini radio."""
        self.mini.hide()
        _show(self.main)
        self.main_shown = True

    def show_mini(self) -> None:
        """Collapses into the mini radio; playback goes on in the hidden main window."""
        self.main.hide()
        self.main_shown = False
        _show(self.mini)

    def on_main_closing(self) -> bool:
        """Handles a close of the main window (its × or the window manager).

        Returns:
            False to keep the window (hidden to the tray), True to let it close.
        """
        if self.quitting:
            return True
        if self.tray_ready and self.settings.ui.close_to_tray:
            self.main.hide()
            self.main_shown = False
            logger.info("close: hidden to the tray")
            return False
        logger.info("close: quitting (%s)", "set to quit" if self.tray_ready else "no tray")
        self.quitting = True
        self.mini.destroy()
        return True

    def on_mini_closing(self) -> bool:
        """A close of the mini radio from the window manager expands to the main window."""
        if self.quitting:
            return True
        self.show_main()
        return False

    def close_app(self) -> None:
        """The page's × button: hide to the tray, or quit."""
        if self.tray_ready and self.settings.ui.close_to_tray:
            self.on_main_closing()
            return
        self.quit()

    def quit(self) -> None:
        """Ends the app: both windows go, so ``webview.start`` returns."""
        self.quitting = True

        def destroy() -> None:
            self.mini.destroy()
            self.main.destroy()

        # pywebview sends a js_api result back on a non-daemon thread; if the window were
        # gone first, that thread would wait forever and the process never exit.
        timer = threading.Timer(_CLOSE_DELAY_S, destroy)
        timer.daemon = True
        timer.start()

    # ------------------------------------------------------------ tray

    def tray_actions(self) -> tray.TrayActions:
        """Menu callbacks; they leave the GTK thread first (``evaluate_js`` waits on it)."""
        return tray.TrayActions(
            show=_off_thread(self.show_main),
            mini=_off_thread(self.show_mini),
            toggle=_off_thread(lambda: self.relay({"cmd": "toggle"})),
            quit=_off_thread(self.quit),
        )

    def tray_started(self, ok: bool) -> None:
        """Records whether the tray runs; without it closing quits."""
        self.tray_ready = ok


def _show(window: Any) -> None:
    # pywebview 6.2 (GTK) hides again on show() any window created with hidden=True,
    # because the Gtk.Application loop reports main_level() == 0; clear the flag first.
    window.hidden = False
    window.show()


def _off_thread(fn: Callable[[], None]) -> Callable[[], None]:
    def run() -> None:
        threading.Thread(target=fn, name="notecast-tray-action", daemon=True).start()

    return run


def _clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _run(paths: AppPaths, start_file: Path | None) -> int:
    import webview
    from webview.dom import DOMEventHandler

    settings = config.load(paths)
    mode, reason = choose_window_mode()
    logger.info("window mode %s (%s)", mode, reason)
    if mode != TRANSPARENT:
        logger.info("mini radio: framed window without keep-above (%s mode)", mode)
    jobs = JobManager()
    library = Library.open(settings, paths)
    media = MediaServer(entry_resolver(library), sample_dir=paths.cache_dir / SAMPLES_DIR).start()
    strings = tray.load_strings()
    holder: dict[str, Any] = {}

    def dialog(kind: Any, **options: Any) -> str | None:
        chosen = holder["window"].create_file_dialog(kind, **options)
        return str(chosen[0]) if chosen else None

    hooks = UiHooks(
        choose_folder=lambda: dialog(webview.FileDialog.FOLDER),
        choose_media=lambda: dialog(webview.FileDialog.OPEN, file_types=_MEDIA_TYPES),
        choose_save=lambda name: dialog(webview.FileDialog.SAVE, save_filename=name),
    )
    api = Api(
        jobs=jobs,
        paths=paths,
        settings=settings,
        media=media,
        choose_file=lambda: dialog(webview.FileDialog.OPEN, file_types=_FILE_TYPES),
        window_mode=mode,
        start_file=start_file.resolve() if start_file else None,
        hooks=hooks,
    )
    webview.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] = True
    window = webview.create_window(
        TITLE, str(WEB_DIR / "index.html"), js_api=api, **window_options(mode)
    )
    mini = webview.create_window(
        MINI_TITLE,
        str(WEB_DIR / "mini.html"),
        js_api=api,
        **mini_window_options(mode, settings.ui.mini_on_top),
    )
    holder["window"] = window
    shell = Shell(window, mini, mode, settings, strings, tray.Notifier())
    hooks.window = shell.window
    hooks.relay = shell.relay
    hooks.notify = shell.notify

    def settings_changed(new: Settings) -> None:
        # The media server reads entries through its own Library; after a library
        # move its root must follow, or the moved entries would not play until a restart.
        library.root = library_root(new, paths)
        shell.settings_changed(new)

    hooks.settings_changed = settings_changed

    def close_app() -> None:
        shell.close_app()

    def on_drop(event: dict[str, Any]) -> None:
        files = event.get("dataTransfer", {}).get("files", [])
        path = next((f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")), None)
        if not path:
            return
        if Path(path).suffix.lower() in MEDIA_SUFFIXES:
            push_media(window, api.load_media(path))
        else:
            push_result(window, api.load_script(path))

    def on_loaded() -> None:
        if holder.get("drop"):
            return
        holder["drop"] = True
        window.dom.document.events.drop += DOMEventHandler(on_drop, prevent_default=True)

    def on_start() -> None:
        # Runs on its own thread once the GTK loop is up; the tray belongs on that loop.
        try:
            modules = tray.load_gi()
        except (ImportError, ValueError) as exc:
            logger.warning("no tray: %s", exc)
            return
        shell.notifier = tray.Notifier(modules)
        icon = tray.Tray(shell.tray_actions(), strings, modules)
        holder["tray"] = icon

        def start_tray() -> bool:
            shell.tray_started(icon.start())
            return False  # run once

        modules["GLib"].idle_add(start_tray)

    window.expose(close_app)
    window.events.loaded += on_loaded
    window.events.closing += shell.on_main_closing
    mini.events.closing += shell.on_mini_closing
    try:
        webview.start(func=on_start, private_mode=True)
    finally:
        # Closing the app cancels the running render (within one line or ffmpeg step).
        api_shutdown(api)
        jobs.shutdown(wait=True)
        media.stop()
        library.close()
    return 0


def push_result(window: Any, result: Any) -> None:
    """Hands a facade result produced outside a JS call (a dropped script) to the page."""
    window.evaluate_js(f"window.NotecastUI && window.NotecastUI.loaded({json.dumps(result)})")


def push_media(window: Any, result: Any) -> None:
    """Hands a dropped recording to the Transkrybuj view."""
    window.evaluate_js(f"window.NotecastUI && window.NotecastUI.media({json.dumps(result)})")
