"""Tray icon and desktop notifications (AppIndicator and libnotify through PyGObject).

pywebview has no tray, but on Linux it already runs the GTK main loop, so the
AppIndicator lives on that loop: build it with ``GLib.idle_add`` from any
thread, and its menu callbacks run on the GTK thread.

``gi`` is imported only inside ``load_gi``; tests pass fake modules instead.
The menu labels come from the page's ``i18n.js`` (strict JSON after the
assignment), so the UI keeps one place for its strings.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

WEB_DIR = Path(__file__).resolve().parent / "web"
I18N_FILE = WEB_DIR / "js" / "i18n.js"
APP_ID = "notecast"
APP_NAME = "Notecast"
# A theme icon until the app installs its own symbolic tray icon.
ICON_NAME = "audio-headphones-symbolic"
WATCHER = "org.kde.StatusNotifierWatcher"
_NOTIFY_SEND_TIMEOUT_S = 5

logger = logging.getLogger(__name__)

Modules = Mapping[str, Any]


def load_strings(path: Path = I18N_FILE, language: str = "pl") -> dict[str, str]:
    """Reads the UI strings from ``i18n.js``."""
    text = path.read_text(encoding="utf-8")
    data = json.loads(text.rsplit("NOTECAST_I18N =", 1)[1].strip().rstrip(";"))
    strings: dict[str, str] = data[language]
    return strings


def text(strings: Mapping[str, str], key: str, **params: Any) -> str:
    """Returns one UI string with ``{name}`` placeholders filled (the key if missing)."""
    value = strings.get(key, key)
    for name, param in params.items():
        value = value.replace(f"{{{name}}}", str(param))
    return value


def load_gi() -> Modules:
    """Imports the GTK, AppIndicator, libnotify, GLib and Gio bindings.

    Raises:
        ImportError, ValueError: If PyGObject or a typelib is missing.
    """
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("AyatanaAppIndicator3", "0.1")
    from gi.repository import AyatanaAppIndicator3, Gio, GLib, Gtk

    modules: dict[str, Any] = {
        "Gtk": Gtk,
        "GLib": GLib,
        "Gio": Gio,
        "AppIndicator": AyatanaAppIndicator3,
    }
    try:
        gi.require_version("Notify", "0.7")
        from gi.repository import Notify

        modules["Notify"] = Notify
    except (ImportError, ValueError) as exc:
        logger.info("libnotify bindings missing (%s); notifications use notify-send", exc)
    return modules


@dataclasses.dataclass(frozen=True)
class TrayActions:
    """What the tray menu does; ``ui/app.py`` provides it."""

    show: Callable[[], None]
    mini: Callable[[], None]
    toggle: Callable[[], None]
    quit: Callable[[], None]


def menu_labels(strings: Mapping[str, str]) -> list[tuple[str, str]]:
    """Returns the menu as ``(action, label)`` pairs in display order; ``-`` is a separator."""
    return [
        ("show", text(strings, "tray.show")),
        ("mini", text(strings, "tray.mini")),
        ("toggle", text(strings, "tray.playPause")),
        ("-", ""),
        ("quit", text(strings, "tray.quit")),
    ]


class Tray:
    """The AppIndicator icon with its menu (Pokaż, Mini radio, Odtwórz / pauza, Zakończ)."""

    def __init__(
        self, actions: TrayActions, strings: Mapping[str, str], modules: Modules | None = None
    ) -> None:
        """Prepares the tray; ``start`` shows it.

        Args:
            actions: Callbacks for the menu items (run on the GTK thread).
            strings: UI strings (``tray.*``).
            modules: GTK bindings from ``load_gi``; None loads them on ``start``.
        """
        self._actions = actions
        self._strings = strings
        self._modules = modules
        self._indicator: Any = None
        self._menu: Any = None

    @property
    def available(self) -> bool:
        """Whether the icon was registered with a status notifier host."""
        return self._indicator is not None

    def start(self) -> bool:
        """Builds the menu and shows the icon; call on the GTK thread.

        Returns:
            False when the desktop has no tray (no StatusNotifierWatcher on the
            session bus) or the bindings are missing; closing then quits.
        """
        try:
            modules = self._modules or load_gi()
        except (ImportError, ValueError) as exc:
            logger.warning("no tray: GTK bindings missing (%s)", exc)
            return False
        self._modules = modules
        if not watcher_present(modules):
            logger.warning("no tray: no %s on the session bus", WATCHER)
            return False
        indicator_mod = modules["AppIndicator"]
        indicator = indicator_mod.Indicator.new(
            APP_ID, ICON_NAME, indicator_mod.IndicatorCategory.APPLICATION_STATUS
        )
        indicator.set_title(APP_NAME)
        self._menu = self._build_menu(modules["Gtk"])
        indicator.set_menu(self._menu)
        indicator.set_status(indicator_mod.IndicatorStatus.ACTIVE)
        self._indicator = indicator
        logger.info("tray icon registered")
        return True

    def _build_menu(self, gtk: Any) -> Any:
        menu = gtk.Menu()
        callbacks = dataclasses.asdict(self._actions)
        for action, label in menu_labels(self._strings):
            if action == "-":
                menu.append(gtk.SeparatorMenuItem())
                continue
            item = gtk.MenuItem(label=label)
            # Menu callbacks get the item; the actions take nothing.
            item.connect("activate", lambda _item, run=callbacks[action]: run())
            menu.append(item)
        menu.show_all()
        return menu


def watcher_present(modules: Modules) -> bool:
    """Asks the session bus whether a StatusNotifierWatcher (a tray host) runs."""
    gio, glib = modules["Gio"], modules["GLib"]
    try:
        bus = gio.bus_get_sync(gio.BusType.SESSION, None)
        reply = bus.call_sync(
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "NameHasOwner",
            glib.Variant("(s)", (WATCHER,)),
            None,
            gio.DBusCallFlags.NONE,
            -1,
            None,
        )
    except Exception as exc:  # A missing bus means no tray, never a crash.
        logger.warning("tray: cannot ask the session bus: %s", exc)
        return False
    return bool(reply.unpack()[0])


class Notifier:
    """Desktop notifications: libnotify first, then ``notify-send``, else only the log.

    ``Gio.Notification`` would need an installed ``.desktop`` file with the app
    id, which only a full install provides, so it is not used here.
    """

    def __init__(
        self,
        modules: Modules | None = None,
        which: Callable[[str], str | None] = shutil.which,
        run: Callable[..., Any] = subprocess.run,
    ) -> None:
        """Prepares the notifier.

        Args:
            modules: Bindings from ``load_gi`` (``Notify`` may be missing).
            which: Finds ``notify-send`` (tests pass a fake).
            run: Runs ``notify-send`` (tests pass a fake).
        """
        self._notify = (modules or {}).get("Notify")
        self._glib = (modules or {}).get("GLib")
        self._which = which
        self._run = run
        self._ready = False

    def notify(self, title: str, body: str) -> str:
        """Shows a notification; returns how: ``libnotify``, ``notify-send`` or ``none``."""
        if self._notify is not None:
            try:
                if not self._ready:
                    self._ready = bool(self._notify.init(APP_NAME))
                note = self._notify.Notification.new(title, body, ICON_NAME)
                if self._glib is not None:
                    # Without it libnotify reads the app id of pywebview's unnamed
                    # Gtk.Application (NULL) and GLib prints assertion warnings.
                    note.set_hint("desktop-entry", self._glib.Variant("s", APP_ID))
                if note.show():
                    return "libnotify"
            except Exception as exc:  # Fall through to notify-send.
                logger.warning("libnotify failed: %s", exc)
        command = self._which("notify-send")
        if command:
            argv = [command, f"--app-name={APP_NAME}", f"--icon={ICON_NAME}", title, body]
            try:
                self._run(argv, check=False, timeout=_NOTIFY_SEND_TIMEOUT_S)
                return "notify-send"
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.warning("notify-send failed: %s", exc)
        logger.info("notification (not shown): %s: %s", title, body)
        return "none"
