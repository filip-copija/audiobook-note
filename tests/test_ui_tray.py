"""Tray menu, notifications and close-to-tray, with fake PyGObject modules (no desktop)."""

import subprocess
import types
from collections.abc import Callable
from typing import Any

import pytest

from notecast.config import Settings, UISettings
from notecast.ui import app, tray


class FakeMenuItem:
    def __init__(self, label: str = "") -> None:
        self.label = label
        self.handlers: list[Callable[..., Any]] = []

    def connect(self, signal: str, handler: Callable[..., Any]) -> None:
        assert signal == "activate"
        self.handlers.append(handler)

    def activate(self) -> None:
        for handler in self.handlers:
            handler(self)


class FakeSeparator(FakeMenuItem):
    pass


class FakeMenu:
    def __init__(self) -> None:
        self.items: list[FakeMenuItem] = []
        self.shown = False

    def append(self, item: FakeMenuItem) -> None:
        self.items.append(item)

    def show_all(self) -> None:
        self.shown = True


class FakeIndicator:
    created: list["FakeIndicator"] = []

    def __init__(self, app_id: str, icon: str, category: str) -> None:
        self.app_id, self.icon, self.category = app_id, icon, category
        self.title = self.status = None
        self.menu: FakeMenu | None = None
        FakeIndicator.created.append(self)

    @classmethod
    def new(cls, app_id: str, icon: str, category: str) -> "FakeIndicator":
        return cls(app_id, icon, category)

    def set_title(self, title: str) -> None:
        self.title = title

    def set_menu(self, menu: FakeMenu) -> None:
        self.menu = menu

    def set_status(self, status: str) -> None:
        self.status = status


class FakeBus:
    def __init__(self, watcher: bool) -> None:
        self.watcher = watcher
        self.calls: list[tuple[Any, ...]] = []

    def call_sync(self, *args: Any) -> Any:
        self.calls.append(args)
        return types.SimpleNamespace(unpack=lambda: (self.watcher,))


class FakeNotification:
    shown: list[tuple[str, str, str]] = []
    hints: dict[str, Any] = {}
    fail = False

    def __init__(self, title: str, body: str, icon: str) -> None:
        self.args = (title, body, icon)
        self.hints: dict[str, Any] = {}

    def set_hint(self, key: str, value: Any) -> None:
        self.hints[key] = value
        FakeNotification.hints[key] = value

    @classmethod
    def new(cls, title: str, body: str, icon: str) -> "FakeNotification":
        return cls(title, body, icon)

    def show(self) -> bool:
        if FakeNotification.fail:
            raise RuntimeError("no notification server")
        FakeNotification.shown.append(self.args)
        return True


def fake_gi(watcher: bool = True, notify: bool = True) -> dict[str, Any]:
    """Fake ``load_gi()`` modules; ``GLib.idle_add`` runs the callback at once."""
    FakeIndicator.created.clear()
    FakeNotification.shown.clear()
    FakeNotification.fail = False
    bus = FakeBus(watcher)
    modules: dict[str, Any] = {
        "Gtk": types.SimpleNamespace(
            Menu=FakeMenu, MenuItem=FakeMenuItem, SeparatorMenuItem=FakeSeparator
        ),  # fmt: skip
        "GLib": types.SimpleNamespace(
            idle_add=lambda fn, *a: fn(*a), Variant=lambda sig, value: (sig, value)
        ),
        "Gio": types.SimpleNamespace(
            BusType=types.SimpleNamespace(SESSION="session"),
            DBusCallFlags=types.SimpleNamespace(NONE=0),
            bus_get_sync=lambda kind, cancellable: bus,
        ),
        "AppIndicator": types.SimpleNamespace(
            Indicator=FakeIndicator,
            IndicatorCategory=types.SimpleNamespace(APPLICATION_STATUS="app-status"),
            IndicatorStatus=types.SimpleNamespace(ACTIVE="active"),
        ),
        "bus": bus,
    }
    if notify:
        modules["Notify"] = types.SimpleNamespace(init=lambda name: True,
                                                  Notification=FakeNotification)  # fmt: skip
    return modules


def _actions(log: list[str]) -> tray.TrayActions:
    return tray.TrayActions(
        show=lambda: log.append("show"),
        mini=lambda: log.append("mini"),
        toggle=lambda: log.append("toggle"),
        quit=lambda: log.append("quit"),
    )


def test_strings_come_from_the_page() -> None:
    strings = tray.load_strings()
    assert strings["tray.show"] == "Pokaż Notecast" and strings["notify.doneTitle"]
    assert tray.text(strings, "notify.doneBody", name="notatka", dur="1:12") == "notatka, 1:12"
    assert tray.text(strings, "nie.ma") == "nie.ma"


def test_menu_is_built_from_i18n_and_runs_the_actions() -> None:
    log: list[str] = []
    modules = fake_gi()
    icon = tray.Tray(_actions(log), tray.load_strings(), modules)
    assert icon.start() is True and icon.available
    (indicator,) = FakeIndicator.created
    assert (indicator.app_id, indicator.title, indicator.status) == (
        "notecast",
        "Notecast",
        "active",
    )
    assert indicator.menu is not None and indicator.menu.shown
    labels = [item.label for item in indicator.menu.items]
    assert labels == ["Pokaż Notecast", "Mini radio", "Odtwórz / pauza", "", "Zakończ"]
    assert isinstance(indicator.menu.items[3], FakeSeparator)
    for item in indicator.menu.items:
        item.activate()
    assert log == ["show", "mini", "toggle", "quit"]
    # The watcher was asked for by name on the session bus.
    assert modules["bus"].calls[0][3:5] == ("NameHasOwner", ("(s)", (tray.WATCHER,)))


def test_no_watcher_means_no_tray() -> None:
    icon = tray.Tray(_actions([]), tray.load_strings(), fake_gi(watcher=False))
    assert icon.start() is False and not icon.available
    assert FakeIndicator.created == []


def test_missing_bindings_mean_no_tray(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> Any:
        raise ImportError("gi")

    monkeypatch.setattr(tray, "load_gi", missing)
    assert tray.Tray(_actions([]), {}).start() is False


def test_notify_prefers_libnotify() -> None:
    ran: list[Any] = []
    notifier = tray.Notifier(fake_gi(), which=lambda name: "/usr/bin/notify-send",
                             run=lambda *a, **k: ran.append(a))  # fmt: skip
    assert notifier.notify("Nagranie gotowe", "notatka, 1:12") == "libnotify"
    assert FakeNotification.shown == [("Nagranie gotowe", "notatka, 1:12", tray.ICON_NAME)]
    assert FakeNotification.hints["desktop-entry"] == ("s", "notecast")
    assert ran == []


def test_notify_falls_back_to_notify_send_then_to_the_log() -> None:
    ran: list[list[str]] = []
    modules = fake_gi()
    FakeNotification.fail = True
    notifier = tray.Notifier(modules, which=lambda name: f"/usr/bin/{name}",
                             run=lambda argv, **k: ran.append(argv))  # fmt: skip
    assert notifier.notify("Nagranie gotowe", "x, 0:05") == "notify-send"
    assert ran == [["/usr/bin/notify-send", "--app-name=Notecast",
                    f"--icon={tray.ICON_NAME}", "Nagranie gotowe", "x, 0:05"]]  # fmt: skip
    bare = tray.Notifier(None, which=lambda name: None)
    assert bare.notify("a", "b") == "none"

    def timeout(*args: Any, **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired("notify-send", 5)

    assert tray.Notifier(None, which=lambda n: "/x", run=timeout).notify("a", "b") == "none"


class Win:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.scripts: list[str] = []
        self.on_top = False

    def hide(self) -> None:
        self.calls.append("hide")

    def show(self) -> None:
        self.calls.append("show")

    def destroy(self) -> None:
        self.calls.append("destroy")

    def evaluate_js(self, script: str) -> None:
        self.scripts.append(script)


def _shell(close_to_tray: bool = True, mode: str = "transparent") -> app.Shell:
    settings = Settings(ui=UISettings(close_to_tray=close_to_tray))
    return app.Shell(Win(), Win(), mode, settings, tray.load_strings(), tray.Notifier(None))


def test_close_hides_to_the_tray_when_it_runs() -> None:
    shell = _shell()
    shell.tray_started(True)
    assert shell.on_main_closing() is False
    assert shell.main.calls == ["hide"] and not shell.quitting
    shell.tray_actions().show()  # "Pokaż" from the menu (on a helper thread)
    _until(lambda: shell.main.calls == ["hide", "show"])
    assert shell.mini.calls == ["hide"]


def test_close_quits_without_a_tray_or_when_set_to_quit() -> None:
    for tray_ready, close_to_tray in ((False, True), (True, False)):
        shell = _shell(close_to_tray)
        shell.tray_started(tray_ready)
        assert shell.on_main_closing() is True
        assert shell.quitting and shell.mini.calls == ["destroy"]
        assert shell.on_main_closing() is True  # the window's own close goes through


def test_page_close_button() -> None:
    hidden = _shell()
    hidden.tray_started(True)
    hidden.close_app()
    assert hidden.main.calls == ["hide"]
    quits = _shell()
    quits.close_app()
    _until(lambda: quits.main.calls == ["destroy"] and quits.mini.calls == ["destroy"])


def test_mini_close_from_the_window_manager_expands() -> None:
    shell = _shell()
    assert shell.on_mini_closing() is False
    assert shell.main.calls == ["show"]
    shell.quitting = True
    assert shell.on_mini_closing() is True


def test_finished_render_notifies(monkeypatch: pytest.MonkeyPatch) -> None:
    shell = _shell()
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(shell.notifier, "notify", lambda t, b: shown.append((t, b)) or "libnotify")
    shell.notify("render_done", {"name": "na-ekranie", "duration_s": 3})
    assert shown == []  # the main window shows it itself
    shell.tray_started(True)
    shell.on_main_closing()  # hidden to the tray
    shell.notify("render_done", {"name": "przyklad", "entry_id": "e", "duration_s": 72.4})
    shell.notify("transcribe_done", {"name": "x"})
    assert shown == [("Nagranie gotowe", "przyklad, 1:12")]


def _until(check: Callable[[], bool], timeout: float = 3.0) -> None:
    import time

    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)
