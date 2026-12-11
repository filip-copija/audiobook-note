import json
import sys
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from notecast import library
from notecast.jobs import instance_lock
from notecast.paths import AppPaths
from notecast.ui import app
from notecast.ui.api import Api

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "skill" / "audiobook-note" / "references"
    / "przyklad_scenariusza.txt"
)  # fmt: skip


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


def _probe(backend: str, composited: bool = True, rgba: bool = True) -> Callable[[], Any]:
    return lambda: app.DisplayInfo(backend, composited, rgba)


@pytest.mark.parametrize(
    ("probe", "mode"),
    [
        (_probe("x11"), "transparent"),
        (_probe("wayland"), "framed"),
        (_probe("x11", composited=False), "framed"),
        (_probe("x11", rgba=False), "framed"),
        (_probe("win32", False, False), "framed"),
    ],
)
def test_window_mode_from_the_display(probe: Callable[[], Any], mode: str) -> None:
    chosen, reason = app.choose_window_mode({}, probe)
    assert chosen == mode and reason


@pytest.mark.parametrize("value", ["transparent", "framed", " Framed "])
def test_window_mode_env_override_wins(value: str) -> None:
    chosen, reason = app.choose_window_mode({app.WINDOW_ENV: value}, _probe("wayland"))
    assert chosen == value.strip().lower() and app.WINDOW_ENV in reason


def test_bad_override_is_ignored_and_probe_failure_falls_back() -> None:
    assert app.choose_window_mode({app.WINDOW_ENV: "round"}, _probe("x11"))[0] == "transparent"

    def broken() -> Any:
        raise ValueError("no display")

    mode, reason = app.choose_window_mode({}, broken)
    assert mode == "framed" and "no display" in reason


def test_window_options() -> None:
    transparent = app.window_options("transparent")
    assert transparent["frameless"] and transparent["transparent"]
    assert (transparent["width"], transparent["height"]) == (780, 560)
    assert transparent["easy_drag"] is False and transparent["resizable"] is False
    framed = app.window_options("framed")
    assert not framed["frameless"] and not framed["transparent"]


def test_second_instance_prints_already_running(capsys: pytest.CaptureFixture[str]) -> None:
    paths = AppPaths.from_env().ensure()
    with instance_lock(paths.data_dir / app.LOCK_FILE_NAME):
        assert app.run_app(paths=paths) == 1
    assert capsys.readouterr().err.strip() == "Notecast już działa"


class FakeEvent:
    def __init__(self) -> None:
        self.handlers: list[Callable[..., Any]] = []

    def __iadd__(self, handler: Callable[..., Any]) -> "FakeEvent":
        self.handlers.append(handler)
        return self


class FakeWindow:
    def __init__(self, title: str, url: str, **options: Any) -> None:
        self.title, self.url, self.options = title, url, options
        self.events = types.SimpleNamespace(loaded=FakeEvent())
        self.dom = types.SimpleNamespace(
            document=types.SimpleNamespace(events=types.SimpleNamespace(drop=FakeEvent()))
        )
        self.exposed: list[Callable[..., Any]] = []
        self.scripts: list[str] = []
        self.destroyed = False

    def expose(self, *functions: Callable[..., Any]) -> None:
        self.exposed.extend(functions)

    def evaluate_js(self, script: str) -> None:
        self.scripts.append(script)

    def destroy(self) -> None:
        self.destroyed = True

    def create_file_dialog(self, *args: Any, **kwargs: Any) -> tuple[str, ...]:
        return (str(EXAMPLE),)


@pytest.fixture
def fake_webview(monkeypatch: pytest.MonkeyPatch) -> Iterator[types.SimpleNamespace]:
    record = types.SimpleNamespace(windows=[], started=0)

    def create_window(title: str, url: str, **options: Any) -> FakeWindow:
        window = FakeWindow(title, url, **options)
        record.windows.append(window)
        return window

    def start(**kwargs: Any) -> None:
        record.started += 1
        record.start_kwargs = kwargs
        window = record.windows[0]
        for handler in window.events.loaded.handlers:
            handler()
            handler()  # a second load must not add a second drop handler

    class DOMEventHandler:
        def __init__(self, callback: Callable[..., Any], prevent_default: bool = False) -> None:
            self.callback, self.prevent_default = callback, prevent_default

    webview = types.ModuleType("webview")
    webview.settings = {"DRAG_REGION_DIRECT_TARGET_ONLY": False}  # type: ignore[attr-defined]
    webview.create_window = create_window  # type: ignore[attr-defined]
    webview.start = start  # type: ignore[attr-defined]
    webview.FileDialog = types.SimpleNamespace(OPEN=10)  # type: ignore[attr-defined]
    dom = types.ModuleType("webview.dom")
    dom.DOMEventHandler = DOMEventHandler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setitem(sys.modules, "webview.dom", dom)
    monkeypatch.setenv(app.WINDOW_ENV, "framed")
    record.module = webview
    yield record


def test_run_app_wires_window_api_drop_and_shutdown(fake_webview: types.SimpleNamespace) -> None:
    assert app.run_app(EXAMPLE) == 0
    assert fake_webview.started == 1 and fake_webview.start_kwargs == {"private_mode": True}
    assert fake_webview.module.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] is True
    (window,) = fake_webview.windows
    assert window.title == "Notecast" and window.url.endswith("ui/web/index.html")
    assert Path(window.url).is_file()
    assert window.options["frameless"] is False and window.options["width"] == 780
    api = window.options["js_api"]
    assert isinstance(api, Api)
    state = api.app_state()
    assert state["window_mode"] == "framed" and state["start_file"] == str(EXAMPLE)
    assert api.open_script_dialog()["kind"] == "preview"  # the native dialog path

    (handler,) = window.dom.document.events.drop.handlers
    assert handler.prevent_default
    handler.callback(
        {"dataTransfer": {"files": [{"name": "x.txt", "pywebviewFullPath": str(EXAMPLE)}]}}
    )
    (script,) = window.scripts
    assert script.startswith("window.NotecastUI && window.NotecastUI.loaded(")
    pushed = json.loads(script[len("window.NotecastUI && window.NotecastUI.loaded(") : -1])
    assert pushed["kind"] == "preview" and pushed["path"] == str(EXAMPLE)

    handler.callback({"dataTransfer": {"files": [{"name": "x.txt"}]}})  # no full path: ignored
    assert len(window.scripts) == 1
    (close_app,) = window.exposed
    close_app()
    assert not window.destroyed  # the call returns to the page first
    deadline = time.monotonic() + 3
    while not window.destroyed and time.monotonic() < deadline:
        time.sleep(0.05)
    assert window.destroyed
    # The lock is free again once the window is gone.
    with instance_lock(AppPaths.from_env().data_dir / app.LOCK_FILE_NAME):
        pass
