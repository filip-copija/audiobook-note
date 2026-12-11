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
        self.events = types.SimpleNamespace(loaded=FakeEvent(), closing=FakeEvent())
        self.dom = types.SimpleNamespace(
            document=types.SimpleNamespace(events=types.SimpleNamespace(drop=FakeEvent()))
        )
        self.exposed: list[Callable[..., Any]] = []
        self.scripts: list[str] = []
        self.destroyed = False
        self.visible = not options.get("hidden", False)
        self.on_top = options.get("on_top", False)

    def expose(self, *functions: Callable[..., Any]) -> None:
        self.exposed.extend(functions)

    def evaluate_js(self, script: str) -> None:
        self.scripts.append(script)

    def destroy(self) -> None:
        self.destroyed = True

    def hide(self) -> None:
        self.visible = False

    def show(self) -> None:
        self.visible = True

    def create_file_dialog(self, *args: Any, **kwargs: Any) -> tuple[str, ...]:
        return (str(EXAMPLE),)


@pytest.fixture
def fake_webview(monkeypatch: pytest.MonkeyPatch) -> Iterator[types.SimpleNamespace]:
    record = types.SimpleNamespace(windows=[], started=0)

    def create_window(title: str, url: str, **options: Any) -> FakeWindow:
        window = FakeWindow(title, url, **options)
        record.windows.append(window)
        return window

    def start(func: Callable[[], None] | None = None, **kwargs: Any) -> None:
        record.started += 1
        record.start_kwargs = kwargs
        if func is not None:
            func()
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
    webview.FileDialog = types.SimpleNamespace(OPEN=10, FOLDER=20, SAVE=30)  # type: ignore[attr-defined]
    dom = types.ModuleType("webview.dom")
    dom.DOMEventHandler = DOMEventHandler  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "webview", webview)
    monkeypatch.setitem(sys.modules, "webview.dom", dom)
    monkeypatch.setenv(app.WINDOW_ENV, "framed")
    record.module = webview
    record.gi = None

    def load_gi() -> Any:
        if record.gi is None:
            raise ImportError("no gi in tests")
        return record.gi

    monkeypatch.setattr(app.tray, "load_gi", load_gi)
    yield record


def test_run_app_wires_window_api_drop_and_shutdown(fake_webview: types.SimpleNamespace) -> None:
    assert app.run_app(EXAMPLE) == 0
    assert fake_webview.started == 1 and fake_webview.start_kwargs == {"private_mode": True}
    assert fake_webview.module.settings["DRAG_REGION_DIRECT_TARGET_ONLY"] is True
    window, mini = fake_webview.windows
    assert mini.url.endswith("ui/web/mini.html") and Path(mini.url).is_file()
    assert mini.options["js_api"] is window.options["js_api"]
    assert mini.options["hidden"] is True and mini.options["on_top"] is False  # framed mode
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
    close_app()  # no tray in this run: the × quits
    assert not window.destroyed  # the call returns to the page first
    deadline = time.monotonic() + 3
    while not (window.destroyed and mini.destroyed) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert window.destroyed and mini.destroyed
    # The lock is free again once the window is gone.
    with instance_lock(AppPaths.from_env().data_dir / app.LOCK_FILE_NAME):
        pass


def test_mini_window_options() -> None:
    on_top = app.mini_window_options("transparent", True)
    assert (on_top["width"], on_top["height"]) == (340, 130)
    assert on_top["frameless"] and on_top["transparent"] and on_top["on_top"]
    assert on_top["hidden"] is True and on_top["easy_drag"] is False
    assert app.mini_window_options("transparent", False)["on_top"] is False
    framed = app.mini_window_options("framed", True)
    assert not framed["frameless"] and not framed["transparent"] and framed["on_top"] is False


def _run_with(fake_webview: types.SimpleNamespace, check: Callable[..., None]) -> None:
    """Runs the app with the fake toolkit; ``check(main, mini, api)`` runs inside start()."""
    real_start = fake_webview.module.start

    def start(func: Callable[[], None] | None = None, **kwargs: Any) -> None:
        real_start(func, **kwargs)
        main, mini = fake_webview.windows
        check(main, mini, main.options["js_api"])
        mini.destroy()
        main.destroy()

    fake_webview.module.start = start
    assert app.run_app() == 0


def test_mini_relay_and_window_actions(fake_webview: types.SimpleNamespace) -> None:
    def check(main: FakeWindow, mini: FakeWindow, api: Api) -> None:
        assert api.show_mini() == {"ok": True}
        assert (main.visible, mini.visible) == (False, True)
        api.player_state({"entry_id": "e1", "name": "a.mp3", "playing": True, "position_s": 5,
                          "duration_s": 60})  # fmt: skip
        assert api.now_playing()["player"]["entry_id"] == "e1"
        assert api.now_playing()["window_mode"] == "framed"
        assert api.player_command("toggle") == {"ok": True}
        assert api.player_command("seek", 10) == {"ok": True}
        assert main.scripts == [
            'window.NotecastUI && window.NotecastUI.command({"cmd": "toggle"})',
            'window.NotecastUI && window.NotecastUI.command({"cmd": "seek", "value": 10.0})',
        ]
        assert api.player_command("expand") == {"ok": True}
        assert (main.visible, mini.visible) == (True, False)
        # Without a tray, hiding the mini radio while the main window is hidden shows it again.
        api.show_mini()
        api.player_command("close")
        assert (main.visible, mini.visible) == (True, False)

    _run_with(fake_webview, check)


def test_mini_on_top_follows_the_setting_in_transparent_mode(
    fake_webview: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(app.WINDOW_ENV, "transparent")

    def check(main: FakeWindow, mini: FakeWindow, api: Api) -> None:
        assert mini.options["on_top"] is True and mini.options["frameless"] is True
        assert api.save_settings({"ui": {"mini_on_top": False}})["ok"]
        assert mini.on_top is False
        assert api.save_settings({"ui": {"mini_on_top": True}})["ok"]
        assert mini.on_top is True

    _run_with(fake_webview, check)


def test_dropped_recording_goes_to_transcribe(
    fake_webview: types.SimpleNamespace, tmp_path: Path
) -> None:
    import subprocess

    recording = tmp_path / "notatka.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", str(recording)],
                   check=True)  # fmt: skip

    def check(main: FakeWindow, mini: FakeWindow, api: Api) -> None:
        (handler,) = main.dom.document.events.drop.handlers
        handler.callback({"dataTransfer": {"files": [{"pywebviewFullPath": str(recording)}]}})
        (script,) = main.scripts
        prefix = "window.NotecastUI && window.NotecastUI.media("
        assert script.startswith(prefix)
        info = json.loads(script[len(prefix) : -1])
        assert info["kind"] == "media" and info["name"] == "notatka"

    _run_with(fake_webview, check)


def test_tray_starts_on_the_gtk_loop_and_close_hides(fake_webview: types.SimpleNamespace) -> None:
    from test_ui_tray import FakeIndicator, fake_gi

    fake_webview.gi = fake_gi()

    def check(main: FakeWindow, mini: FakeWindow, api: Api) -> None:
        (indicator,) = FakeIndicator.created
        assert indicator.status == "active"
        (closing,) = main.events.closing.handlers
        assert closing() is False and main.visible is False  # hidden, not closed
        show = indicator.menu.items[0]
        show.activate()  # "Pokaż Notecast"
        deadline = time.monotonic() + 3
        while not main.visible and time.monotonic() < deadline:
            time.sleep(0.02)
        assert main.visible
        assert api.save_settings({"ui": {"close_to_tray": False}})["ok"]
        assert closing() is True and mini.destroyed  # now closing quits

    _run_with(fake_webview, check)


def test_moved_library_still_plays_through_the_media_server(
    fake_webview: types.SimpleNamespace, tmp_path: Path
) -> None:
    import urllib.request

    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"dzwiek")
    with library.Library.open() as lib:
        entry = lib.add_entry("tts", "Notatka", audio, duration_s=1.0, engine="edge")
    target = tmp_path / "przeniesione"

    def check(main: FakeWindow, mini: FakeWindow, api: Api) -> None:
        job_id = api.move_library(str(target))["job_id"]
        deadline = time.monotonic() + 10
        while api.get_job(job_id)["status"] not in ("done", "failed", "cancelled"):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert api.get_job(job_id)["status"] == "done"
        with urllib.request.urlopen(api.get_entry(entry.id)["audio_url"]) as response:
            assert response.read() == b"dzwiek"

    _run_with(fake_webview, check)
