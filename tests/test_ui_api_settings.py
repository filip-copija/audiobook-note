"""Facade tests for Ustawienia, diagnostics, the cache, autostart and the mini radio relay."""

import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from notecast import config, doctor, library
from notecast.config import Settings, SyncSettings
from notecast.jobs import JobManager
from notecast.library import Library
from notecast.media_server import MediaServer
from notecast.paths import AppPaths
from notecast.tts import piper
from notecast.tts.base import TTSEngine
from notecast.tts.cache import LineCache, cache_key
from notecast.ui.api import Api, UiHooks, entry_resolver


class SampleEngine(TTSEngine):
    name = "edge"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []

    def available(self) -> bool:
        return True

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        self.calls.append((text, voice, rate_pct))
        out = out_dir / "sample.wav"
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(b"\x00\x10" * 2400)
        return out


CHECKS = [
    doctor.Check("ffmpeg", True, "ffmpeg 6.1.1"),
    doctor.Check("piper voices", False, "not downloaded: pl_PL-bass-high; …", False),
]


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def environ(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    # Also in the real environment, so nothing can reach the user's autostart folder.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    return {"XDG_CONFIG_HOME": str(tmp_path / "xdg-config")}


@pytest.fixture
def paths() -> AppPaths:
    return AppPaths.from_env().ensure()


@pytest.fixture
def jobs() -> Iterator[JobManager]:
    manager = JobManager()
    yield manager
    manager.shutdown()


@pytest.fixture
def events() -> list[tuple[str, Any]]:
    return []


@pytest.fixture
def hooks(events: list[tuple[str, Any]]) -> UiHooks:
    return UiHooks(
        window=lambda action: events.append(("window", action)),
        relay=lambda message: events.append(("relay", message)),
        settings_changed=lambda settings: events.append(("settings", settings)),
    )


@pytest.fixture
def engine() -> SampleEngine:
    return SampleEngine()


@pytest.fixture
def api(
    jobs: JobManager, paths: AppPaths, hooks: UiHooks, environ: dict[str, str], engine: SampleEngine
) -> Iterator[Api]:
    with MediaServer(entry_resolver(Library.open(Settings(), paths)),
                     sample_dir=paths.cache_dir / "samples") as media:  # fmt: skip
        yield Api(jobs=jobs, paths=paths, settings=Settings(), media=media, hooks=hooks,
                  environ=environ, tts_engine=engine, remotes=lambda: ["chmura", "dysk"],
                  checks=lambda p: CHECKS)  # fmt: skip


def _wait(api: Api, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        item = api.get_job(job_id)
        if item["status"] in ("done", "failed", "cancelled"):
            return item
        time.sleep(0.02)
    raise AssertionError("job did not finish")


# ---------------------------------------------------------------- settings


def test_get_settings(api: Api, paths: AppPaths) -> None:
    data = api.get_settings()
    assert data["tts"]["engine"] == "auto" and data["stt"]["language"] == "pl"
    assert data["ui"] == {"language": "auto", "close_to_tray": True, "mini_on_top": True,
                          "autostart": False}  # fmt: skip
    assert data["library"]["dir_in_use"] == str(paths.library_dir)


def test_save_settings_validates_saves_and_applies(api: Api, events: list[tuple[str, Any]]) -> None:
    patch = {
        "tts": {"engine": "piper", "rate_pct": 15, "paragraph_pause_s": 1, "m4b": True,
                "voice_female_piper": "pl_PL-gosia-medium"},
        "stt": {"model_cpu": "medium", "device": "cpu", "language": "auto"},
        "sync": {"remote": "chmura", "path": "Notecast/nagrania", "auto": True},
        "ui": {"close_to_tray": False, "mini_on_top": False},
    }  # fmt: skip
    result = api.save_settings(patch)
    assert result["ok"]
    stored = config.load()
    assert (stored.tts.engine, stored.tts.rate_pct, stored.tts.m4b) == ("piper", 15, True)
    assert stored.tts.paragraph_pause_s == 1.0 and isinstance(stored.tts.paragraph_pause_s, float)
    assert (stored.stt.model_cpu, stored.stt.device, stored.stt.language) == (
        "medium", "cpu", "auto",
    )  # fmt: skip
    assert stored.sync == SyncSettings(remote="chmura", path="Notecast/nagrania", auto=True)
    assert (stored.ui.close_to_tray, stored.ui.mini_on_top) == (False, False)
    assert result["settings"]["tts"]["engine"] == "piper"
    assert api.lamp()["engine"] == "piper"  # applied to the running facade
    assert events[-1] == ("settings", stored)


@pytest.mark.parametrize(
    ("patch", "key"),
    [
        ({"tts": {"engine": "azure"}}, "tts.engine"),
        ({"tts": {"rate_pct": 500}}, "tts.rate_pct"),
        ({"tts": {"rate_pct": 1.5}}, "tts.rate_pct"),
        ({"tts": {"chapter_pause_s": -1}}, "tts.chapter_pause_s"),
        ({"tts": {"m4b": "tak"}}, "tts.m4b"),
        ({"tts": {"voice_male_edge": "pl_PL-bass-high"}}, "tts.voice_male_edge"),
        ({"stt": {"device": "tpu"}}, "stt.device"),
        ({"stt": {"engine": "azure"}}, "stt.engine"),
        ({"sync": {"remote": "a/b"}}, "sync.remote"),
        ({"sync": {"path": "../poza"}}, "sync.path"),
        ({"library": {"dir": "/tmp/x"}}, "library"),
        ({"ui": {"language": "en"}}, "ui.language"),
        ({"nowa": {}}, "nowa"),
        ([], "(patch)"),
    ],
)
def test_invalid_setting_is_refused_and_nothing_saved(api: Api, patch: Any, key: str) -> None:
    assert api.save_settings(patch) == {"error": {"kind": "invalid_setting", "key": key}}
    assert config.load() == Settings()


def test_autostart_file_written_and_removed(api: Api, tmp_path: Path) -> None:
    desktop = tmp_path / "xdg-config" / "autostart" / "notecast.desktop"
    assert api.set_autostart(True) == {"ok": True, "enabled": True}
    text = desktop.read_text(encoding="utf-8")
    assert "Exec=" in text and text.rstrip().splitlines()[0] != "" and " gui" in text
    assert config.load().ui.autostart is True and api.get_settings()["ui"]["autostart"] is True
    assert api.save_settings({"ui": {"autostart": False}})["ok"]
    assert not desktop.exists() and config.load().ui.autostart is False


def test_voices_and_sample(
    api: Api, engine: SampleEngine, paths: AppPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        piper, "voice_present", lambda voice, paths=None: voice.endswith("gosia-medium")
    )
    data = api.voices()
    assert [v["name"] for v in data["edge"]] == ["Zofia", "Marek"]
    assert {v["id"]: v["present"] for v in data["piper"]}["pl_PL-gosia-medium"] is True
    assert api.voice_sample("edge", "pl_PL-gosia-medium", 0)["error"]["field"] == "voice"
    assert api.voice_sample("azure", "x", 0)["error"]["field"] == "engine"
    assert api.voice_sample("edge", "pl-PL-MarekNeural", 300)["error"]["field"] == "rate"
    done = _wait(api, api.voice_sample("edge", "pl-PL-MarekNeural", 10)["job_id"])
    assert done["job_kind"] == "sample" and done["url"].endswith(
        "/sample/edge-pl-pl-marekneural-%2B10.wav"
    )
    assert (paths.cache_dir / "samples" / "edge-pl-pl-marekneural-+10.wav").is_file()
    assert len(engine.calls) == 1 and engine.calls[0][1:] == ("pl-PL-MarekNeural", 10)
    _wait(api, api.voice_sample("edge", "pl-PL-MarekNeural", 10)["job_id"])
    assert len(engine.calls) == 1  # the same sample is reused


def test_remotes(api: Api, jobs: JobManager, paths: AppPaths) -> None:
    assert api.remotes() == {"remotes": ["chmura", "dysk"], "current": ""}
    from notecast import sync

    def missing() -> list[str]:
        raise sync.RcloneNotFound("rclone")

    other = Api(jobs=jobs, paths=paths, settings=Settings(), remotes=missing)
    assert other.remotes()["error"]["kind"] == "no_rclone"


def test_move_library(api: Api, hooks: UiHooks, paths: AppPaths, tmp_path: Path) -> None:
    lib = Library.open()
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"dzwiek")
    entry = lib.add_entry("tts", "Notatka", audio, duration_s=1.0, engine="edge")
    assert api.choose_library_dir() == {"cancelled": True}
    target = tmp_path / "Nowe nagrania"
    hooks.choose_folder = lambda: str(target)
    assert api.choose_library_dir() == {"path": str(target.resolve()), "entries": 1}
    assert api.move_library("wzgledna")["error"]["kind"] == "bad_folder"
    clash = tmp_path / "zajete"
    (clash / entry.dir.name).mkdir(parents=True)
    assert api.move_library(str(clash))["error"]["kind"] == "bad_folder"
    done = _wait(api, api.move_library(str(target))["job_id"])
    assert (done["moved"], done["library_dir"]) == (1, str(target.resolve()))
    assert config.load().library.dir == str(target.resolve())
    assert api.get_settings()["library"]["dir_in_use"] == str(target.resolve())
    assert Library.open().get(entry.id).audio_path.read_bytes() == b"dzwiek"
    assert api.list_items()[0]["id"] == entry.id


def test_doctor_rows_and_action(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    data = api.doctor()
    assert [(c["name"], c["ok"]) for c in data["checks"]] == [
        ("ffmpeg", True),
        ("piper voices", False),
    ]
    assert data["checks"][1]["action"] == "download_piper" and "action" not in data["checks"][0]
    assert "ffmpeg" in data["raw"] and "WARN" in data["raw"]
    downloaded: list[str] = []
    monkeypatch.setattr(piper, "voice_present", lambda voice, paths=None: voice in downloaded)
    monkeypatch.setattr(piper, "download_voice", lambda voice, paths=None: downloaded.append(voice))
    done = _wait(api, api.doctor_action("download_piper")["job_id"])
    assert done["status"] == "done" and downloaded == ["pl_PL-gosia-medium", "pl_PL-bass-high"]
    assert api.doctor_action("rm -rf")["error"]["kind"] == "unknown_action"


def test_cache_info_and_clear(api: Api, paths: AppPaths, tmp_path: Path) -> None:
    cache = LineCache.default(paths)
    source = tmp_path / "line.mp3"
    source.write_bytes(b"1234567")
    cache.put(cache_key("edge", "v", 0, "tekst"), source)
    assert api.cache_info() == {"bytes": 7}
    assert api.clear_cache() == {"ok": True, "freed": 7}
    assert api.cache_info() == {"bytes": 0}


def test_clear_cache_refuses_while_a_job_runs(api: Api, jobs: JobManager) -> None:
    import threading

    gate = threading.Event()
    job_id = jobs.submit("t", lambda ctx: gate.wait(5))
    try:
        assert api.clear_cache()["error"]["kind"] == "busy"
    finally:
        gate.set()
        jobs.wait(job_id, timeout=5)


def test_open_log(api: Api, jobs: JobManager, paths: AppPaths) -> None:
    opened: list[Path] = []
    other = Api(jobs=jobs, paths=paths, settings=Settings(), opener=opened.append)
    assert other.open_log()["error"]["kind"] == "not_found"
    log = paths.log_dir / "notecast.log"
    log.write_text("wpis\n", encoding="utf-8")
    assert other.open_log() == {"ok": True} and opened == [log]


# ---------------------------------------------------------------- mini radio relay


def test_now_playing_follows_player_state(api: Api) -> None:
    assert api.now_playing()["player"] is None
    state = {"entry_id": "e1", "name": "przyklad", "playing": True, "position_s": 10.0,
             "duration_s": 72.0, "peaks_url": "http://127.0.0.1:1/t/entry/e1/peaks.json",
             "evil": "<script>"}  # fmt: skip
    assert api.player_state(state) == {"ok": True}
    time.sleep(0.2)
    player = api.now_playing()["player"]
    assert player["entry_id"] == "e1" and "evil" not in player
    assert 10.15 <= player["position_s"] < 11.0  # advanced while playing
    api.player_state({**state, "rate": 2, "position_s": 10.0})
    time.sleep(0.2)
    assert 10.35 <= api.now_playing()["player"]["position_s"] < 11.5  # twice as fast
    api.player_state({**state, "playing": False, "position_s": 30})
    assert api.now_playing()["player"]["position_s"] == 30.0
    api.player_state(None)
    assert api.now_playing()["player"] is None
    assert api.now_playing()["on_top"] is True


def test_player_commands_are_relayed(api: Api, events: list[tuple[str, Any]]) -> None:
    assert api.player_command("toggle") == {"ok": True}
    assert api.player_command("seek", -10) == {"ok": True}
    assert api.player_command("expand") == {"ok": True}
    assert api.player_command("close") == {"ok": True}
    assert api.player_command("quit") == {"ok": True}
    assert api.show_mini() == {"ok": True}
    assert events == [
        ("relay", {"cmd": "toggle"}),
        ("relay", {"cmd": "seek", "value": -10.0}),
        ("window", "expand"),
        ("window", "hide_mini"),
        ("window", "quit"),
        ("window", "mini"),
    ]
    assert api.player_command("seek", "nan")["error"]["kind"] == "invalid"
    assert api.player_command("format")["error"]["kind"] == "unknown_command"


def test_commands_without_a_window(jobs: JobManager, paths: AppPaths) -> None:
    bare = Api(jobs=jobs, paths=paths, settings=Settings())
    assert bare.player_command("toggle")["error"]["kind"] == "no_window"
    assert bare.show_mini()["error"]["kind"] == "no_window"


def test_now_playing_reports_a_running_render(
    jobs: JobManager, paths: AppPaths, tmp_path: Path
) -> None:
    import threading

    from test_ui_api import EXAMPLE, ToneEngine, _script

    gate = threading.Event()
    api = Api(jobs=jobs, paths=paths, settings=Settings(), reachable=lambda: True,
              tts_engine=ToneEngine(lambda call: gate.wait(5) if call == 3 else None))  # fmt: skip
    job_id = api.generate(str(_script(tmp_path, EXAMPLE.read_text(encoding="utf-8"))))["job_id"]
    deadline = time.monotonic() + 10
    job = None
    while time.monotonic() < deadline and not (job and job["line"] == 3):
        job = api.now_playing()["job"]
        time.sleep(0.02)
    assert job is not None and job["id"] == job_id and job["lines_total"] == 6
    gate.set()
    jobs.wait(job_id, timeout=30)
    assert api.now_playing()["job"] is None
