import http.client
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from notecast import library
from notecast.config import Settings
from notecast.jobs import JobManager
from notecast.library import Library
from notecast.media_server import MediaServer
from notecast.paths import AppPaths
from notecast.tts.base import TTSEngine
from notecast.ui.api import PASTED_DIR, Api, entry_resolver

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "skill" / "audiobook-note" / "references" / "przyklad_scenariusza.txt"
BROKEN = """# TYTUL: Notatki z konferencji
# GLOSY: L=zenski

L: Dwa dni wykładów.
[ROZDZIAŁ: Ataki]
B: Pytanie z sali.
[PAUZA: 1,5]
L: Koniec.
"""


class ToneEngine(TTSEngine):
    """0.3 s of a quiet square wave per line; an optional hook runs on every call."""

    name = "edge"

    def __init__(self, on_call: Callable[[int], None] | None = None) -> None:
        self.calls = 0
        self.on_call = on_call

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        self.calls += 1
        if self.on_call:
            self.on_call(self.calls)
        out = out_dir / f"tone-{self.calls}-{time.monotonic_ns()}.wav"
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes((bytes([0, 9]) * 27 + bytes([0, 247]) * 27) * 133)
        return out

    def available(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def paths(tmp_path: Path) -> AppPaths:
    return AppPaths.from_env().ensure()


@pytest.fixture
def jobs() -> Iterator[JobManager]:
    manager = JobManager()
    yield manager
    manager.shutdown()


@pytest.fixture
def engine() -> ToneEngine:
    return ToneEngine()


@pytest.fixture
def media(paths: AppPaths) -> Iterator[MediaServer]:
    with MediaServer(entry_resolver(Library.open(Settings(), paths))) as server:
        yield server


@pytest.fixture
def api(jobs: JobManager, paths: AppPaths, engine: ToneEngine, media: MediaServer) -> Api:
    return Api(
        jobs=jobs,
        paths=paths,
        settings=Settings(),
        media=media,
        reachable=lambda: True,
        tts_engine=engine,
        window_mode="transparent",
    )


def _script(tmp_path: Path, text: str, name: str = "skrypt.txt") -> Path:
    path = tmp_path / "in" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _wait_job(api: Api, job_id: str, timeout: float = 60) -> list[dict[str, Any]]:
    seen = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        item = api.get_job(job_id)
        seen.append(item)
        if item["status"] in ("done", "failed", "cancelled"):
            return seen
        time.sleep(0.02)
    raise AssertionError(f"job did not finish: {seen[-1]}")


def test_facade_module_needs_no_window_toolkit() -> None:
    code = "import sys, notecast.ui.api; print('webview' in sys.modules, 'gi' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_public_surface_is_only_the_js_api(api: Api) -> None:
    public = sorted(name for name in dir(api) if not name.startswith("_"))
    assert public == [
        "accept_candidate", "app_state", "cache_info", "cancel_job", "choose_library_dir",
        "clear_cache", "delete_entry", "discard_candidate", "dismiss_item", "doctor",
        "doctor_action", "export_entry", "export_transcript", "generate", "get_entry", "get_job",
        "get_settings", "get_verify", "lamp", "list_items", "load_media", "load_script",
        "load_text", "mark_opened", "move_library", "now_playing", "open_in_editor", "open_log",
        "open_script_dialog", "player_command", "player_state", "regenerate_lines",
        "reload_script", "remotes", "rename_entry", "save_settings", "set_autostart",
        "set_position", "show_in_folder", "show_mini", "transcribe", "transcribe_dialog",
        "upload_entry", "verify_entry", "voice_sample", "voices", "whisper_models",
    ]  # fmt: skip


def test_app_state(api: Api, paths: AppPaths) -> None:
    state = api.app_state()
    assert state["window_mode"] == "transparent"
    assert state["library_dir"] == str(paths.library_dir)
    assert state["lamp"] == {"online": True, "engine": "edge"}
    assert state["jobs_active"] == 0 and state["start_file"] is None


def test_start_file_is_handed_out_once(jobs: JobManager, paths: AppPaths) -> None:
    api = Api(jobs=jobs, paths=paths, settings=Settings(), start_file=EXAMPLE, reachable=bool)
    assert api.app_state()["start_file"] == str(EXAMPLE)
    assert api.app_state()["start_file"] is None


def test_lamp_offline_picks_piper(jobs: JobManager, paths: AppPaths) -> None:
    api = Api(jobs=jobs, paths=paths, settings=Settings(), reachable=lambda: False)
    assert api.lamp(True) == {"online": False, "engine": "piper"}


def test_load_example_gives_a_preview(api: Api) -> None:
    preview = api.load_script(str(EXAMPLE))
    assert preview["kind"] == "preview"
    assert preview["name"] == "przyklad_scenariusza" and preview["ext"] == "txt"
    assert preview["title"] == "Przykład – RSA i krzywe eliptyczne"
    assert preview["lines_total"] == 6
    assert preview["chapters"] == ["RSA i krzywe eliptyczne"]
    assert preview["words"] > 100 and preview["eta_s"] > 40


def test_broken_script_lists_every_issue_with_its_source(api: Api, tmp_path: Path) -> None:
    item = api.load_script(str(_script(tmp_path, BROKEN, "notatki.txt")))
    assert item["kind"] == "problem" and item["name"] == "notatki"
    assert item["problems"] == [
        {
            "line": 5,
            "code": "tag_diacritics",
            "params": {"tag": "ROZDZIAŁ", "expected": "ROZDZIAL"},
        },
        {"line": 6, "code": "speaker_unknown", "params": {"speaker": "B"}},
        {"line": 7, "code": "pause_comma", "params": {"value": "1,5", "fixed": "1.5"}},
    ]
    assert item["source"] == BROKEN.splitlines()
    # The problem joins the list, once, even when the file is loaded again.
    api.load_script(item["path"])
    assert [i["id"] for i in api.list_items() if i["kind"] == "problem"] == [item["id"]]


def test_unreadable_file_is_an_error_not_an_exception(api: Api, tmp_path: Path) -> None:
    result = api.load_script(str(tmp_path / "missing.txt"))
    assert result["error"]["kind"] == "unreadable" and result["error"]["name"] == "missing.txt"


def test_reload_after_fix_turns_the_problem_into_a_preview(api: Api, tmp_path: Path) -> None:
    path = _script(tmp_path, BROKEN)
    item = api.load_script(str(path))
    path.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    preview = api.reload_script(item["id"])
    assert preview["kind"] == "preview"
    assert not [i for i in api.list_items() if i["kind"] == "problem"]


def test_paste_saves_the_text_unchanged_under_cache(api: Api, paths: AppPaths) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    preview = api.load_text(text)
    saved = Path(preview["path"])
    assert saved.parent == (paths.cache_dir / PASTED_DIR).resolve()
    assert saved.name == "przyklad-rsa-i-krzywe-eliptyczne.txt"
    assert saved.read_text(encoding="utf-8") == text
    assert Path(api.load_text(text)["path"]).name == "przyklad-rsa-i-krzywe-eliptyczne-2.txt"


def test_paste_of_broken_text_gives_a_problem(api: Api) -> None:
    item = api.load_text("bez nagłówka\nL: tekst\n")
    assert item["kind"] == "problem" and item["name"] == "wklejony-skrypt"
    assert {p["code"] for p in item["problems"]} >= {"title_missing", "line_unknown"}


def test_dialog_delegates_to_the_window(jobs: JobManager, paths: AppPaths) -> None:
    picks = iter([str(EXAMPLE), None])
    api = Api(jobs=jobs, paths=paths, settings=Settings(), choose_file=lambda: next(picks))
    assert api.open_script_dialog()["kind"] == "preview"
    assert api.open_script_dialog() == {"cancelled": True}


def test_open_in_editor_only_for_loaded_scripts(
    jobs: JobManager, paths: AppPaths, tmp_path: Path
) -> None:
    opened: list[Path] = []
    api = Api(jobs=jobs, paths=paths, settings=Settings(), opener=opened.append)
    path = _script(tmp_path, BROKEN)
    assert api.open_in_editor(str(path))["error"]["kind"] == "not_found"
    api.load_script(str(path))
    assert api.open_in_editor(str(path)) == {"ok": True}
    assert opened == [path.resolve()]


def test_generate_refuses_a_broken_script(api: Api, tmp_path: Path, jobs: JobManager) -> None:
    result = api.generate(str(_script(tmp_path, BROKEN)))
    assert result["kind"] == "problem" and "job_id" not in result
    assert jobs.list() == []


def test_generate_progress_done_and_fresh_entry(api: Api, tmp_path: Path) -> None:
    path = _script(tmp_path, EXAMPLE.read_text(encoding="utf-8"), "przyklad.txt")
    started = api.generate(str(path))
    assert started["item"]["kind"] == "job" and started["item"]["lines_total"] == 6
    seen = _wait_job(api, started["job_id"])
    running = [s for s in seen if s["status"] == "running" and s["line"]]
    assert running, "no progress data seen"
    assert all(s["lines_total"] == 6 and 0 <= s["cached"] <= 6 for s in running)
    done = seen[-1]
    assert done["status"] == "done" and done["entry_id"]

    items = api.list_items()
    entry = next(i for i in items if i["id"] == done["entry_id"])
    assert entry["kind"] == "tts" and entry["fresh"] is True
    assert entry["name"] == "przyklad" and entry["ext"] == "mp3"
    assert entry["engine"] == "Edge" and entry["voice"] == "Marek"
    assert entry["chapter_count"] == 1
    assert not [i for i in items if i["kind"] == "job"]  # a finished job leaves the list


def test_second_run_reports_cached_lines(api: Api, tmp_path: Path) -> None:
    path = _script(tmp_path, EXAMPLE.read_text(encoding="utf-8"))
    _wait_job(api, api.generate(str(path))["job_id"])
    seen = _wait_job(api, api.generate(str(path))["job_id"])
    assert max(s["cached"] for s in seen if s["status"] == "running") == 6


def test_cancel_job_leaves_no_entry(
    jobs: JobManager, paths: AppPaths, tmp_path: Path, media: MediaServer
) -> None:
    holder: dict[str, Any] = {}

    def cancel_on_second(call: int) -> None:
        if call == 2:
            holder["api"].cancel_job(holder["job"])  # facade call from the job thread

    api = Api(jobs=jobs, paths=paths, settings=Settings(), media=media, reachable=lambda: True,
              tts_engine=ToneEngine(cancel_on_second))  # fmt: skip
    holder["api"] = api
    started = api.generate(str(_script(tmp_path, EXAMPLE.read_text(encoding="utf-8"))))
    holder["job"] = started["job_id"]
    assert _wait_job(api, started["job_id"])[-1]["status"] == "cancelled"
    assert api.list_items() == []
    assert api.cancel_job("nope")["error"]["kind"] == "not_found"


def _generated_entry(api: Api, tmp_path: Path) -> str:
    path = _script(tmp_path, EXAMPLE.read_text(encoding="utf-8"))
    entry_id: str = _wait_job(api, api.generate(str(path))["job_id"])[-1]["entry_id"]
    return entry_id


def test_get_entry_text_items_follow_line_starts(api: Api, tmp_path: Path) -> None:
    entry_id = _generated_entry(api, tmp_path)
    data = api.get_entry(entry_id)
    stored = dict(Library.open().get(entry_id).line_starts)
    utterances = [t for t in data["text"] if t["type"] == "utterance"]
    assert [(t["line_no"], t["start_s"]) for t in utterances] == [
        (line, round(start, 3)) for line, start in stored.items()
    ]
    assert data["text"][0] == {"type": "title", "text": "Przykład – RSA i krzywe eliptyczne"}
    chapter = next(t for t in data["text"] if t["type"] == "chapter")
    assert chapter["start_s"] == utterances[1]["start_s"]  # the mark sits on the next line
    assert data["chapters"] == [{"title": "RSA i krzywe eliptyczne", "start_s": chapter["start_s"]}]
    pause = next(t for t in data["text"] if t["type"] == "pause")
    assert pause["seconds"] == 1.0
    assert pause["start_s"] == pytest.approx(utterances[-1]["start_s"] - 1.0, abs=0.001)
    # The words in the text pane are the script's words, unchanged.
    assert [t["text"] for t in utterances] == [
        line[3:] for line in EXAMPLE.read_text(encoding="utf-8").splitlines() if line[:2] == "L:"
    ]


def test_get_entry_media_urls_are_served(api: Api, tmp_path: Path) -> None:
    data = api.get_entry(_generated_entry(api, tmp_path))
    for url, kind in ((data["audio_url"], "audio/mpeg"), (data["peaks_url"], "application/json")):
        parts = urllib.parse.urlsplit(url)
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=5)
        conn.request("GET", parts.path, headers={"Range": "bytes=0-9"})
        response = conn.getresponse()
        assert (response.status, response.getheader("Content-Type")) == (206, kind)
        conn.close()


def test_position_and_opened_round_trip(api: Api, tmp_path: Path) -> None:
    entry_id = _generated_entry(api, tmp_path)
    assert api.set_position(entry_id, 12.5) == {"ok": True, "position_s": 12.5}
    assert api.mark_opened(entry_id) == {"ok": True}
    entry = next(i for i in api.list_items() if i["id"] == entry_id)
    assert entry["position_s"] == 12.5 and entry["fresh"] is False
    assert api.get_entry("nope")["error"]["kind"] == "not_found"
    assert api.set_position("nope", 1)["error"]["kind"] == "not_found"


def test_calls_from_other_threads(api: Api, tmp_path: Path) -> None:
    entry_id = _generated_entry(api, tmp_path)
    results: list[Any] = []

    def call() -> None:
        results.append(api.set_position(entry_id, 3.0))
        results.append(len(api.list_items()))
        results.append(api.get_entry(entry_id)["id"])

    threads = [threading.Thread(target=call) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count({"ok": True, "position_s": 3.0}) == 4
    assert results.count(1) == 4 and results.count(entry_id) == 4


def test_unexpected_error_points_to_the_log(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(Library, "entries", boom)
    result = api.list_items()
    assert result["error"]["kind"] == "unexpected"  # type: ignore[call-overload]
    assert result["error"]["log"].endswith("notecast.log")  # type: ignore[call-overload]


def test_failed_job_stays_until_dismissed(
    jobs: JobManager, paths: AppPaths, tmp_path: Path
) -> None:
    def fail(call: int) -> None:
        raise RuntimeError("engine down")

    api = Api(jobs=jobs, paths=paths, settings=Settings(), reachable=lambda: True,
              tts_engine=ToneEngine(fail))  # fmt: skip
    job_id = api.generate(str(_script(tmp_path, EXAMPLE.read_text(encoding="utf-8"))))["job_id"]
    assert _wait_job(api, job_id)[-1]["status"] == "failed"
    failed = api.list_items()
    assert [(i["id"], i["status"]) for i in failed] == [(job_id, "failed")]
    assert "engine down" in failed[0]["error"]
    api.dismiss_item(job_id)
    assert api.list_items() == []
