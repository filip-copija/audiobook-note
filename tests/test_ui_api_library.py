"""Facade tests for the list extras and "Sprawdź nagranie" (verify, regenerate, keep or swap)."""

import json
import shutil
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_ui_api import EXAMPLE, ToneEngine, _script

from notecast import library, sync
from notecast.config import Settings, SyncSettings
from notecast.jobs import JobContext, JobManager
from notecast.library import Entry, Library
from notecast.media_server import MediaServer
from notecast.paths import AppPaths
from notecast.script_parser import parse_file
from notecast.stt.base import Segment, STTEngine, Transcript, Word
from notecast.ui.api import Api, UiHooks, entry_resolver, shutdown

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class LouderTone(ToneEngine):
    """Each call is a little louder, so a re-read line changes the audio bytes."""

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        self.calls += 1
        level = 8 + self.calls % 50
        out = out_dir / f"tone-{self.calls}-{time.monotonic_ns()}.wav"
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes((bytes([0, level]) * 27 + bytes([0, 256 - level]) * 27) * 133)
        return out


class EchoStt(STTEngine):
    """Hears the example script's words, with ``swap`` applied (word → heard word)."""

    name = "fake"

    def __init__(self) -> None:
        self.swap: dict[str, str] = {}
        self.calls: list[Path] = []

    def available(self) -> bool:
        return True

    def transcribe(self, path: Path, language: str, ctx: JobContext) -> Transcript:
        self.calls.append(path)
        ctx.report(0.5, "słucham")
        text = " ".join(u.text for u in parse_file(EXAMPLE).utterances)
        heard = [self.swap.get(word, word) for word in text.split()]
        words = tuple(Word(float(i), i + 0.5, w) for i, w in enumerate(heard))
        return Transcript((Segment(0.0, float(len(words)), " ".join(heard), words),), language,
                          "whisper", "fake")  # fmt: skip


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def paths() -> AppPaths:
    return AppPaths.from_env().ensure()


@pytest.fixture
def jobs() -> Iterator[JobManager]:
    manager = JobManager()
    yield manager
    manager.shutdown()


@pytest.fixture
def stt() -> EchoStt:
    return EchoStt()


@pytest.fixture
def hooks() -> UiHooks:
    return UiHooks()


@pytest.fixture
def opened() -> list[Path]:
    return []


@pytest.fixture
def api(
    jobs: JobManager, paths: AppPaths, stt: EchoStt, hooks: UiHooks, opened: list[Path]
) -> Iterator[Api]:
    with MediaServer(entry_resolver(Library.open(Settings(), paths))) as media:
        yield Api(jobs=jobs, paths=paths, settings=Settings(), media=media,
                  reachable=lambda: True, tts_engine=LouderTone(), stt=stt, hooks=hooks,
                  opener=opened.append)  # fmt: skip


def _wait(api: Api, job_id: str, timeout: float = 60) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        item = api.get_job(job_id)
        if item["status"] in ("done", "failed", "cancelled"):
            return item
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def _entry(api: Api, tmp_path: Path) -> str:
    path = _script(tmp_path, EXAMPLE.read_text(encoding="utf-8"), "przyklad.txt")
    entry_id: str = _wait(api, api.generate(str(path))["job_id"])["entry_id"]
    return entry_id


def _entry_files(entry: Entry) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(entry.dir.iterdir())}


# ---------------------------------------------------------------- list extras


def test_search_filters_by_name_and_title(api: Api, tmp_path: Path) -> None:
    entry_id = _entry(api, tmp_path)
    assert [i["id"] for i in api.list_items("PRZYKŁAD")] == [entry_id]  # title, any case
    assert [i["id"] for i in api.list_items("przyklad")] == [entry_id]  # file name
    assert api.list_items("nic takiego") == []
    assert len(api.list_items("")) == 1


def test_rename_shows_the_new_name(api: Api, tmp_path: Path) -> None:
    entry_id = _entry(api, tmp_path)
    result = api.rename_entry(entry_id, "  Kryptografia   na jutro ")
    assert result["ok"] and result["item"]["name"] == "Kryptografia na jutro"
    assert api.list_items()[0]["name"] == "Kryptografia na jutro"
    assert Library.open().get(entry_id).title == "Kryptografia na jutro"
    assert api.rename_entry(entry_id, "   ")["error"] == {"kind": "invalid", "field": "title"}
    assert api.rename_entry("nope", "x")["error"]["kind"] == "not_found"


def test_delete_moves_the_entry_out(api: Api, tmp_path: Path) -> None:
    entry_id = _entry(api, tmp_path)
    folder = Library.open().get(entry_id).dir
    assert api.delete_entry(entry_id) == {"ok": True}
    assert api.list_items() == [] and not folder.exists()
    assert api.delete_entry(entry_id)["error"]["kind"] == "not_found"


def test_export_asks_for_a_folder(api: Api, hooks: UiHooks, tmp_path: Path) -> None:
    entry_id = _entry(api, tmp_path)
    assert api.export_entry(entry_id) == {"cancelled": True}  # no dialog
    hooks.choose_folder = lambda: str(tmp_path / "eksport")
    result = api.export_entry(entry_id)
    assert result["ok"] and sorted(result["files"]) == [
        "Przykład – RSA i krzywe eliptyczne.mp3",
        "Przykład – RSA i krzywe eliptyczne.script.txt",
    ]
    assert (tmp_path / "eksport" / result["files"][0]).stat().st_size > 0
    assert api.export_entry("nope")["error"]["kind"] == "not_found"


def test_show_in_folder_opens_the_entry_folder(
    api: Api, tmp_path: Path, opened: list[Path]
) -> None:
    entry_id = _entry(api, tmp_path)
    assert api.show_in_folder(entry_id) == {"ok": True}
    assert opened == [Library.open().get(entry_id).dir]
    assert api.show_in_folder("nope")["error"]["kind"] == "not_found"


def test_upload_turns_the_badge_synced(
    jobs: JobManager, paths: AppPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fake_upload(entry: Entry, remote: str, path: str, ctx: object, **kwargs: object):
        calls.append(f"{remote}:{path}/{entry.id}")
        return sync.SyncResult(entry.id, calls[-1], transferred=4)

    monkeypatch.setattr(sync, "upload", fake_upload)
    no_remote = Api(jobs=jobs, paths=paths, settings=Settings(), tts_engine=ToneEngine(),
                    reachable=lambda: True)  # fmt: skip
    entry_id = _entry(no_remote, tmp_path)
    assert no_remote.list_items()[0]["sync"] == "off"
    assert no_remote.upload_entry(entry_id)["error"]["kind"] == "no_remote"

    settings = Settings(sync=SyncSettings(remote="chmura", path="notatki"))
    api = Api(jobs=jobs, paths=paths, settings=settings)
    done = _wait(api, api.upload_entry(entry_id)["job_id"])
    assert done["job_kind"] == "upload" and done["ok"] is True
    assert calls == [f"chmura:notatki/{entry_id}"]
    assert api.list_items()[0]["sync"] == "ok"
    assert api.upload_entry("nope")["error"]["kind"] == "not_found"


def test_upload_error_is_shown_on_the_badge(
    jobs: JobManager, paths: AppPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(entry: Entry, remote: str, path: str, ctx: object, **kwargs: object):
        raise sync.SyncError("didn't find section in config file")

    monkeypatch.setattr(sync, "upload", failing)
    api = Api(jobs=jobs, paths=paths, settings=Settings(sync=SyncSettings(remote="zly")),
              tts_engine=ToneEngine(), reachable=lambda: True)  # fmt: skip
    entry_id = _entry(api, tmp_path)
    assert _wait(api, api.upload_entry(entry_id)["job_id"])["ok"] is False
    item = api.list_items()[0]
    assert (item["sync"], item["sync_error"]) == ("error", "didn't find section in config file")


# ---------------------------------------------------------------- verify and fix


def test_verify_stores_the_report_with_context(api: Api, stt: EchoStt, tmp_path: Path) -> None:
    entry_id = _entry(api, tmp_path)
    assert api.get_verify(entry_id) == {"report": None}
    stt.swap = {"odwrócenia.": "odrzucenia.", "Er-es-a": "RSA"}
    started = api.verify_entry(entry_id)
    done = _wait(api, started["job_id"])
    assert (done["job_kind"], done["status"], done["entry_id"]) == ("verify", "done", entry_id)
    report = done["report"]
    assert report["match_pct"] < 100
    [diff] = report["diffs"]
    assert diff == {
        "line": 9, "time_s": diff["time_s"], "expected": "odwrócenia.", "heard": "odrzucenia.",
        "kind": "changed", "before": "bardzo trudnych do", "after": "Komputer kwantowy odwraca",
    }  # fmt: skip
    assert [(n["line"], n["expected"], n["heard"]) for n in report["notation"]] == [
        (10, "Er-es-a", "RSA")
    ]
    assert api.get_verify(entry_id) == {"report": report}  # stored as verify.json
    assert api.list_items()[0]["match_pct"] == report["match_pct"]


def test_verify_refuses_bad_ids_and_transcripts(api: Api, tmp_path: Path) -> None:
    assert api.verify_entry("nope")["error"]["kind"] == "not_found"
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    entry = Library.open().add_entry("transcript", "a", audio, duration_s=1.0, engine="whisper")
    assert api.verify_entry(entry.id)["error"]["kind"] == "no_script"
    assert api.regenerate_lines(entry.id, [1])["error"]["kind"] == "no_script"


@pytest.mark.parametrize(
    ("lines", "detail"),
    [
        ([1, 9], "not utterance lines in the script: 1"),
        ("9-x", "bad line list"),
        ([], "no lines"),
        ("abc", "bad line list"),
        ([True], "list of line numbers"),
    ],
)
def test_regenerate_rejects_bad_lines_before_any_job(
    api: Api, tmp_path: Path, jobs: JobManager, lines: Any, detail: str
) -> None:
    entry_id = _entry(api, tmp_path)
    before = len(jobs.list())
    result = api.regenerate_lines(entry_id, lines)
    assert result["error"]["kind"] == "bad_lines" and detail in result["error"]["detail"]
    assert len(jobs.list()) == before


def test_verify_regenerate_accept_flow(api: Api, stt: EchoStt, tmp_path: Path) -> None:
    entry_id = _entry(api, tmp_path)
    old_audio = Library.open().get(entry_id).audio_path.read_bytes()
    stt.swap = {"odwrócenia.": "odrzucenia."}
    first = _wait(api, api.verify_entry(entry_id)["job_id"])["report"]
    lines = [d["line"] for d in first["diffs"]]
    stt.swap = {}
    done = _wait(api, api.regenerate_lines(entry_id, lines)["job_id"])
    assert done["job_kind"] == "regenerate" and done["candidate"]["lines"] == [9]
    assert done["candidate"]["report"]["match_pct"] == 100.0
    # Nothing changed yet.
    assert Library.open().get(entry_id).audio_path.read_bytes() == old_audio
    accepted = api.accept_candidate(entry_id)
    assert accepted["ok"] and accepted["match_pct"] == 100.0
    entry = Library.open().get(entry_id)
    assert entry.audio_path.read_bytes() != old_audio
    assert entry.verify_match_pct == 100.0
    stored = json.loads((entry.dir / "verify.json").read_text(encoding="utf-8"))
    assert stored == {"match_pct": 100.0, "diffs": []}
    assert api.accept_candidate(entry_id)["error"]["kind"] == "no_candidate"
    assert not list((AppPaths.from_env().cache_dir / "candidates").iterdir())


def test_regenerate_discard_keeps_every_byte(api: Api, tmp_path: Path) -> None:
    entry_id = _entry(api, tmp_path)
    entry = Library.open().get(entry_id)
    before = _entry_files(entry)
    _wait(api, api.regenerate_lines(entry_id, "9, 10")["job_id"])
    candidates = AppPaths.from_env().cache_dir / "candidates"
    assert len(list(candidates.iterdir())) == 1
    assert api.discard_candidate(entry_id) == {"ok": True}
    assert api.discard_candidate(entry_id) == {"ok": False}
    assert _entry_files(entry) == before
    assert not list(candidates.iterdir())


def test_open_candidates_are_dropped_at_shutdown(api: Api, tmp_path: Path) -> None:
    entry_id = _entry(api, tmp_path)
    _wait(api, api.regenerate_lines(entry_id, [9])["job_id"])
    # A second regenerate replaces the first candidate instead of keeping two.
    _wait(api, api.regenerate_lines(entry_id, [10])["job_id"])
    candidates = AppPaths.from_env().cache_dir / "candidates"
    assert len(list(candidates.iterdir())) == 1
    shutdown(api)
    assert not list(candidates.iterdir())


def test_transcript_entry_text_comes_from_its_srt(api: Api, tmp_path: Path) -> None:
    srt = tmp_path / "t.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:02,500\nDzień dobry.\n\n2\n00:01:02,250 --> 00:01:04,000\n"
        "To jest próba.\n",
        encoding="utf-8",
    )
    audio = tmp_path / "nagranie.mp3"
    audio.write_bytes(b"x")
    entry = Library.open().add_entry("transcript", "nagranie.mp3", audio, duration_s=65.0,
                                     engine="whisper", source_path=audio,
                                     transcript_files=[srt])  # fmt: skip
    data = api.get_entry(entry.id)
    assert data["name"] == "nagranie" and data["kind"] == "stt"
    assert data["transcript_formats"] == ["srt"]
    assert data["text"][1:] == [
        {"type": "utterance", "line_no": 1, "start_s": 0.0, "text": "Dzień dobry."},
        {"type": "utterance", "line_no": 2, "start_s": 62.25, "text": "To jest próba."},
    ]
