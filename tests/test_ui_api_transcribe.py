"""Facade tests for the Transkrybuj view: media info, models, live segments, exports."""

import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from notecast import library
from notecast.config import Settings
from notecast.jobs import JobContext, JobManager
from notecast.library import Library
from notecast.paths import AppPaths
from notecast.stt import whisper
from notecast.stt.base import Segment, STTEngine, Transcript, Word
from notecast.ui.api import Api, UiHooks

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

SENTENCES = ["Dzień dobry.", "To jest próba.", "Trzecie zdanie.", "Koniec."]


class SteppedStt(STTEngine):
    """Reports one segment at a time like Whisper, waiting for ``step`` between them."""

    name = "fake"

    def __init__(self) -> None:
        self.step = threading.Semaphore(0)
        self.calls: list[tuple[Path, str]] = []

    def available(self) -> bool:
        return True

    def transcribe(self, path: Path, language: str, ctx: JobContext) -> Transcript:
        self.calls.append((path, language))
        segments = []
        for number, text in enumerate(SENTENCES):
            assert self.step.acquire(timeout=10)
            ctx.check()
            start, end = number * 2.0, number * 2.0 + 1.5
            segment = Segment(start, end, text, (Word(start, end, text),))
            segments.append(segment)
            data = {"segment": {"start_s": start, "end_s": end, "text": text}}
            ctx.report(end / 8.0, None, data=data)  # type: ignore[call-arg]
        return Transcript(tuple(segments), language, "whisper", "small")


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def jobs() -> Iterator[JobManager]:
    manager = JobManager()
    yield manager
    manager.shutdown()


@pytest.fixture
def stt() -> SteppedStt:
    return SteppedStt()


@pytest.fixture
def hooks() -> UiHooks:
    return UiHooks()


@pytest.fixture
def api(jobs: JobManager, stt: SteppedStt, hooks: UiHooks) -> Api:
    return Api(jobs=jobs, paths=AppPaths.from_env().ensure(), settings=Settings(), stt=stt,
               hooks=hooks)  # fmt: skip


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    path = tmp_path / "nagrania" / "notatka głosowa.m4a"
    path.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=8", "-c:a", "aac", str(path)],
        check=True,
    )
    return path


def _wait(api: Api, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        item = api.get_job(job_id)
        if item["status"] in ("done", "failed", "cancelled"):
            return item
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_load_media_and_dialog(api: Api, hooks: UiHooks, recording: Path, tmp_path: Path):
    info = api.load_media(str(recording))
    assert info["kind"] == "media" and info["name"] == "notatka głosowa" and info["ext"] == "m4a"
    assert info["duration_s"] == pytest.approx(8.0, abs=0.1)
    assert info["size_bytes"] == recording.stat().st_size
    text = tmp_path / "notatka.txt"
    text.write_text("to nie dźwięk", encoding="utf-8")
    assert api.load_media(str(text))["error"]["kind"] == "not_media"
    assert api.load_media(str(tmp_path / "brak.mp3"))["error"]["kind"] == "unreadable"
    assert api.transcribe_dialog() == {"cancelled": True}
    hooks.choose_media = lambda: str(recording)
    assert api.transcribe_dialog()["path"] == str(recording.resolve())


def test_whisper_models(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    monkeypatch.setattr(whisper, "model_cached", lambda name, paths=None: name == "small")
    data = api.whisper_models()
    assert [m["id"] for m in data["models"]] == ["small", "medium", "large-v3", "large-v3-turbo"]
    assert [m["cached"] for m in data["models"]] == [True, False, False, False]
    assert data["models"][0]["size_mb"] == 466
    assert (data["cuda"], data["model"], data["device"], data["language"]) == (
        False, "small", "auto", "pl",
    )  # fmt: skip


def test_transcribe_shows_segments_live_then_the_entry(
    api: Api, stt: SteppedStt, recording: Path
) -> None:
    started = api.transcribe(str(recording), "small", "cpu", "auto")
    job_id = started["job_id"]
    seen: list[str] = []
    for step in range(len(SENTENCES)):
        stt.step.release()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            item = api.get_job(job_id, since=len(seen))
            seen += [s["text"] for s in item["segments"]]
            if len(seen) > step:
                break
            time.sleep(0.01)
        # The page sees each sentence while the job still runs (or right as it ends).
        assert seen == SENTENCES[: step + 1]
        assert item["segments_total"] == step + 1
    done = _wait(api, job_id)
    assert done["job_kind"] == "transcribe" and done["entry_id"] and done["model"] == "small"
    assert done["duration_s"] == pytest.approx(8.0, abs=0.1)
    assert stt.calls == [(recording.resolve(), "auto")]
    entry = Library.open().get(done["entry_id"])
    assert entry.kind == "transcript" and entry.transcript_files == (
        "transcript.txt", "transcript.srt", "transcript.md",
    )  # fmt: skip
    # Exports go into the entry only, nothing next to the recording.
    assert sorted(p.name for p in recording.parent.iterdir()) == [recording.name]
    assert api.list_items()[0]["kind"] == "stt"


def test_transcribe_rejects_bad_options(api: Api, recording: Path, tmp_path: Path) -> None:
    assert api.transcribe(str(recording), "huge", "cpu", "pl")["error"]["field"] == "model"
    assert api.transcribe(str(recording), "small", "tpu", "pl")["error"]["field"] == "device"
    assert api.transcribe(str(recording), "small", "cpu", "xx")["error"]["field"] == "language"
    assert api.transcribe(str(tmp_path / "brak.wav"), "small", "cpu", "pl")["error"]["kind"] == (
        "unreadable"
    )


def test_cancel_transcription(api: Api, stt: SteppedStt, recording: Path) -> None:
    job_id = api.transcribe(str(recording), "small", "auto", "pl")["job_id"]
    stt.step.release()
    assert api.cancel_job(job_id) == {"ok": True}
    stt.step.release()
    assert _wait(api, job_id)["status"] == "cancelled"
    assert Library.open().entries() == []


def test_export_transcript(api: Api, stt: SteppedStt, hooks: UiHooks, recording: Path, tmp_path):
    for _ in SENTENCES:
        stt.step.release()
    entry_id = _wait(api, api.transcribe(str(recording), "small", "cpu", "pl")["job_id"])[
        "entry_id"
    ]
    asked: list[str] = []
    target = tmp_path / "zapis.srt"

    def save(name: str) -> str:
        asked.append(name)
        return str(target)

    assert api.export_transcript(entry_id, "srt") == {"cancelled": True}
    hooks.choose_save = save
    assert api.export_transcript(entry_id, "srt") == {"ok": True, "path": str(target)}
    assert asked == ["notatka głosowa.srt"]
    assert "00:00:02,000 --> 00:00:03,500\nTo jest próba." in target.read_text(encoding="utf-8")
    assert api.export_transcript(entry_id, "docx")["error"]["kind"] == "unknown_format"
    assert api.export_transcript("nope", "txt")["error"]["kind"] == "not_found"
