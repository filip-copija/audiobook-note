import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from notecast import flows, library, sync
from notecast.audio import has_video
from notecast.config import Settings, STTSettings, SyncSettings
from notecast.jobs import JobCancelled, JobContext
from notecast.library import Entry, Library
from notecast.paths import AppPaths
from notecast.stt import whisper
from notecast.stt.base import Segment, STTEngine, Transcript, Word

TEXT = "Dzień dobry. To jest próba."


class FakeStt(STTEngine):
    name = "fake"

    def __init__(self, fail: BaseException | None = None) -> None:
        self.fail = fail
        self.calls: list[tuple[Path, str]] = []

    def available(self) -> bool:
        return True

    def transcribe(self, path: Path, language: str, ctx: JobContext) -> Transcript:
        self.calls.append((path, language))
        ctx.report(0.5, "połowa")
        if self.fail:
            raise self.fail
        words = tuple(Word(float(i), i + 0.5, w) for i, w in enumerate(TEXT.split()))
        segments = (
            Segment(0.0, 2.0, "Dzień dobry.", words[:2]),
            Segment(2.0, 5.0, "To jest próba.", words[2:]),
        )
        return Transcript(segments, language, "whisper", "fake-small")


class Ctx:
    job_id = "t"

    def __init__(self) -> None:
        self.reports: list[float] = []
        self.cancel = False

    @property
    def cancelled(self) -> bool:
        return self.cancel

    def check(self) -> None:
        if self.cancel:
            raise JobCancelled

    def report(self, progress: float, message: str | None = None, *, data: Any = None) -> None:
        self.reports.append(progress)


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    path = tmp_path / "nagrania" / "wykład.mp3"
    path.parent.mkdir()
    path.write_bytes(b"fake audio")
    return path


def _run(source: Path, stt: STTEngine, **kwargs: Any) -> flows.TranscribeOutcome:
    settings = kwargs.pop("settings", Settings())
    return flows.transcribe_to_library(source, settings, Ctx(), stt=stt, **kwargs)  # type: ignore[arg-type]


def test_transcribe_creates_an_entry_with_every_export(recording: Path) -> None:
    stt = FakeStt()
    outcome = _run(recording, stt, language="en")
    entry = outcome.entry
    assert Library.open().entries() == [entry]
    assert (entry.kind, entry.title, entry.engine) == ("transcript", "wykład.mp3", "whisper")
    assert entry.transcript_files == ("transcript.txt", "transcript.srt", "transcript.md")
    assert (entry.dir / "transcript.txt").read_text(encoding="utf-8") == (
        "Dzień dobry.\nTo jest próba.\n"
    )
    assert "00:00:02,000 --> 00:00:05,000" in (entry.dir / "transcript.srt").read_text("utf-8")
    assert entry.audio_path.read_bytes() == b"fake audio"
    assert entry.duration_s == 5.0  # ffprobe cannot read the fake file: last segment end
    assert stt.calls == [(recording, "en")]
    assert outcome.exports == () and outcome.upload is None
    assert len(outcome.transcript.segments) == 2
    # Nothing is written next to the input without export_dir, and no work folder is left.
    assert sorted(p.name for p in recording.parent.iterdir()) == ["wykład.mp3"]
    assert not [p for p in AppPaths.from_env().cache_dir.iterdir() if p.name.startswith(".")]


def test_transcribe_uses_settings_language_formats_and_export_dir(
    recording: Path, tmp_path: Path
) -> None:
    stt = FakeStt()
    settings = Settings(stt=STTSettings(language="de"))
    outcome = _run(recording, stt, settings=settings, formats=["srt"], export_dir=tmp_path / "out")
    assert stt.calls == [(recording, "de")]
    assert outcome.exports == (tmp_path / "out" / "wykład.srt",)
    assert outcome.entry.transcript_files == ("transcript.srt",)


def test_transcribe_rejects_bad_input_before_the_engine(recording: Path, tmp_path: Path) -> None:
    stt = FakeStt()
    with pytest.raises(ValueError, match="unknown format docx"):
        _run(recording, stt, formats=["txt", "docx"])
    with pytest.raises(FileNotFoundError):
        _run(tmp_path / "brak.mp3", stt)
    assert stt.calls == [] and Library.open().entries() == []


def test_transcribe_failure_or_cancel_leaves_no_entry(recording: Path) -> None:
    for error in (ValueError("ffmpeg cannot decode"), JobCancelled()):
        with pytest.raises(type(error)):
            _run(recording, FakeStt(fail=error))
    assert Library.open().entries() == []


def test_transcribe_uploads_automatically(recording: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def fake_upload(entry: Entry, remote: str, path: str, ctx: object, **kwargs: object):
        calls.append(entry.id)
        return sync.SyncResult(entry.id, f"{remote}:{path}/{entry.id}", transferred=4)

    monkeypatch.setattr(sync, "upload", fake_upload)
    settings = Settings(sync=SyncSettings(remote="chmura", auto=True))
    outcome = _run(recording, FakeStt(), settings=settings)
    assert calls == [outcome.entry.id]
    assert outcome.upload is not None and outcome.upload.ok
    assert outcome.entry.sync_status == "synced"


def test_default_engine_gets_model_and_device(recording: Path, monkeypatch) -> None:
    made: list[tuple[str, str]] = []

    class Spy(FakeStt):
        def __init__(self, settings: STTSettings, paths: Any, *, model: Any, device: Any):
            super().__init__()
            made.append((model, device))

    monkeypatch.setattr(whisper, "WhisperEngine", Spy)
    flows.transcribe_to_library(recording, Settings(), Ctx(), model="tiny", device="cpu")  # type: ignore[arg-type]
    assert made == [("tiny", "cpu")]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_video_keeps_only_the_audio_track(tmp_path: Path) -> None:
    video = tmp_path / "film" / "wykład.mkv"
    video.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=2:s=320x240",
         "-f", "lavfi", "-i", "sine=d=2", "-shortest", "-c:v", "mpeg4",
         "-c:a", "aac", str(video)],
        check=True,
    )  # fmt: skip
    entry = _run(video, FakeStt()).entry
    assert entry.audio_file == "audio.mp3"
    assert has_video(entry.audio_path) is False
    assert entry.duration_s == pytest.approx(2.0, abs=0.1)
    assert video.exists()
