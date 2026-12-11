import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from notecast import config, sync
from notecast.audio import has_video
from notecast.cli import main
from notecast.config import Settings, SyncSettings
from notecast.jobs import JobCancelled, JobContext
from notecast.library import Entry, Library
from notecast.stt import commands
from notecast.stt.base import Segment, STTEngine, Transcript, Word

HEADER = "# TYTUL: Próba\n"


class FakeEngine(STTEngine):
    name = "fake"

    def __init__(self, text: str = "Ala ma kota. Kot ma Alę.", fail: Exception | None = None):
        self.text = text
        self.fail = fail
        self.calls: list[tuple[Path, str]] = []

    def available(self) -> bool:
        return True

    def transcribe(self, path: Path, language: str, ctx: JobContext) -> Transcript:
        self.calls.append((path, language))
        ctx.report(0.5, "połowa")
        ctx.check()
        if self.fail:
            raise self.fail
        words = tuple(Word(float(i), i + 0.5, w) for i, w in enumerate(self.text.split()))
        return Transcript(
            (Segment(0.0, float(len(words)), self.text, words),), language, "whisper", "fake-small"
        )


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    fake = FakeEngine()
    monkeypatch.setattr(commands, "_make_engine", lambda args, settings: fake)
    return fake


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    path = tmp_path / "in" / "wykład.mp3"
    path.parent.mkdir()
    path.write_bytes(b"fake audio")
    return path


def test_transcribe_writes_exports_and_library_entry(
    engine: FakeEngine, audio: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["transcribe", str(audio), "--lang", "en"]) == 0
    out = capsys.readouterr().out.splitlines()
    exports = [audio.with_suffix(f".{fmt}") for fmt in ("txt", "srt", "md")]
    assert out[:3] == [str(p) for p in exports]
    assert exports[0].read_text(encoding="utf-8") == "Ala ma kota. Kot ma Alę.\n"
    assert "00:00:00,000 --> 00:00:06,000" in exports[1].read_text(encoding="utf-8")
    assert exports[2].read_text(encoding="utf-8").startswith("# wykład.mp3\n")
    assert engine.calls == [(audio, "en")]

    [entry] = Library.open().entries()
    assert out[3].startswith(f"library entry: {entry.id}")
    assert (entry.kind, entry.title, entry.engine) == ("transcript", "wykład.mp3", "whisper")
    assert entry.duration_s == 6.0  # ffprobe cannot read the fake file: last segment end
    assert entry.source_path == str(audio.resolve())
    assert entry.transcript_files == ("transcript.txt", "transcript.srt", "transcript.md")
    assert entry.audio_path.read_bytes() == b"fake audio"


def _auto_upload_config(remote: str = "gdrive") -> None:
    config.save(Settings(sync=SyncSettings(remote=remote, path="notecast", auto=True)))


class FakeUpload:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, entry: Entry, remote: str, path: str, ctx: object, **kwargs: object):
        self.calls.append((entry.id, remote, path))
        if self.error:
            raise self.error
        return sync.SyncResult(entry.id, f"{remote}:{path}/{entry.id}", transferred=5, bytes=9)


def test_transcribe_does_not_upload_when_auto_is_off(
    engine: FakeEngine, audio: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    upload = FakeUpload()
    monkeypatch.setattr(sync, "upload", upload)
    config.save(Settings(sync=SyncSettings(remote="gdrive", auto=False)))
    assert main(["transcribe", str(audio)]) == 0
    assert upload.calls == []
    assert Library.open().entries()[0].sync_status == "off"
    assert "upload" not in capsys.readouterr().out


def test_transcribe_uploads_automatically(
    engine: FakeEngine, audio: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    upload = FakeUpload()
    monkeypatch.setattr(sync, "upload", upload)
    _auto_upload_config()
    assert main(["transcribe", str(audio)]) == 0
    [entry] = Library.open().entries()
    assert upload.calls == [(entry.id, "gdrive", "notecast")]
    assert entry.sync_status == "synced"
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == f"uploaded to gdrive:notecast/{entry.id} (5 files copied)"


def test_transcribe_succeeds_when_auto_upload_fails(
    engine: FakeEngine, audio: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(sync, "upload", FakeUpload(sync.SyncError("didn't find section")))
    _auto_upload_config("nosuch")
    assert main(["transcribe", str(audio)]) == 0
    [entry] = Library.open().entries()
    assert (entry.sync_status, entry.sync_error) == ("error", "didn't find section")
    captured = capsys.readouterr()
    assert captured.out.splitlines()[-1].startswith("library entry: ")
    assert f"upload failed: didn't find section (retry with: notecast sync {entry.id})" in (
        captured.err
    )


def test_transcribe_format_and_output_dir(
    engine: FakeEngine, audio: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "out"
    assert main(["transcribe", str(audio), "--format", "srt", "--output-dir", str(out_dir)]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["wykład.srt"]
    assert Library.open().entries()[0].transcript_files == ("transcript.srt",)
    assert main(["transcribe", str(audio), "--format", "docx"]) == 1
    assert "unknown format docx" in capsys.readouterr().err


def test_transcribe_missing_file(engine: FakeEngine, tmp_path: Path, capsys) -> None:
    assert main(["transcribe", str(tmp_path / "nie.mp3")]) == 1
    assert "does not exist" in capsys.readouterr().err
    assert engine.calls == []


def test_transcribe_engine_failure(
    engine: FakeEngine, audio: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine.fail = ValueError("ffmpeg cannot decode")
    assert main(["transcribe", str(audio)]) == 1
    assert "ffmpeg cannot decode" in capsys.readouterr().err
    assert Library.open().entries() == []


def test_transcribe_cancelled(
    engine: FakeEngine, audio: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine.fail = JobCancelled()
    assert main(["transcribe", str(audio)]) == commands.EXIT_CANCELLED
    assert "cancelled" in capsys.readouterr().err


def test_verify_report(
    engine: FakeEngine, audio: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = tmp_path / "s.txt"
    script.write_text(HEADER + "L: Ala ma kota.\nL: Kot ma psa.\nL: er-es-a\n", encoding="utf-8")
    engine.text = "Ala ma kota. Kot ma Alę. RSA"
    assert main(["verify", str(audio), str(script)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "match: 85.7 %",
        "linia 3 [0:05] inne słowo: skrypt „psa.”, słychać „Alę.”",
        "różnice zapisu (bez znaczenia): 1",
    ]

    assert main(["verify", str(audio), str(script), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["match_pct"] == pytest.approx(85.71)
    assert [d["op"] for d in report["diffs"]] == ["changed", "spelling"]
    assert report["diffs"][0]["line_no"] == 3
    assert Library.open().entries() == []  # verify does not add entries


def test_verify_prints_every_script_issue(
    engine: FakeEngine, audio: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = tmp_path / "zly.txt"
    script.write_text(HEADER + "[PAUZA: 1,5]\n[ROZDZIAŁ: X]\nB: hej\n", encoding="utf-8")
    assert main(["verify", str(audio), str(script)]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[0] == f"{script}:"
    assert [line.split(":")[0] for line in err[1:]] == ["linia 2", "linia 3", "linia 4"]
    assert engine.calls == []


def test_verify_missing_inputs(engine: FakeEngine, audio: Path, tmp_path: Path) -> None:
    script = tmp_path / "s.txt"
    script.write_text(HEADER + "L: a\n", encoding="utf-8")
    assert main(["verify", str(audio), str(tmp_path / "brak.txt")]) == 1
    assert main(["verify", str(tmp_path / "brak.mp3"), str(script)]) == 1


def test_run_job_shows_progress_on_a_tty() -> None:
    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    stream = Tty()
    assert commands.run_job("t", lambda ctx: 42, out=stream) == 42
    with pytest.raises(RuntimeError, match="ValueError: zły"):
        commands.run_job("t", lambda ctx: (_ for _ in ()).throw(ValueError("zły")), out=stream)
    assert stream.getvalue().endswith("\n")


def test_make_engine_applies_cli_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from notecast.config import STTSettings
    from notecast.stt import whisper

    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 1)
    args = commands.argparse.Namespace(engine=None, model="tiny", device="cpu")
    engine = commands._make_engine(args, STTSettings())
    assert isinstance(engine, whisper.WhisperEngine)
    assert (engine.device, engine.model_name, engine.compute_type) == ("cpu", "tiny", "int8")


def test_probe_duration(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    wav = tmp_path / "t.wav"
    subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "anullsrc=d=1.5", str(wav)], check=True
    )
    assert commands.probe_duration(wav) == pytest.approx(1.5, abs=0.05)
    assert commands.probe_duration(tmp_path / "missing.wav") is None


def test_transcribe_video_stores_only_the_audio(
    engine: FakeEngine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    video = tmp_path / "film" / "wykład.mkv"
    video.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=2:s=320x240:r=25",
         "-f", "lavfi", "-i", "sine=d=2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", str(video)],
        check=True,
    )  # fmt: skip
    assert main(["transcribe", str(video)]) == 0
    [entry] = Library.open().entries()
    assert entry.audio_file == "audio.mp3"
    assert has_video(entry.audio_path) is False
    assert entry.audio_path.stat().st_size < video.stat().st_size
    assert entry.duration_s == pytest.approx(2.0, abs=0.2)
    assert sorted(p.name for p in entry.dir.iterdir()) == [
        "audio.mp3", "meta.json", "transcript.md", "transcript.srt", "transcript.txt",
    ]  # fmt: skip
    assert video.exists()  # the input stays in place
    assert engine.calls == [(video, "pl")]
