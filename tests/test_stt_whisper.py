import dataclasses
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from notecast.config import STTSettings
from notecast.jobs import JobCancelled, JobManager
from notecast.paths import AppPaths
from notecast.stt import base, whisper
from notecast.stt.base import Segment, Word
from notecast.stt.whisper import WhisperEngine


class FakeContext:
    def __init__(self, cancel_after: int | None = None) -> None:
        self.reports: list[tuple[float, str | None]] = []
        self.cancel_after = cancel_after
        self._event = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise JobCancelled

    def report(self, progress: float, message: str | None = None) -> None:
        self.reports.append((progress, message))
        segments_seen = sum(1 for p, _ in self.reports if 0 < p < 1)
        if self.cancel_after is not None and segments_seen >= self.cancel_after:
            self._event.set()


def _raw(start: float, end: float, text: str) -> SimpleNamespace:
    words = [
        SimpleNamespace(start=start + i, end=start + i + 0.5, word=f" {w}")
        for i, w in enumerate(text.split())
    ]
    return SimpleNamespace(start=start, end=end, text=f" {text}", words=words)


class FakeModel:
    def __init__(self, segments: list[Any], fail: RuntimeError | None = None) -> None:
        self.segments = segments
        self.fail = fail
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def transcribe(self, audio: str, **kwargs: Any) -> tuple[Any, Any]:
        self.calls.append((audio, kwargs))

        def generate() -> Any:
            if self.fail:
                raise self.fail
            yield from self.segments

        return generate(), SimpleNamespace(language="pl", duration=10.0)


class Factory:
    def __init__(self, models: list[FakeModel]) -> None:
        self.models = models
        self.calls: list[tuple[str, str, str, Path]] = []

    def __call__(self, model: str, device: str, compute_type: str, root: Path) -> FakeModel:
        self.calls.append((model, device, compute_type, root))
        return self.models.pop(0)


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    path = tmp_path / "a.mp3"
    path.write_bytes(b"fake")
    return path


SAMPLES = "decoded samples"


def fake_decoder(path: Path) -> str:
    return SAMPLES


SEGMENTS = [_raw(0.0, 4.0, "Ala ma kota."), _raw(4.0, 10.0, "Kot ma Alę.")]


@pytest.mark.parametrize(
    ("requested", "gpus", "device", "compute", "model"),
    [
        ("auto", 1, "cuda", "float16", "large-v3-turbo"),
        ("auto", 0, "cpu", "int8", "small"),
        ("cpu", 1, "cpu", "int8", "small"),
        ("cuda", 0, "cuda", "float16", "large-v3-turbo"),
    ],
)
def test_device_compute_type_and_model(
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    gpus: int,
    device: str,
    compute: str,
    model: str,
) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: gpus)
    engine = WhisperEngine(STTSettings(device=requested))
    assert (engine.device, engine.compute_type, engine.model_name) == (device, compute, model)


def test_explicit_model_and_bad_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    assert WhisperEngine(STTSettings(), model="tiny").model_name == "tiny"
    assert WhisperEngine(STTSettings(device="cuda"), device="cpu").device == "cpu"
    with pytest.raises(ValueError, match="unknown device"):
        WhisperEngine(STTSettings(), device="tpu")


def test_transcribe_words_and_progress(audio: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    factory = Factory([FakeModel(SEGMENTS)])
    engine = WhisperEngine(STTSettings(), model_factory=factory, decoder=fake_decoder)
    ctx = FakeContext()
    transcript = engine.transcribe(audio, "pl", ctx)  # type: ignore[arg-type]

    assert factory.calls == [("small", "cpu", "int8", AppPaths.from_env().models_dir / "whisper")]
    assert transcript.engine == "whisper" and transcript.model == "small"
    assert transcript.language == "pl"
    assert transcript.segments[0] == Segment(
        0.0, 4.0, "Ala ma kota.",
        (Word(0.0, 0.5, "Ala"), Word(1.0, 1.5, "ma"), Word(2.0, 2.5, "kota.")),
    )  # fmt: skip
    assert [p for p, _ in ctx.reports] == [0.0, 0.0, 0.4, 1.0, 1.0]
    assert ctx.reports[2][1] == "0:04 / 0:10"
    # The model is loaded once and reused.
    engine.transcribe(audio, "pl", FakeContext())  # type: ignore[arg-type]
    assert len(factory.calls) == 1


def test_transcribe_passes_language_and_word_timestamps(
    audio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    model = FakeModel(SEGMENTS)
    engine = WhisperEngine(STTSettings(), model_factory=Factory([model]), decoder=fake_decoder)
    engine.transcribe(audio, "en", FakeContext())  # type: ignore[arg-type]
    assert model.calls == [
        (SAMPLES, {"language": "en", "word_timestamps": True, "condition_on_previous_text": False})
    ]


def test_segments_reach_job_data_in_a_real_job(
    audio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    engine = WhisperEngine(
        STTSettings(), model_factory=Factory([FakeModel(SEGMENTS)]), decoder=fake_decoder
    )
    seen: list[dict[str, Any]] = []
    manager = JobManager()

    class Spy:
        def __init__(self, ctx: Any) -> None:
            self.ctx = ctx
            self.job_id = ctx.job_id

        cancelled = False

        def check(self) -> None:
            self.ctx.check()

        def report(self, progress: float, message: str | None = None, *, data: Any = None) -> None:
            if data is not None:
                seen.append(data)
            self.ctx.report(progress, message, data=data)

    try:
        job_id = manager.submit("t", lambda ctx: engine.transcribe(audio, "pl", Spy(ctx)))  # type: ignore[arg-type]
        job = manager.wait(job_id, timeout=10)
    finally:
        manager.shutdown()
    assert seen == [
        {"segment": {"start_s": 0.0, "end_s": 4.0, "text": "Ala ma kota."}, "segments": 1},
        {"segment": {"start_s": 4.0, "end_s": 10.0, "text": "Kot ma Alę."}, "segments": 2},
    ]
    assert job.data == seen[-1]  # Job.data keeps the latest segment


def test_cancel_between_segments(audio: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    engine = WhisperEngine(
        STTSettings(), model_factory=Factory([FakeModel(SEGMENTS)]), decoder=fake_decoder
    )
    ctx = FakeContext(cancel_after=1)
    with pytest.raises(JobCancelled):
        engine.transcribe(audio, "pl", ctx)  # type: ignore[arg-type]
    assert [p for p, _ in ctx.reports] == [0.0, 0.0, 0.4]


def test_cancel_before_start(audio: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    factory = Factory([FakeModel(SEGMENTS)])
    ctx = FakeContext()
    ctx._event.set()
    with pytest.raises(JobCancelled):
        WhisperEngine(STTSettings(), model_factory=factory, decoder=fake_decoder).transcribe(
            audio, "pl", ctx
        )  # type: ignore[arg-type]
    assert factory.calls == []


def test_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    with pytest.raises(FileNotFoundError):
        WhisperEngine(STTSettings()).transcribe(tmp_path / "x.mp3", "pl", FakeContext())  # type: ignore[arg-type]


def test_auto_gpu_failure_falls_back_to_cpu(audio: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 1)
    broken = FakeModel([], fail=RuntimeError("Library libcublas.so.12 is not found"))
    factory = Factory([broken, FakeModel(SEGMENTS)])
    engine = WhisperEngine(STTSettings(), model_factory=factory, decoder=fake_decoder)
    ctx = FakeContext()
    transcript = engine.transcribe(audio, "pl", ctx)  # type: ignore[arg-type]
    assert [call[1:3] for call in factory.calls] == [("cuda", "float16"), ("cpu", "int8")]
    assert transcript.model == "small" and engine.device == "cpu"
    assert (0.0, "GPU niedostępne, transkrypcja na CPU") in ctx.reports


def test_explicit_cuda_failure_is_raised(audio: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 1)
    broken = FakeModel([], fail=RuntimeError("no cuDNN"))
    engine = WhisperEngine(
        STTSettings(device="cuda"), model_factory=Factory([broken]), decoder=fake_decoder
    )
    with pytest.raises(RuntimeError, match="no cuDNN"):
        engine.transcribe(audio, "pl", FakeContext())  # type: ignore[arg-type]


def test_failure_after_first_segment_is_not_retried(
    audio: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 1)

    def segments() -> Any:
        yield SEGMENTS[0]
        raise RuntimeError("out of memory")

    model = FakeModel([])
    model.transcribe = lambda audio, **kw: (segments(), SimpleNamespace(duration=10.0))  # type: ignore[method-assign]
    factory = Factory([model])
    with pytest.raises(RuntimeError, match="out of memory"):
        WhisperEngine(STTSettings(), model_factory=factory, decoder=fake_decoder).transcribe(
            audio, "pl", FakeContext()
        )  # type: ignore[arg-type]
    assert len(factory.calls) == 1


def test_decode_audio_with_ffmpeg(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not on PATH")
    wav = tmp_path / "tone.wav"
    subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
         "-ar", "44100", "-ac", "2", str(wav)],
        check=True,
    )  # fmt: skip
    samples = whisper.decode_audio(wav)
    assert samples.dtype == np.float32
    assert len(samples) == pytest.approx(8000, abs=50)
    assert 0.05 < float(np.abs(samples).max()) <= 1.0

    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="cannot decode"):
        whisper.decode_audio(broken)


def test_decode_audio_without_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("numpy")
    monkeypatch.setattr(whisper.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="ffmpeg"):
        whisper.decode_audio(tmp_path / "a.mp3")


def test_registered_and_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    assert "whisper" in base.engine_names()
    engine = base.engine_for("whisper")
    assert isinstance(engine, WhisperEngine)
    monkeypatch.setattr(whisper.importlib.util, "find_spec", lambda name: None)
    assert engine.available() is False
    assert whisper.model_cached("small") is False


def test_cuda_device_count_without_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper.importlib.util, "find_spec", lambda name: None)
    assert whisper.cuda_device_count() == 0


def test_model_not_cached_in_empty_home() -> None:
    pytest.importorskip("faster_whisper")
    assert whisper.model_cached("tiny") is False


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_real_transcription_of_generated_clip(tmp_path: Path, device: str) -> None:
    """Speaks a Polish sentence with edge-tts and transcribes it with Whisper tiny."""
    pytest.importorskip("faster_whisper")
    if device == "cuda" and whisper.cuda_device_count() == 0:
        pytest.skip("no CUDA device")
    edge = shutil.which("edge-tts") or shutil.which(
        "edge-tts", path=str(Path(sys.executable).parent)
    )
    if edge is None:
        pytest.skip("edge-tts CLI not on PATH")
    clip = tmp_path / "clip.mp3"
    subprocess.run(
        [edge, "--voice", "pl-PL-ZofiaNeural", "--text", "Dzień dobry, to jest próba.",
         "--write-media", str(clip)],
        check=True, capture_output=True, timeout=60,
    )  # fmt: skip
    engine = WhisperEngine(STTSettings(), model="tiny", device=device)
    transcript = engine.transcribe(clip, "pl", FakeContext())  # type: ignore[arg-type]
    text = " ".join(s.text for s in transcript.segments).lower()
    assert "dzień dobry" in text
    assert all(seg.words for seg in transcript.segments)
    assert dataclasses.asdict(transcript)["engine"] == "whisper"
