"""Local transcription with faster-whisper (a Strategy behind ``STTEngine``).

faster-whisper is an optional extra (``.[whisper]``), so it is imported only
when a model is loaded; the engine registers either way and reports through
``available()`` whether it can run.

Audio is decoded with the ffmpeg binary rather than faster-whisper's PyAV
decoder: faster-whisper 1.2.1 calls ``av.open(metadata_errors=...)``, which
PyAV 19 no longer accepts, and ffmpeg is a required system tool anyway.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import shutil
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from notecast.config import STTSettings
from notecast.config import load as load_settings
from notecast.jobs import JobContext
from notecast.paths import AppPaths
from notecast.stt.base import Segment, STTEngine, Transcript, Word, register_engine

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

ENGINE_NAME = "whisper"
MODELS_SUBDIR = "whisper"
Device = Literal["cuda", "cpu"]
DEVICES = ("auto", "cuda", "cpu")
# float16 is the fast path on NVIDIA GPUs; int8 keeps CPU runs usable.
COMPUTE_TYPES: dict[Device, str] = {"cuda": "float16", "cpu": "int8"}
SAMPLE_RATE = 16000  # Whisper's input rate.
AUTO_LANGUAGE = "auto"

logger = logging.getLogger(__name__)


class WhisperModelLike(Protocol):
    """The part of ``faster_whisper.WhisperModel`` the engine uses."""

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Iterable[Any], Any]:
        """Returns lazy segments and the transcription info."""
        ...


ModelFactory = Callable[[str, Device, str, Path], WhisperModelLike]
Decoder = Callable[[Path], Any]


def decode_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> NDArray[np.float32]:
    """Decodes any file ffmpeg reads (audio or video) to mono float32 samples.

    Args:
        path: Input file.
        sample_rate: Output rate in Hz.

    Returns:
        Samples in [-1, 1).

    Raises:
        FileNotFoundError: If ffmpeg is not on PATH.
        ValueError: If ffmpeg cannot decode the file.
    """
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg not found on PATH (needed to decode audio)")
    argv = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path)]
    argv += ["-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-"]
    result = subprocess.run(argv, capture_output=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError(f"ffmpeg cannot decode {path}: {detail[-1] if detail else 'error'}")
    samples: NDArray[np.float32] = np.frombuffer(result.stdout, np.int16).astype(np.float32)
    return samples / np.float32(32768.0)


def cuda_device_count() -> int:
    """Returns how many CUDA devices CTranslate2 sees (0 without the package)."""
    if importlib.util.find_spec("ctranslate2") is None:
        return 0
    import ctranslate2  # type: ignore[import-untyped,import-not-found,unused-ignore]

    try:
        return int(ctranslate2.get_cuda_device_count())
    except RuntimeError:
        return 0


def resolve_device(requested: str) -> Device:
    """Maps ``auto``/``cuda``/``cpu`` to the device to use.

    Raises:
        ValueError: If ``requested`` is not a known device.
    """
    if requested not in DEVICES:
        raise ValueError(f"unknown device {requested!r}; use one of {', '.join(DEVICES)}")
    if requested == "auto":
        return "cuda" if cuda_device_count() > 0 else "cpu"
    return "cuda" if requested == "cuda" else "cpu"


def models_dir(paths: AppPaths | None = None) -> Path:
    """Returns the folder Whisper models are downloaded to."""
    return (paths or AppPaths.from_env()).models_dir / MODELS_SUBDIR


def model_cached(model: str, paths: AppPaths | None = None) -> bool:
    """Returns whether ``model`` is already downloaded (never downloads)."""
    if importlib.util.find_spec("faster_whisper") is None:
        return False
    from faster_whisper.utils import (  # type: ignore[import-untyped,import-not-found,unused-ignore]
        download_model,
    )

    try:
        download_model(model, local_files_only=True, cache_dir=str(models_dir(paths)))
    except (OSError, ValueError):
        return False
    return True


def _load_model(model: str, device: Device, compute_type: str, root: Path) -> WhisperModelLike:
    from faster_whisper import (  # type: ignore[import-untyped,import-not-found,unused-ignore]
        WhisperModel,
    )

    loaded: WhisperModelLike = WhisperModel(
        model, device=device, compute_type=compute_type, download_root=str(root)
    )
    return loaded


class WhisperEngine(STTEngine):
    """faster-whisper on the GPU (float16) or the CPU (int8)."""

    name = ENGINE_NAME

    def __init__(
        self,
        settings: STTSettings | None = None,
        paths: AppPaths | None = None,
        *,
        model: str | None = None,
        device: str | None = None,
        model_factory: ModelFactory = _load_model,
        decoder: Decoder = decode_audio,
    ) -> None:
        """Configures the engine; the model loads on the first transcription.

        Args:
            settings: Transcription settings; None loads them from ``config.toml``.
            paths: App directories; None builds them from the environment.
            model: Model name overriding ``model_gpu``/``model_cpu``.
            device: ``auto``, ``cuda`` or ``cpu``, overriding ``settings.device``.
            model_factory: Builds the model; tests pass a fake.
            decoder: Turns a file into samples for the model; tests pass a fake.

        Raises:
            ValueError: If the device is unknown.
        """
        self._paths = paths or AppPaths.from_env()
        self._settings = settings or load_settings(self._paths).stt
        self._requested_device = device or self._settings.device
        self.device: Device = resolve_device(self._requested_device)
        self._model_override = model
        self._model_factory = model_factory
        self._decoder = decoder
        self._model: WhisperModelLike | None = None

    @property
    def model_name(self) -> str:
        """Model used on the current device."""
        if self._model_override:
            return self._model_override
        return self._settings.model_gpu if self.device == "cuda" else self._settings.model_cpu

    @property
    def compute_type(self) -> str:
        """CTranslate2 compute type for the current device."""
        return COMPUTE_TYPES[self.device]

    @staticmethod
    def is_installed() -> bool:
        """Returns whether faster-whisper is installed."""
        return importlib.util.find_spec("faster_whisper") is not None

    def available(self) -> bool:
        """Returns whether faster-whisper is installed."""
        return self.is_installed()

    def transcribe(self, path: Path, language: str, ctx: JobContext) -> Transcript:
        """Transcribes ``path`` with word timestamps.

        Progress is the end of the last segment over the audio duration;
        cancellation is checked before the model runs and after every
        segment. With ``device="auto"`` a GPU failure before the first
        segment (e.g. missing CUDA libraries) falls back to the CPU.

        Args:
            path: Audio or video file (anything ffmpeg/PyAV decodes).
            language: Language code, e.g. ``pl``.
            ctx: Job context for progress and cancellation.

        Returns:
            The transcript.

        Raises:
            FileNotFoundError: If ``path`` or ffmpeg does not exist.
            ValueError: If the file cannot be decoded.
            JobCancelled: If the job was cancelled.
        """
        if not path.is_file():
            raise FileNotFoundError(path)
        ctx.check()
        ctx.report(0.0, "Dekodowanie nagrania")
        audio = self._decoder(path)
        ctx.check()
        try:
            return self._run(audio, language, ctx)
        except _StartFailed as exc:
            if self.device != "cuda" or self._requested_device != "auto":
                raise exc.original from None
            logger.warning("whisper: GPU failed (%s); falling back to CPU", exc.original)
            ctx.report(0.0, "GPU niedostępne, transkrypcja na CPU")
            self.device, self._model = "cpu", None
            return self._run(audio, language, ctx)

    def _run(self, audio: Any, language: str, ctx: JobContext) -> Transcript:
        segments: list[Segment] = []
        try:
            if self._model is None:
                ctx.report(0.0, f"Wczytywanie modelu {self.model_name} ({self.device})")
                self._model = self._model_factory(
                    self.model_name, self.device, self.compute_type, models_dir(self._paths)
                )
            # Not conditioning on the previous window stops Whisper from repeating
            # earlier text at the end of a recording, which verify would report as extra.
            raw_segments, info = self._model.transcribe(
                audio,
                # Empty or "auto" lets Whisper detect the language.
                language=None if language in ("", AUTO_LANGUAGE) else language,
                word_timestamps=True,
                condition_on_previous_text=False,
            )
            duration = float(getattr(info, "duration", 0.0) or 0.0)
            report = _segment_reporter(ctx, duration)
            # faster-whisper decodes lazily: each next() runs the model on the next window.
            for raw in raw_segments:
                segments.append(_segment(raw))
                report(segments[-1], len(segments))
                ctx.check()
        except RuntimeError as exc:
            # Missing CUDA libraries surface here; only a failure before any output is retried.
            if segments:
                raise
            raise _StartFailed(exc) from exc
        ctx.report(1.0, "Transkrypcja gotowa")
        return Transcript(
            segments=tuple(segments),
            language=str(getattr(info, "language", "") or language),
            engine=ENGINE_NAME,
            model=self.model_name,
        )


class _StartFailed(Exception):
    """The model failed before producing any segment."""

    def __init__(self, original: RuntimeError) -> None:
        super().__init__(str(original))
        self.original = original


def _segment_reporter(ctx: JobContext, duration: float) -> Callable[[Segment, int], None]:
    """Returns a callback that reports a finished segment as progress and as ``data``.

    The segment goes into ``Job.data["segment"]`` so a viewer can show the text
    while the job runs. Contexts written before structured progress take
    ``(progress, message)`` only and get just the progress.
    """
    with_data = _accepts_data(ctx.report)

    def report(segment: Segment, count: int) -> None:
        progress = segment.end_s / duration if duration > 0 else 0.0
        message = f"{_clock(segment.end_s)} / {_clock(duration)}" if duration > 0 else None
        if not with_data:
            if duration > 0:
                ctx.report(progress, message)
            return
        data = {
            "segment": {"start_s": segment.start_s, "end_s": segment.end_s, "text": segment.text},
            "segments": count,
        }
        ctx.report(progress, message, data=data)

    return report


def _accepts_data(report: Callable[..., None]) -> bool:
    try:
        params = inspect.signature(report).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "data" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _segment(raw: Any) -> Segment:
    words = tuple(
        Word(start_s=float(w.start), end_s=float(w.end), word=str(w.word).strip())
        for w in (raw.words or ())
    )
    return Segment(
        start_s=float(raw.start), end_s=float(raw.end), text=str(raw.text).strip(), words=words
    )


def _clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


register_engine(ENGINE_NAME, WhisperEngine)
